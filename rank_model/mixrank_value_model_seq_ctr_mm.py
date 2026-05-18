# coding=utf-8
import tensorflow as tf
from tensorflow.contrib import layers


from model_ops.tflog import tflogger as logging
from tensorflow.contrib.framework.python.ops import arg_scope
from rank_model.base_model import BaseModel
from model_ops import ops as base_ops, metrics
from collections import OrderedDict
import utils.checkpoint_utils_v2 as checkpoint_utils
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
from model_ops.attention import multihead_attention, feedforward
from model_ops import utils
from model_ops import fc
from tensorflow.python.ops import variable_scope
from tensorflow.python.ops import init_ops
from tensorflow.contrib.layers.python.layers import initializers



class MixRankValueModelSeqCtrMm(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    super(MixRankValueModelSeqCtrMm, self).__init__(model_config,
                                                                     training_config,
                                                                     fg,
                                                                     mc,
                                                                     name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns' ,'mainse_seq_length', 'ad_seq_length', 'context_feat', 'multimodal_item_id_d']
    self.atten_blocks = self.training_config.atten_columns.split('|')
    self.seq_column_blocks = ['mainse_seq', 'ad_seq']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns', 'mainse_seq', 'ad_seq', 'context_feat', 'multimodal_feat']

    self.num_units = {
      'mainse_seq': 64,
      'ad_seq': 64
    }

    self.sequence_layer_dict = OrderedDict()
    self.sequence_id_layer_dict = OrderedDict()
    self.sequence_adfeat_context_layer_dict = OrderedDict()
    self.sequence_adfeat_context_length_dict = {}
    self.sequence_length_dict = {}

    # Define model variables collection
    self.atten_collections_dnn_hidden_layer = "{}_atten_dnn_hidden_layer".format(self.name)
    self.atten_collections_dnn_hidden_output = "{}_atten_dnn_hidden_output".format(self.name)
    self.atten_collections_uq_atten_weights = "{}_uq_atten_weights".format(self.name)


  def build_model(self):
    self.embedding_layer()
    self.add_multimodal_layer()
    self.sequence_layer()
    self.dnn_layer()
    self.logits_layer()

  def embedding_layer(self):
    with tf.variable_scope(name_or_scope="Embedding_Layer",
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.embedding_partitino_size),
                                                                reuse=tf.AUTO_REUSE) as scope:
      for block_name in self.column_blocks:
        if (not self.mc.has_block(block_name) or
                len(self.mc.get_column_names_by_block_name(block_name)) == 0):
          logging.warn('[Fetch embedding, mc conf] does not has block : {}'.format(block_name))
          continue
        column_names = self.mc.get_column_names_by_block_name(block_name)
        self.layer_dict[block_name] = layers.input_from_feature_columns(self.features,
                                                                        self.fg.feature_columns_from_column_names(column_names),
                                                                        scope=scope)
        if block_name.endswith('_rawfeat'):
          rawfeat = tf.where(self.layer_dict[block_name] > 0, self.layer_dict[block_name],
                              tf.zeros_like(self.layer_dict[block_name]))
          self.layer_dict[block_name] = layers.batch_norm(rawfeat, scale=True, is_training=self.is_training)
          logging.info('[Fetch embedding, raw feature use batchnorm : {}]'.format(block_name))
        
        if block_name == "multimodal_item_id_d":
          self.layer_dict[block_name] = tf.nn.l2_normalize(tf.stop_gradient(self.layer_dict[block_name]), axis=-1)
        if self.config.use_seq_dot:
          id_feature= {'nid': self.features['nid']}      #
          self.layer_dict['nid'] = layers.input_from_feature_columns(id_feature, self.fg.feature_columns_from_column_names(['nid']), scope=scope)

    with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                           partitioner=base_ops.partitioner(self.config.ps_num,self.training_config.embedding_partitino_size),
                           reuse=tf.AUTO_REUSE) as scope:
      for block_name in self.seq_column_blocks: 
        if (not self.mc.seq_has_block(block_name) or
                len(self.mc.get_seq_column_names_by_block_name(block_name)) == 0):
          logging.warn('[Fetch embedding, seq mc conf] does not has block : {}'.format(block_name))
          continue

        # seq_len = self.fg.get_seq_len_by_block_name(block_name)
        column_names = self.mc.get_seq_column_names_by_block_name(block_name)
        max_len = self.fg.get_seq_len_by_block_name(block_name) # 理论上应该是fg里写死的序列上限

        seq_features = {}
        for key, value in self.features.items(): # "opt_seq_pricerank", Tf.Tensor [?,50,1]
          for column in column_names:  # "pricerank"
            if key == block_name + "_" + column:
                # seq_features[key[len(block_name) + 1:]] = value # seq_features[column]=value ?
                seq_features[column] = value
                logging.info("============={} value shape {}=============".format(key, value.get_shape().as_list()))
        print "=============fg_seq_features==========", seq_features
        fg_seq_columns = self.fg.seq_feature_columns_from_column_names_by_block_name(column_names, block_name)
        print "=============fg_seq_columns_origin==========", fg_seq_columns
        
        # sequence_layer size is (D,50,80*N)
        sequence_layer = _input_from_feature_columns(
            seq_features,
            fg_seq_columns,
            weight_collections=None,
            trainable=True,
            scope=scope,
            output_rank=3,
            default_name='seq_input_from_feature_columns')
        
        # 专门取序列中nid list的embeding
        seq_id_feature = {'nid':seq_features['nid']}
        sequence_id_layer = _input_from_feature_columns(
            seq_id_feature,
            self.fg.seq_feature_columns_from_column_names_by_block_name(['nid'], block_name),
            weight_collections=None,
            trainable=True,
            scope=scope,
            output_rank=3,
            default_name='seq_id_input_from_feature_columns')
        
        
        # seq mask
        seq_real_length_name = '{}_length'.format(block_name)
        seq_real_length = self.layer_dict[seq_real_length_name]   # value; column_type is real value
        seq_real_length = tf.minimum(seq_real_length, max_len)  
        sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)

        sequence_stack = tf.reshape(sequence_layer, [-1, max_len, sequence_layer.get_shape()[-1].value]) # [?,50,80]
        sequence_id_stack =tf.reshape(sequence_id_layer, [-1, max_len, sequence_id_layer.get_shape()[-1].value])

        sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
        sequence_id_2d = tf.reshape(sequence_id_stack, [-1, tf.shape(sequence_id_stack)[2]])
 
        sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]), sequence_2d, tf.zeros_like(sequence_2d)),
                                    tf.shape(sequence_stack))
        sequence_id_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]), sequence_id_2d, tf.zeros_like(sequence_id_2d)),
                                            tf.shape(sequence_id_stack))

        self.sequence_layer_dict[block_name] = sequence_stack   # target
        self.sequence_length_dict[block_name] = seq_real_length
        self.sequence_layer_dict[block_name + '_mask'] = sequence_mask
        
        temp_name = block_name + '_nid'
        self.sequence_layer_dict[temp_name] = sequence_id_stack

        ################################ 把每个序列的多模态ID序列单独表征 #######################################
        seq_adfeat_context_block_name = '{}__adfeat__context'.format(block_name)
        if (self.mc.seq_context_adfeat_has_block(seq_adfeat_context_block_name) and 
                        len(self.mc.get_seq_context_adfeat_column_names_by_block_name(seq_adfeat_context_block_name)) != 0):
            logging.info("[context adfeat embedding] block is {}".format(seq_adfeat_context_block_name))
            adfeat_context_column_names = self.mc.get_seq_context_adfeat_column_names_by_block_name(seq_adfeat_context_block_name)
            logging.info("=============[Fetch embedding, seq mc conf] multimodal block {} has colums {}=============".format(
                  seq_adfeat_context_block_name, adfeat_context_column_names))  

            seq_features = {}
            for key, value in self.features.items():
                for column in adfeat_context_column_names:
                    if key == block_name + "_" + column:
                        seq_features[key[len(block_name) + 1:]] = value
                        logging.info("============={} multimodal value shape {}=============".format(key, value.get_shape().as_list()))
            print "=============multimodal_fg_seq_features==========", seq_features
            fg_seq_columns = self.fg.seq_feature_columns_from_column_names_by_block_name(adfeat_context_column_names, block_name)
            print "=============multimodal_fg_seq_columns_origin==========", fg_seq_columns

            sequence_adfeat_context_layer = _input_from_feature_columns(
                            seq_features,
                            fg_seq_columns,
                            weight_collections=None,
                            trainable=True,
                            scope=scope,
                            output_rank=3,
                            default_name='seq_input_from_feature_columns')
            sequence_adfeat_context_stack = tf.reshape(sequence_adfeat_context_layer,
                                            [-1, max_len, sequence_adfeat_context_layer.get_shape()[-1].value])
            
            sequence_adfeat_context_2d = tf.reshape(sequence_adfeat_context_stack, [-1, tf.shape(sequence_adfeat_context_stack)[2]])
            sequence_adfeat_context_stack = tf.nn.l2_normalize(tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                          sequence_adfeat_context_2d, tf.zeros_like(sequence_adfeat_context_2d)),
                                                tf.shape(sequence_adfeat_context_stack)), axis=-1)
            
            self.sequence_adfeat_context_layer_dict[seq_adfeat_context_block_name+'_input'] = tf.stop_gradient(sequence_adfeat_context_stack)
            self.sequence_adfeat_context_layer_dict[seq_adfeat_context_block_name] = self.multimodal_projection_layer(tf.stop_gradient(sequence_adfeat_context_stack), block_name + '_adfeat_context')
            self.sequence_adfeat_context_length_dict[seq_adfeat_context_block_name] = seq_real_length

      if self.config.embedding_checkpoint_dir is not None:
        with tf.name_scope(name="Partially_recovery"):
            logging.info('Init ckpt from seq_input_from_feature_columns/ to seq_input_from_feature_columns/')
            checkpoint_utils.init_from_checkpoint(self.config.embedding_checkpoint_dir,
                                                  {
                                                      "seq_input_from_feature_columns/": "seq_input_from_feature_columns/"},
                                                  restore_versions=self.training_config.restore_versions)

  def add_multimodal_layer(self):
      layer_inputs = tf.stop_gradient(self.layer_dict['multimodal_item_id_d'])
      self.layer_dict['multimodal_feat_input'] = layer_inputs
      column_name = 'multimodal_item_id_d'        
      if self.config.multimodal_emb_share:
          with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                              partitioner=base_ops.partitioner(self.config.ps_num,
                                                                  self.training_config.embedding_partitino_size),
                              reuse=tf.AUTO_REUSE) as scope:
              layer_outputs = self.multimodal_projection_layer(layer_inputs, column_name)
      else:
          layer_outputs = self.multimodal_projection_layer(layer_inputs, column_name)
      self.layer_dict['multimodal_feat'] = layer_outputs
      tf.summary.scalar(name='multimodal/multimodal_item_id_d_embedding_norm_check',
                          tensor=tf.reduce_mean(tf.norm(layer_inputs, axis=-1)))

  def multimodal_projection_layer(self, layer_inputs, column_name):
        dnn_hidden_units = self.config.multimodal_dnn_hidden_units
        mlp_inputs = layer_inputs
        tf.summary.scalar(name='multimodal/{}_norm_before_projection'.format(column_name),
                    tensor=tf.reduce_mean(tf.norm(mlp_inputs, axis=-1)))
        
        if self.config.multimodal_projection_share:
            logging.info("[FX multimodal_projection_layer] share projection")
            with tf.variable_scope(name_or_scope="{}_Multimodal_Projection_Layer".format(self.name),
                        partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.embedding_partitino_size),
                        reuse=tf.AUTO_REUSE) as scope:
                with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                    for layer_id, num_hidden_units in enumerate(dnn_hidden_units):
                        with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                            mlp_inputs = fc.fully_connected(mlp_inputs,
                                                    num_hidden_units,
                                                    utils.getActivationFunctionOp(self.config.activation_op),
                                                    scope=dnn_hidden_layer_scope,
                                                    variables_collections=[self.collections_dnn_hidden_layer],
                                                    outputs_collections=[self.collections_dnn_hidden_output]
                                                    )
                            logging.info("DEBUG: hidden_nums:{}".format(num_hidden_units))
        else:
            # 如果不开参数共享 所有的序列中的多模态ID都会用不同的参数进行映射
            with tf.variable_scope(name_or_scope="{}_Multimodal_Projection_Layer_{}".format(self.name,column_name),
                        partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.embedding_partitino_size),
                        reuse=tf.AUTO_REUSE) as scope:
                with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                    for layer_id, num_hidden_units in enumerate(dnn_hidden_units):
                        with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                            mlp_inputs = fc.fully_connected(mlp_inputs,
                                                    num_hidden_units,
                                                    utils.getActivationFunctionOp(self.config.activation_op),
                                                    scope=dnn_hidden_layer_scope,
                                                    variables_collections=[self.collections_dnn_hidden_layer],
                                                    outputs_collections=[self.collections_dnn_hidden_output],
                                                    weights_initializer=init_ops.zeros_initializer() if layer_id == len(dnn_hidden_units)-1 else initializers.xavier_initializer(),
                                                    )
                            logging.info("DEBUG: hidden_nums:{}".format(num_hidden_units))
        outputs = mlp_inputs
        tf.summary.scalar(name='multimodal/{}_norm_after_projection'.format(column_name),
                tensor=tf.reduce_mean(tf.norm(mlp_inputs, axis=-1)))
        
        if self.config.use_mm_residual:
            logging.info("[FX multimodal_projection_layer] add residual")
            outputs += layer_inputs
            tf.summary.scalar(name='multimodal/{}_norm_after_residual'.format(column_name),
                tensor=tf.reduce_mean(tf.norm(outputs, axis=-1)))
         
        return outputs

  def sequence_layer(self):
    for block_name in self.seq_column_blocks:
      if not self.sequence_layer_dict.has_key(block_name):
        logging.warn('[Sequence layer] does not has block : {}'.format(block_name))
        continue
      if not self.num_units.has_key(block_name):
        continue
      num_units = self.num_units[block_name]
      with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):  
        with tf.variable_scope(name_or_scope="Share_Sequence_Layer_{}".format(block_name),
                                partitioner=base_ops.partitioner(self.config.ps_num, self.training_config.dnn_partition_size),
                                reuse=tf.AUTO_REUSE) as scope:
          
          max_len = self.fg.get_seq_len_by_block_name(block_name)  # used in non orc_reader
          sequence_length = self.layer_dict['{}_length'.format(block_name)]   # value; column_type is real value
          seq_real_length = tf.minimum(sequence_length, max_len)  
          sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)

          # item_feat_name = '_cate_id'
          # seller_feat_name = '_seller_id'

          # if self.training_config.orc_reader:
          #   logging.info('using not equal 0 mask in seq')
          #   self.item_ids_dense = tf.sparse_tensor_to_dense(self.features[block_name + item_feat_name], default_value="0")
          #   self.seller_ids_dense = tf.sparse_tensor_to_dense(self.features[block_name + seller_feat_name], default_value="0")

          # sequence_mask = tf.logical_not(
          #   tf.logical_or(tf.equal(self.item_ids_dense, "0"), tf.equal(self.seller_ids_dense, "0")))  # used in attention
          
          sequence = self.sequence_layer_dict[block_name]   # after embedding [B, seq_length, emb_size*N]
          logging.info('sequence shape {}'.format(sequence.get_shape().as_list()))
          logging.info('sequence_mask shape {}'.format(sequence_mask.get_shape().as_list()))

          attention_layer = []
          for atten_block_name in self.atten_blocks:
            if not self.layer_dict.has_key(atten_block_name):
              logging.warn('[Attention layer, layer dict] does not has block : {}'.format(atten_block_name))
              continue
            attention_layer.append(self.layer_dict[atten_block_name])

          if len(attention_layer) == 0:
            raise RuntimeError("No existing attention layer.")

          attention_layer = tf.concat(attention_layer, axis=1)  # [[B, emb_size],...,[B, emb_size]] -> [B, emb_size * n]
          attention = tf.expand_dims(attention_layer, 1) # [B, 1, emb_size * n]
          ua_item_vec, uatt_vec = multihead_attention(queries=attention,
                                                      keys=sequence,
                                                      num_units=num_units,
                                                      num_output_units=2 * num_units,
                                                      activation_fn=utils.getActivationFunctionOp(self.config.activation_op),
                                                      scope="user_layer_attention",
                                                      atten_mode=self.config.atten_mode,
                                                      reuse=tf.AUTO_REUSE,
                                                      key_masks=sequence_mask,
                                                      query_masks=tf.sequence_mask(tf.ones_like(attention[:, 0, 0], dtype=tf.int32), 1),
                                                      variables_collections=[self.atten_collections_dnn_hidden_layer],
                                                      outputs_collections=[self.atten_collections_dnn_hidden_output],
                                                      atten_weights_collections=[self.atten_collections_uq_atten_weights],
                                                      num_heads=self.config.num_heads)

          item_vec = feedforward(ua_item_vec,
                                  num_units=[num_units, 2 * num_units],
                                  activation_fn=utils.getActivationFunctionOp(self.config.activation_op),
                                  scope="ua_feed_forward",
                                  reuse=tf.AUTO_REUSE,
                                  variables_collections=[self.atten_collections_dnn_hidden_layer],
                                  outputs_collections=[self.atten_collections_dnn_hidden_output])

          dec = tf.reshape(item_vec, [-1, 2 * num_units])
          self.layer_dict[block_name] = dec

          # warmstart
          if self.config.warmstart and self.config.warmstart_seq and self.config.dnn_checkpoint_dir is not None:
            if block_name in self.config.not_warmstart_seq_list:
              logging.info("do not warmstart seq: {}".format(block_name))
              continue
            with tf.name_scope(name="Partially_recovery"):
              logging.info("Warmstart Share_Sequence_Layer_{}".format(block_name))
              checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                    {"Share_Sequence_Layer_{}/".format(
                                                      block_name): "Share_Sequence_Layer_{}/".format(
                                                      block_name)})


  def dnn_layer(self):

    dnn_layer = []
    for block_name in self.dnn_column_blocks:
      if not self.layer_dict.has_key(block_name):
        logging.warn('[DNN layer, layer dict] does not has block : {}'.format(block_name))
        continue
      dnn_layer.append(self.layer_dict[block_name])

    # 对序列的nid list做dot
    if self.config.use_seq_dot:
      for block_name in self.seq_column_blocks:
        temp_name = block_name + '_nid'
        target_nid_emb = tf.expand_dims(self.layer_dict['nid'], axis=1)
        seq_embedding_dot = tf.multiply(target_nid_emb, self.sequence_layer_dict[temp_name])
        seq_embedding_score = tf.reduce_mean(seq_embedding_dot, axis=-1)
        dnn_layer.append(tf.stop_gradient(seq_embedding_score))

        if self.training_config.use_deepset:
          target_nid_emb = tf.expand_dims(tf.nn.l2_normalize(self.layer_dict['nid'], axis=-1), axis=1)
          seq_item = tf.nn.l2_normalize(self.sequence_layer_dict[temp_name], axis=-1)
          cosine_sim = tf.matmul(target_nid_emb, seq_item, transpose_b=True)
          sim_scores = tf.squeeze(tf.stop_gradient(cosine_sim), axis=1)
          # 前面要把mask全部存下来
          sequence_mask = self.sequence_layer_dict[block_name + '_mask']
          sim_scores_masked = tf.where(sequence_mask, sim_scores, tf.ones_like(sim_scores) * -2)

          tf.summary.scalar(name='nid_embedding/{}_sim_scores_norm_before_mlp'.format(block_name),
                  tensor=tf.reduce_mean(tf.norm(sim_scores_masked, axis=-1)))
          tf.summary.histogram("%s_sim_scores_hist_before_mlp" % (block_name), sim_scores_masked)

          # 生成等宽的分箱边界 deepset_lb是分箱下界 deepset_nbins是分箱数
          bin_edges = tf.constant([self.training_config.deepset_lb + 
                                  (1.0-self.training_config.deepset_lb)/self.training_config.deepset_nbins * i for i in range(self.training_config.deepset_nbins+1)], 
                                  dtype = tf.float32)
          lower_bins = bin_edges[:-1]
          upper_bins = bin_edges[1:]
          sim_scores_masked = tf.expand_dims(sim_scores_masked,-1)
          is_in_bin = tf.logical_and(tf.greater_equal(sim_scores_masked,lower_bins), tf.less(sim_scores_masked,upper_bins))
          is_in_bin = tf.cast(is_in_bin,tf.float32)
          sim_histogram = tf.reduce_sum(is_in_bin,axis=1)
          similarity_set_output = tf.cast(tf.reshape(sim_histogram, [-1, self.training_config.deepset_nbins]), tf.float32)/10

          for layer_id, num_hidden_units in enumerate([128]):
              with variable_scope.variable_scope(name_or_scope="{}_deepset_hiddenlayer_{}".format(block_name, layer_id),
                              reuse=tf.AUTO_REUSE) as scope:
                  similarity_set_output = fc.fully_connected(similarity_set_output,
                                          num_hidden_units,
                                          activation_fn=utils.getActivationFunctionOp("lrelu"),
                                          scope=scope,
                                          variables_collections=[self.collections_dnn_hidden_layer],
                                          outputs_collections=[self.collections_dnn_hidden_output],
                                          weights_initializer=init_ops.zeros_initializer()
                                          )
          tf.summary.scalar(name='nid_embedding/{}_sim_set_output_norm_after_mlp'.format(block_name),
                      tensor=tf.reduce_mean(tf.norm(similarity_set_output, axis=-1)))
          dnn_layer.append(similarity_set_output)

    if self.config.use_multimodal_deepset:
      for block_name in self.seq_column_blocks:
        if not self.sequence_adfeat_context_layer_dict.has_key(block_name + '__adfeat__context'):
          logging.info('[Sequence Multimodal layer] does not has block : {}'.format(block_name))
          continue

        with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
          with tf.variable_scope(name_or_scope="{}_Multimodal_Similarity_Sequence_Layer_{}".format(self.name,block_name),
                                  partitioner=base_ops.partitioner(self.config.ps_num, self.training_config.dnn_partition_size),
                                  reuse=tf.AUTO_REUSE) as scope:
            queries = self.layer_dict['multimodal_feat_input']
            keys = self.sequence_adfeat_context_layer_dict[block_name + '__adfeat__context_input'] 

            target_item = tf.expand_dims(tf.nn.l2_normalize(queries, axis=-1), axis=1)
            seq_item = tf.nn.l2_normalize(keys, axis=-1)
            multimodal_cosine_sim = tf.matmul(target_item, seq_item, transpose_b=True)
            sim_scores = tf.squeeze(multimodal_cosine_sim, axis=1)
            sequence_mask = self.sequence_layer_dict[block_name + '_mask']
            sim_scores_masked = tf.where(sequence_mask, sim_scores, tf.ones_like(sim_scores) * -2)

            tf.summary.scalar(name='multimodal/{}_sim_scores_norm_before_mlp'.format(block_name),
                                tensor=tf.reduce_mean(tf.norm(sim_scores_masked, axis=-1)))
            tf.summary.histogram("%s_sim_scores_hist_before_mlp" % (block_name), sim_scores_masked)

            bin_edges = tf.constant([self.training_config.deepset_lb + (1.0-self.training_config.deepset_lb)/self.training_config.deepset_nbins * i for i in range(self.training_config.deepset_nbins+1)], dtype = tf.float32)
            lower_bins = bin_edges[:-1]
            upper_bins = bin_edges[1:]
            sim_scores_masked = tf.expand_dims(sim_scores_masked,-1)
            is_in_bin = tf.logical_and(tf.greater_equal(sim_scores_masked,lower_bins), tf.less(sim_scores_masked,upper_bins))
            is_in_bin = tf.cast(is_in_bin,tf.float32)
            sim_histogram = tf.reduce_sum(is_in_bin,axis=1)
            similarity_set_output = tf.cast(tf.reshape(sim_histogram, [-1, self.training_config.deepset_nbins]), tf.float32)/10

            for layer_id, num_hidden_units in enumerate([128]):
                with variable_scope.variable_scope(name_or_scope="{}_deepset_hiddenlayer_{}".format(block_name, layer_id),
                                reuse=tf.AUTO_REUSE) as scope:
                    similarity_set_output = fc.fully_connected(similarity_set_output,
                                            num_hidden_units,
                                            activation_fn=utils.getActivationFunctionOp("lrelu"),
                                            scope=scope,
                                            variables_collections=[self.collections_dnn_hidden_layer],
                                            outputs_collections=[self.collections_dnn_hidden_output],
                                            weights_initializer=init_ops.zeros_initializer()
                                            )
            tf.summary.scalar(name='multimodal/{}_sim_set_output_norm_after_mlp'.format(block_name),
                        tensor=tf.reduce_mean(tf.norm(similarity_set_output, axis=-1)))
            dnn_layer.append(similarity_set_output) 

    with tf.variable_scope(name_or_scope="{}_Score_Network".format(self.name),
                           partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.dnn_partition_size)):
      self.dnn_net = tf.concat(values=dnn_layer, axis=1)
      with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
        for layer_id, num_hidden_units in enumerate(self.config.dnn_hidden_units):
          with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
            self.dnn_net = layers.fully_connected(
              self.dnn_net,
              num_hidden_units,
              utils.getActivationFunctionOp(self.config.activation_op),
              scope=dnn_hidden_layer_scope,
              variables_collections=[self.collections_dnn_hidden_layer],
              outputs_collections=[self.collections_dnn_hidden_output],
              normalizer_fn=layers.batch_norm,
              normalizer_params={"scale": True, "is_training": self.is_training})


  def reg_loss(self):
    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    self.reg_losses = []
    for reg_loss in reg_losses:
      if reg_loss.name.startswith(self.name) or reg_loss.name.startswith('Share'):
        self.reg_losses.append(reg_loss)

    self.reg_loss = tf.reduce_sum(self.reg_losses)

  def summary_op(self):
    super(MixRankValueModelSeqCtrMm, self).summary_op()
    with tf.name_scope("{}_Attention_Layer_Summary".format(self.name)):
      base_ops.add_norm2_summary(self.atten_collections_dnn_hidden_layer)
      base_ops.add_dense_output_summary(self.atten_collections_dnn_hidden_output)
      base_ops.add_weight_summary(self.atten_collections_dnn_hidden_layer)
      base_ops.add_attention_summary(self.atten_collections_uq_atten_weights)


  def gen_features(self, batch_data_list):
      if self.training_config.orc_reader:
          self.gen_features_orc(batch_data_list)
      else:
          self.gen_features_normal(batch_data_list)
      
      if self.config.use_multimodal:
          self.features["multimodal_item_id_d"] = self.features["nid"]
          self.features["mainse_seq_multimodal_item_id_d"] = self.features["mainse_seq_nid"]
          self.features["ad_seq_multimodal_item_id_d"] = self.features["ad_seq_nid"]
          
      return None, None, None

