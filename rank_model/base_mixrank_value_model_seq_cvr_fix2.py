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



class MixRankValueModelSeqCvrFix2(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CVR"):
    super(MixRankValueModelSeqCvrFix2, self).__init__(model_config,
                                                                     training_config,
                                                                     fg,
                                                                     mc,
                                                                     name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns' ,'mainse_seq_length', 'ad_seq_length']
    # self.atten_blocks = ['user_columns', 'query_columns']
    self.atten_blocks = self.training_config.atten_columns.split('|')
    self.seq_column_blocks = ['mainse_seq', 'ad_seq']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns', 'mainse_seq', 'ad_seq']

    self.num_units = {
      'mainse_seq': 64,
      'ad_seq': 64
    }

    self.sequence_layer_dict = OrderedDict()
    self.sequence_length_dict = {}

    # Define model variables collection
    self.atten_collections_dnn_hidden_layer = "{}_atten_dnn_hidden_layer".format(self.name)
    self.atten_collections_dnn_hidden_output = "{}_atten_dnn_hidden_output".format(self.name)
    self.atten_collections_uq_atten_weights = "{}_uq_atten_weights".format(self.name)


  def build_model(self):
    self.embedding_layer()
    self.sequence_layer()
    self.dnn_layer()
    self.logits_layer()

  def embedding_layer(self):
    super(MixRankValueModelSeqCvrFix2, self).embedding_layer()
    with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                           partitioner=base_ops.partitioner(self.config.ps_num,self.training_config.embedding_partitino_size),
                           reuse=tf.AUTO_REUSE) as scope:
      for block_name in self.seq_column_blocks: # mainse_seq
        if (not self.mc.seq_has_block(block_name) or
                len(self.mc.get_seq_column_names_by_block_name(block_name)) == 0):
          logging.warn('[Fetch embedding, seq mc conf] does not has block : {}'.format(block_name))
          continue

        # seq_len = self.fg.get_seq_len_by_block_name(block_name)
        column_names = self.mc.get_seq_column_names_by_block_name(block_name)
        max_len = self.fg.get_seq_len_by_block_name(block_name)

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
        # batch_size is D, num of seq feat is N, long of seq is 50, embed size is 80
        # sequence_layer size is (D,50,80*N)
        sequence_layer = _input_from_feature_columns(
            seq_features,
            fg_seq_columns,
            weight_collections=None,
            trainable=True,
            scope=scope,
            output_rank=3,
            default_name='seq_input_from_feature_columns')
        seq_real_length_name = '{}_length'.format(block_name)
        seq_real_length = self.layer_dict[seq_real_length_name]   # value; column_type is real value
        seq_real_length = tf.minimum(seq_real_length, max_len)  # useless
        sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)
        sequence_stack = tf.reshape(sequence_layer, [-1, max_len, sequence_layer.get_shape()[-1].value]) # [?,50,80]

        # # 由于fg会对传进来的序列用默认值补足到特定长度 所以我们要利用vb和seller id两个特征 把自动补齐的部分mask掉
        # item_feat_name = '_cate_id'
        # seller_feat_name = '_seller_id'
        # logging.info('using not equal 0 mask in seq')
        # # 把稀疏向量转化为稠密向量 空的位置用默认值补齐
        # self.item_ids_dense = tf.sparse_tensor_to_dense(self.features[block_name + item_feat_name], default_value="")
        # self.seller_ids_dense = tf.sparse_tensor_to_dense(self.features[block_name + seller_feat_name], default_value="")
        
        # sequence_mask = tf.logical_not(
        #     tf.logical_or(tf.equal(self.item_ids_dense, ""), tf.equal(self.seller_ids_dense, "")))

        sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
        sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                              sequence_2d, tf.zeros_like(sequence_2d)),
                                    tf.shape(sequence_stack))
        self.sequence_layer_dict[block_name] = sequence_stack   # target
        self.sequence_length_dict[block_name] = seq_real_length

      if self.config.embedding_checkpoint_dir is not None:
        with tf.name_scope(name="Partially_recovery"):
            logging.info('Init ckpt from seq_input_from_feature_columns/ to seq_input_from_feature_columns/')
            checkpoint_utils.init_from_checkpoint(self.config.embedding_checkpoint_dir,
                                                  {
                                                      "seq_input_from_feature_columns/": "seq_input_from_feature_columns/"},
                                                  restore_versions=self.training_config.restore_versions)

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
          sequence_length = self.layer_dict['{}_length'.format(block_name)]
          sequence_mask = tf.sequence_mask(tf.reshape(sequence_length, [-1]), max_len)

          sequence = self.sequence_layer_dict[block_name]   # after embedding [B, seq_length, emb_size*N]
          logging.info('sequence shape {}'.format(sequence.get_shape().as_list()))
          logging.info('sequence_mask shape {}'.format(sequence_mask.get_shape().as_list()))

          # 对sequenc里的[B,L,D]向量 过一个self attention
          sequenc_vec, _ = multihead_attention(queries=sequence,
                                                keys=sequence,
                                                num_units=num_units,
                                                num_output_units=2 * num_units,
                                                activation_fn=utils.getActivationFunctionOp(
                                                  self.config.activation_op),
                                                scope="item_layer_attention",
                                                atten_mode=self.config.atten_mode,
                                                reuse=tf.AUTO_REUSE,
                                                key_masks=sequence_mask,
                                                query_masks=sequence_mask,
                                                variables_collections=[
                                                  self.atten_collections_dnn_hidden_layer],
                                                outputs_collections=[
                                                  self.atten_collections_dnn_hidden_output],
                                                atten_weights_collections=[
                                                  self.atten_collections_uq_atten_weights],
                                                num_heads=self.config.num_heads)
          
          sequenc = feedforward(sequenc_vec,
                                num_units=[num_units,
                                          2 * num_units],
                                activation_fn=utils.getActivationFunctionOp(
                                  self.config.activation_op),
                                scope="item_atten_feed_forward",
                                reuse=tf.AUTO_REUSE,
                                variables_collections=[self.atten_collections_dnn_hidden_layer],
                                outputs_collections=[self.atten_collections_dnn_hidden_output])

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
      super(MixRankValueModelSeqCvrFix2, self).dnn_layer()

  def logits_layer(self):
      super(MixRankValueModelSeqCvrFix2, self).logits_layer()

  def update_op(self):
    super(MixRankValueModelSeqCvrFix2, self).update_op()

  def reg_loss(self):
    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    self.reg_losses = []
    for reg_loss in reg_losses:
      if reg_loss.name.startswith(self.name) or reg_loss.name.startswith('Share'):
        self.reg_losses.append(reg_loss)

    self.reg_loss = tf.reduce_sum(self.reg_losses)

  def summary_op(self):
    super(MixRankValueModelSeqCvrFix2, self).summary_op()
    with tf.name_scope("{}_Attention_Layer_Summary".format(self.name)):
      base_ops.add_norm2_summary(self.atten_collections_dnn_hidden_layer)
      base_ops.add_dense_output_summary(self.atten_collections_dnn_hidden_output)
      base_ops.add_weight_summary(self.atten_collections_dnn_hidden_layer)
      base_ops.add_attention_summary(self.atten_collections_uq_atten_weights)

