# coding=utf-8
import tensorflow as tf
from tensorflow.contrib import layers

from model_ops import utils
from model_ops.attention import multihead_attention, feedforward
from model_ops.tflog import tflogger as logging
from tensorflow.contrib.framework.python.ops import arg_scope
from rank_model.base_model import BaseModel
from collections import OrderedDict
from tensorflow.python.ops import variable_scope
from model_ops import ops as base_ops, metrics
import utils.checkpoint_utils_v2 as checkpoint_utils
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
from model_ops import utils



class MixrankScoreLtrRnSeqVb(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    super(MixrankScoreLtrRnSeqVb, self).__init__(model_config,
                                           training_config,
                                           fg,
                                           mc,
                                           name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','rel_columns','mainse_seq_length', 'ad_seq_length']
    self.atten_blocks = self.training_config.atten_columns.split('|')
    self.seq_column_blocks = ['mainse_seq', 'ad_seq']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','rel_columns', 'mainse_seq', 'ad_seq']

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
    super(MixrankScoreLtrRnSeqVb, self).embedding_layer()
    with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                           partitioner=base_ops.partitioner(self.config.ps_num,self.training_config.embedding_partitino_size),
                           reuse=tf.AUTO_REUSE) as scope:
      for block_name in self.seq_column_blocks: # opt_seq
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


  def reg_loss(self):
    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    self.reg_losses = []
    for reg_loss in reg_losses:
      if reg_loss.name.startswith(self.name) or reg_loss.name.startswith('Share'):
        self.reg_losses.append(reg_loss)

    self.reg_loss = tf.reduce_sum(self.reg_losses)


  def loss_op(self):
    with tf.name_scope("{}_Loss_Op".format(self.name)):

      rn = tf.sparse_tensor_to_dense(self.features['rn_array'], default_value='0')
      self.same_rn_mask = tf.equal(rn, tf.transpose(rn))

      rank_loss_pay = self.rank_loss_pay(self.same_rn_mask)
      rank_loss_pgmv = self.rank_loss_pgmv(self.same_rn_mask)
      if self.training_config.price_model == 1.0:
        rank_loss_qzt = self.rank_loss_qzt_cost(self.same_rn_mask) # ipv高的qzt好
      elif self.training_config.price_model == 2.0:
        rank_loss_qzt = self.rank_loss_qzt_ecpm(self.same_rn_mask) # ecpm高的qzt好
      elif self.training_config.price_model == 3.0:
        rank_loss_qzt = self.rank_loss_qzt_pay(self.same_rn_mask) # vb*vu*bid高的qzt好
      elif self.training_config.price_model == 4.0:
        rank_loss_qzt = self.rank_loss_qzt_pgmv(self.same_rn_mask) # vb*vu*vp*bid的qzt好

      self.metrics['scalar/rank_loss_pay'] = rank_loss_pay
      self.metrics['scalar/rank_loss_pgmv'] = rank_loss_pgmv
      self.metrics['scalar/rank_qzt'] = rank_loss_qzt
    
      self.loss = 0.1*(self.training_config.pay_weight*rank_loss_pay + self.training_config.gmv_weight*rank_loss_pgmv + self.training_config.qzt_loss_w*rank_loss_qzt) + self.reg_loss


  def rank_loss_pay(self, mask):
    with tf.name_scope("rank_loss_pay"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      
      pay_label = self.features['pay']
      click_label = self.features['ipv']
      final_label = 1000*pay_label + click_label
      
      pairwise_mask = tf.greater(final_label - tf.transpose(final_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # pay组成的pair权重设为10 click为0.1
      weights_click = tf.ones_like(pairwise_mask, dtype=tf.float32)*0.1
      weights_pay = tf.ones_like(pairwise_mask, dtype=tf.float32)*10
      weights = tf.where(tf.greater(pay_label-tf.transpose(pay_label), 0.0), weights_pay, weights_click)
      weights = tf.boolean_mask(weights, pairwise_mask)

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(weights * tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss


  def rank_loss_pgmv(self, mask):
    with tf.name_scope("rank_loss_pgmv"):
      pairwise_score = self.logits - tf.transpose(self.logits)

      # pgmv_label = self.features['xf'] * self.features['xg'] * self.features['vp']
      pgmv_label = self.features['vb'] * self.features['vu'] * self.features['vp']
      pay_label = self.features['pay']

      pairwise_mask = tf.greater(pgmv_label - tf.transpose(pgmv_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      pay_mask = tf.greater(pay_label - tf.transpose(pay_label), -1.0)
      pairwise_mask = tf.logical_and(pay_mask, pairwise_mask) # 确保pgmv的pair不跨过成交
      self.metrics['scalar/rank_loss_pgmv_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 用pgmv的差值作为pair对的权重
      pgmv_diff = pgmv_label - tf.transpose(pgmv_label)
      pgmv_diff = tf.boolean_mask(pgmv_diff, pairwise_mask) * 100
      self.print_diff_tensorboard(pgmv_diff, "pgmv_diff")

      pgmv_diff = tf.clip_by_value(pgmv_diff, clip_value_min=0, clip_value_max=50) # 兜底 限制一下异常值
      weights = tf.log(pgmv_diff + 1) # 兜底 保证权重不为负数

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_pgmv_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(weights*tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss


  def rank_loss_qzt_cost(self, mask):
    with tf.name_scope("rank_loss_qzt_cost"):  
      pairwise_score = self.logits - tf.transpose(self.logits)
      cost_label = self.features['ipv']*self.features['qzt_bid_price'] #广告商品和普通自然的qzt_bid_price为0
      pairwise_mask = tf.greater(cost_label - tf.transpose(cost_label), 0)
      # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_qzt_cost_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_qzt_cost_pairwise_score'] = tf.reduce_sum(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss


  def rank_loss_qzt_ecpm(self, mask):
    with tf.name_scope("rank_loss_qzt_ecpm"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      # bid_label = self.features['xf'] * self.features["qzt_bid_price"]  # 广告商品和普通自然的qzt_bid_price为0
      bid_label = self.features['vb'] * self.features["qzt_bid_price"]
      pay_label = self.features['pay']

      pairwise_mask = tf.greater(bid_label - tf.transpose(bid_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      pay_mask = tf.greater(pay_label - tf.transpose(pay_label), -1.0)
      pairwise_mask = tf.logical_and(pairwise_mask, pay_mask) # 确保qzt的pair不跨过成交
      self.metrics["scalar/rank_loss_qzt_bid_mask"] = tf.reduce_sum(tf.cast(pairwise_mask, tf.int32))

      ecpm_diff = bid_label - tf.transpose(bid_label)
      ecpm_diff = tf.boolean_mask(ecpm_diff, pairwise_mask)
      ecpm_diff = tf.clip_by_value(ecpm_diff, clip_value_min=0, clip_value_max=50) # 兜底 限制一下异常值
      weights = tf.log(ecpm_diff + 1)

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics["scalar/rank_loss_qzt_bid_pairwise_score"] = tf.reduce_sum(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(
          weights*tf.nn.sigmoid_cross_entropy_with_logits(
              logits=pairwise_score, labels=pairwise_psudo_label
          )
      )
      rank_loss = tf.where(
          tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
      )
    return rank_loss


  def rank_loss_qzt_pay(self, mask):
    with tf.name_scope("rank_loss_qzt_pay"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      # bid_label = self.features['xf'] * self.features['xg'] * self.features["qzt_bid_price"]  # 广告商品和普通自然的qzt_bid_price为0
      bid_label = self.features['vb'] * self.features['vu'] * self.features["qzt_bid_price"]
      pairwise_mask = tf.greater(bid_label - tf.transpose(bid_label), 0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics["scalar/rank_loss_qzt_bid_mask"] = tf.reduce_sum(tf.cast(pairwise_mask, tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics["scalar/rank_loss_qzt_bid_pairwise_score"] = tf.reduce_sum(pairwise_score)

      pgmv_diff = bid_label - tf.transpose(bid_label)
      pgmv_diff = tf.boolean_mask(pgmv_diff, pairwise_mask)*100
      pgmv_diff = tf.clip_by_value(pgmv_diff, clip_value_min=0, clip_value_max=50)
      weights = tf.log(1+pgmv_diff)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(
          weights*tf.nn.sigmoid_cross_entropy_with_logits(
              logits=pairwise_score, labels=pairwise_psudo_label
          )
      )
      rank_loss = tf.where(
          tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
      )
    return rank_loss


  def rank_loss_qzt_pgmv(self, mask):
    with tf.name_scope("rank_loss_qzt_pgmv"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      # bid_label = self.features['xf'] * self.features['xg'] * self.features['vp'] * self.features["qzt_bid_price"]  # 广告商品和普通自然的qzt_bid_price为0
      bid_label = self.features['vb'] * self.features['vu'] * self.features['vp'] * self.features["qzt_bid_price"]
      pay_label = self.features['pay']

      pairwise_mask = tf.greater(bid_label - tf.transpose(bid_label), 0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      pay_mask = tf.greater(pay_label - tf.transpose(pay_label), -1.0)
      pairwise_mask = tf.logical_and(pay_mask, pairwise_mask) # 确保qzt pgmv的pair不跨过成交
      self.metrics["scalar/rank_loss_qzt_bid_mask"] = tf.reduce_sum(tf.cast(pairwise_mask, tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics["scalar/rank_loss_qzt_bid_pairwise_score"] = tf.reduce_sum(pairwise_score)

      pgmv_diff = bid_label - tf.transpose(bid_label)
      pgmv_diff = tf.boolean_mask(pgmv_diff, pairwise_mask)
      pgmv_diff = tf.clip_by_value(pgmv_diff, clip_value_min=0, clip_value_max=50)
      weights = tf.log(1+pgmv_diff)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(
          weights*tf.nn.sigmoid_cross_entropy_with_logits(
              logits=pairwise_score, labels=pairwise_psudo_label
          )
      )
      rank_loss = tf.where(
          tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
      )
    return rank_loss


  def metrics_op(self):
    with tf.name_scope("{}_Metrics".format(self.name)):
      with tf.device(self.worker_device):
        # logging.info("yyz debug prediction tensor {} label tensor {}".format(self.predictions, self.label))
        self.current_auc, self.total_auc = metrics.auc(labels=self.features['pay'],
                                                       predictions=self.predictions,
                                                       num_thresholds=2000)
    
      # scalar
      self.metrics['scalar/loss'] = self.loss
      self.metrics['scalar/reg_loss'] = self.reg_loss
      self.metrics['scalar/auc'] = self.current_auc
      # self.metrics['scalar/cvr_auc'] = self.current_cvr_auc
      self.metrics['scalar/total_auc'] = self.total_auc
      # self.metrics['scalar/total_cvr_auc'] = self.total_cvr_auc
      self.metrics['scalar/label_mean'] = tf.reduce_mean(self.features['pay'])
      self.metrics['scalar/logits_mean'] = tf.reduce_mean(self.logits)
      # self.metrics['scalar/raw_predictions_mean'] = tf.reduce_mean(self.raw_predictions)
      self.metrics['scalar/predictions_mean'] = tf.reduce_mean(self.predictions)

      self.feature_mean() 
    
  def trace_sample_op(self):
    super(MixrankScoreLtrRnSeqVb, self).trace_sample_op()
    self.sample_trace_dict['pay_label'] = self.features['pay']
    self.sample_trace_dict['rn_array'] = tf.sparse_tensor_to_dense(self.features['rn_array'], default_value='0')
    self.sample_trace_dict["logits"] = self.logits
    

  # 用来打印各个变量tensor的值
  def feature_mean(self):
    with tf.name_scope("feature_mean"):
      # dense tensor
      for feature_name, feature_value in self.features.items():
        if isinstance(feature_value, tf.Tensor) and feature_value.dtype == tf.float32:
          self.metrics["raw_feature_mean/{}".format(feature_name)] = tf.reduce_mean(feature_value, name=feature_name)


  def mark_output(self):
    with tf.name_scope("{}_Mark_Output".format(self.name)):
      logistic = tf.identity(self.logits, name="rank_predict")

  
  def print_diff_tensorboard(self, diff, name):
    with tf.name_scope("print_diff_tensorboard"):
      self.metrics["scalar/{}".format(name)] = tf.reduce_mean(diff) 
      tf.summary.histogram(name="Ltr_v2_diff/{}".format(name), values=diff) # 打印变量的分布和直方图
      pass

