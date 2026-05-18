# coding=utf-8
import tensorflow as tf
from tensorflow.contrib import layers

from model_ops import utils
# from model_ops.attention import multihead_attention, feedforward
from model_ops.tflog import tflogger as logging
from tensorflow.contrib.framework.python.ops import arg_scope
from rank_model.base_model import BaseModel
from tensorflow.python.ops import variable_scope
from model_ops import ops as base_ops, metrics



class MixrankScoreLtrBase(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    super(MixrankScoreLtrBase, self).__init__(model_config,
                                           training_config,
                                           fg,
                                           mc,
                                           name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','rel_columns']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','rel_columns']


  def build_model(self):
    self.embedding_layer()
    self.dnn_layer()
    self.logits_layer()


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
        rank_loss_qzt = self.rank_loss_qzt_pay(self.same_rn_mask) # xf*xg*bid高的qzt好
      elif self.training_config.price_model == 4.0:
        rank_loss_qzt = self.rank_loss_qzt_pgmv(self.same_rn_mask) # xf*xg*vp*bid的qzt好

      self.metrics['scalar/rank_loss_pay'] = rank_loss_pay
      self.metrics['scalar/rank_loss_pgmv'] = rank_loss_pgmv
      self.metrics['scalar/rank_qzt'] = rank_loss_qzt
    
      self.loss = rank_loss_pay + self.training_config.gmv_weight*rank_loss_pgmv + self.training_config.qzt_loss_w*rank_loss_qzt + self.reg_loss

  

  def rank_loss_pay(self, mask):
    with tf.name_scope("rank_loss_pay"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      
      pay_label = self.features['pay']
      click_label = self.features['ipv']
      final_label = 1000*pay_label + click_label
      
      pairwise_mask = tf.greater(final_label - tf.transpose(final_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # pay组成的pair权重设为100 click为1
      weights_click = tf.ones_like(pairwise_mask, dtype=tf.float32)*0.1
      weights_pay = tf.ones_like(pairwise_mask, dtype=tf.float32)*10
      weights = tf.where(tf.greater(pay_label-tf.transpose(pay_label), 0.0), weights_pay, weights_click)

      # 把qzt的pair选出来 额外加权
      qzt_label =  tf.sparse_tensor_to_dense(self.features['is_qzt'], default_value='-1')
      qzt_label = tf.where(
        tf.equal(qzt_label, "1"),
        tf.ones_like(qzt_label, dtype=tf.float32),
        tf.zeros_like(qzt_label, dtype=tf.float32)
      )
      weight_qzt = tf.ones_like(pairwise_mask, dtype=tf.float32)
      weight_qzt = tf.ones_like(pairwise_mask, dtype=tf.float32)*self.training_config.qzt_pay_w
      weight_qzt = tf.where(tf.greater(qzt_label-tf.transpose(qzt_label), 0.0), weight_qzt, weight_qzt) # qzt组的pair有权重 其他位置权重为1

      weights = weights * weight_qzt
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

      pgmv_label = self.features['xf'] * self.features['xg'] * self.features['vp']
      pairwise_mask = tf.greater(pgmv_label - tf.transpose(pgmv_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_pgmv_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 用pgmv的差值作为pair对的权重
      pgmv_diff = pgmv_label - tf.transpose(pgmv_label)
      pgmv_diff = tf.boolean_mask(pgmv_diff, pairwise_mask) * 100
      self.print_diff_tensorboard(pgmv_diff, "pgmv_diff")

      pgmv_diff = tf.clip_by_value(pgmv_diff, clip_value_min=0, clip_value_max=50) # 兜底 限制一下异常值
      weights = tf.log(pgmv_diff + 1) # 兜底 保证权重不为负数

      qzt_label =  tf.sparse_tensor_to_dense(self.features['is_qzt'], default_value='-1')
      qzt_label = tf.where(
        tf.equal(qzt_label, "1"),
        tf.ones_like(qzt_label, dtype=tf.float32),
        tf.zeros_like(qzt_label, dtype=tf.float32)
      )
      weight_pgmv = tf.ones_like(pairwise_mask, dtype=tf.float32)
      weight_qzt = tf.ones_like(pairwise_mask, dtype=tf.float32)*self.training_config.qzt_gmv_w
      weight_qzt = tf.where(tf.greater(qzt_label-tf.transpose(qzt_label), 0.0), weight_qzt, weight_pgmv)
      weight_qzt = tf.boolean_mask(weight_qzt, pairwise_mask)

      weights = weights * weight_qzt  #在原pgmv加权上再对qzt加权

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_pgmv_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(weights*tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      )) * 0.01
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
      ))*0.01
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss


  def rank_loss_qzt_ecpm(self, mask):
    with tf.name_scope("rank_loss_qzt_ecpm"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      bid_label = self.features['xf'] * self.features["qzt_bid_price"]  # 广告商品和普通自然的qzt_bid_price为0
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
      )*0.01
      rank_loss = tf.where(
          tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
      )
    return rank_loss


  def rank_loss_qzt_pay(self, mask):
    with tf.name_scope("rank_loss_qzt_pay"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      bid_label = self.features['xf'] * self.features['xg'] * self.features["qzt_bid_price"]  # 广告商品和普通自然的qzt_bid_price为0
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
      )*0.01
      rank_loss = tf.where(
          tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
      )
    return rank_loss


  def rank_loss_qzt_pgmv(self, mask):
    with tf.name_scope("rank_loss_qzt_pgmv"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      bid_label = self.features['xf'] * self.features['xg'] * self.features['vp'] * self.features["qzt_bid_price"]  # 广告商品和普通自然的qzt_bid_price为0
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
      )*0.01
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
    super(MixrankScoreLtrBase, self).trace_sample_op()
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

