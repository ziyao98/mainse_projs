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



class MixrankScoreLtr(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    super(MixrankScoreLtr, self).__init__(model_config,
                                           training_config,
                                           fg,
                                           mc,
                                           name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','train_columns','rel_columns']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns', 'rel_columns']

    # self.pay_factor = 10000
    # self.pay_alpha = self.training_config.pay_alpha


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

      if self.training_config.price_model == 1.0:
        rank_loss_pay = self.rank_loss_pay1(self.same_rn_mask)
      elif self.training_config.price_model == 2.0:
        rank_loss_pay = self.rank_loss_pay2(self.same_rn_mask)

      rank_loss_pgmv = self.rank_loss_pgmv(self.same_rn_mask)
      # rank_loss_rel = self.rank_loss_rel(self.same_rn_mask)
      rank_loss_qzt_cost = self.rank_loss_qzt_cost(self.same_rn_mask)

      self.metrics['scalar/rank_loss_pay'] = rank_loss_pay
      self.metrics['scalar/rank_loss_pgmv'] = rank_loss_pgmv
      self.metrics['scalar/rank_loss_qzt'] = rank_loss_qzt_cost
    
      self.loss = rank_loss_pay + self.training_config.gmv_weight*rank_loss_pgmv + self.training_config.qzt_weight*rank_loss_qzt_cost + self.reg_loss


  # 直接用成交价格对pair对加权
  def rank_loss_pay1(self, mask):
    with tf.name_scope("rank_loss_pay"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      
      pay_label = self.features['pay']
      
      pairwise_mask = tf.greater(pay_label - tf.transpose(pay_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      vp = self.features['vp']
      vp = tf.clip_by_value(vp, clip_value_min=0, clip_value_max=10000) # 卡一下大值
      ones = tf.ones([1, tf.shape(vp)[0]], dtype=tf.float32)
      vp = vp*ones  # (B,1)->(B,B)
      weights = tf.log(1+vp)
      weights = 1 + self.training_config.ltr_price_t * weights
      weights = tf.boolean_mask(weights, pairwise_mask)

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(weights*tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss


  # 价格带 和 pay的100权重融合
  def rank_loss_pay2(self, mask):
    with tf.name_scope("rank_loss_pay"):
      pairwise_score = self.logits - tf.transpose(self.logits)
      
      pay_label = self.features['pay']
      click_label = self.features['ipv']
      final_label = 1000*pay_label + click_label
      
      pairwise_mask = tf.greater(final_label - tf.transpose(final_label), 0.0)
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      vp = self.features['vp']
      vp = tf.clip_by_value(vp, clip_value_min=0, clip_value_max=10000) # 卡一下大值
      ones = tf.ones([1, tf.shape(vp)[0]], dtype=tf.float32)
      pay_vp = vp*ones  # (B,1)->(B,B) 每一行都是同一个价格 之后可以用mask挑出成交价格
      diff_vp = tf.abs(tf.transpose(pay_vp) - pay_vp)
      weights_vp = 1 + tf.log(1+diff_vp/pay_vp) * self.training_config.ltr_price_t # 价格差值的比例加一作为权重

      weights_click = tf.ones_like(pairwise_mask, dtype=tf.float32)
      weights_pay = weights_vp*tf.ones_like(pairwise_mask, dtype=tf.float32)*100
      weights = tf.where(tf.greater(pay_label-tf.transpose(pay_label), 0.0), weights_pay, weights_click)

      weights = tf.boolean_mask(weights, pairwise_mask)

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_pay_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(weights*tf.nn.sigmoid_cross_entropy_with_logits(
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

  # def rank_loss_rel(self, mask):
  #   with tf.name_scope("rank_loss_rel"):  
  #     pairwise_score = self.logits - tf.transpose(self.logits)
  #     rel_label = self.features['layer']
  #     pairwise_mask = tf.greater(rel_label - tf.transpose(rel_label), 0)
  #     # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
  #     pairwise_mask = tf.logical_and(mask, pairwise_mask)
  #     self.metrics['scalar/rank_loss_rel_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

  #     # 取出最终logits，并记录metrics
  #     pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
  #     self.metrics['scalar/rank_loss_rel_pairwise_score'] = tf.reduce_sum(pairwise_score)

  #     pairwise_psudo_label = tf.ones_like(pairwise_score)
  #     rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
  #       logits=pairwise_score,
  #       labels=pairwise_psudo_label 
  #     ))
  #     rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
  #   return rank_loss
  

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
    super(MixrankScoreLtr, self).trace_sample_op()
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
