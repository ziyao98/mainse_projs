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
# import utils.checkpoint_utils_v2 as checkpoint_utils
# from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
# from model_ops import fc
# from tensorflow.contrib.framework.python.ops import variables as contrib_variables
# from tensorflow.python.ops import nn_ops



class MixRankLtrModel(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    super(MixRankLtrModel, self).__init__(model_config,
                                           training_config,
                                           fg,
                                           mc,
                                           name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','train_columns']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns']

    self.itemlist_len = 0

    self.mark_tensor = {}
    self.embedding_reg_dict = {}
    self.len_dict = {}

  def build_model(self):
    self.embedding_layer()
    self.dnn_layer()
    self.score_layer()

  def dnn_layer(self):
    dnn_layer = []
    for block_name in self.dnn_column_blocks:
        if not self.layer_dict.has_key(block_name):
            logging.warn('[DNN layer, layer dict] does not has block : {}'.format(block_name))
            continue
        dnn_layer.append(self.layer_dict[block_name])
    with tf.variable_scope(name_or_scope="{}_Score_Network".format(self.name),
                           partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.dnn_partition_size)):
        self.dnn_net = tf.concat(values=dnn_layer, axis=1)
        with tf.contrib.framework.arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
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

            # 输出层 确保输出两个预测值 都不为负
            with variable_scope.variable_scope("output_layer") as output_layer_scope:
                self.output_layer = layers.fully_connected(
                    self.dnn_net,
                    3,  # 三个输出值
                    activation_fn=tf.nn.sigmoid,  # 线性激活
                    # activation_fn = None,
                    scope=output_layer_scope,
                    variables_collections=[self.collections_dnn_hidden_layer],
                    outputs_collections=[self.collections_dnn_hidden_output])
                self.output_layer = tf.square(self.output_layer)

                self.metrics['scalar/output1'] = tf.reduce_mean(self.output_layer[:, 0:1])
                self.metrics['scalar/output2'] = tf.reduce_mean(self.output_layer[:, 1:2])
                self.metrics['scalar/output3'] = tf.reduce_mean(self.output_layer[:, 2:3])
    
  
  def score_layer(self):
    is_p4p = tf.sparse_tensor_to_dense(self.features['is_p4p'], default_value='false')
    is_p4p_mask = tf.equal(is_p4p, tf.constant('true'))
    # is_p4p_mask = tf.cast(is_p4p, tf.float32) # (B,1)

    se_gmv_score = self.features['se_calib_pctr']*self.features['se_calib_pcvr']*self.features['up_price']
    qzt_ecpm_score = self.features['se_calib_pctr']*self.features['qzt_bid_price']/100
    self.item_score = self.output_layer[:, 0:1] * se_gmv_score + self.output_layer[:, 1:2] * qzt_ecpm_score

    ad_gmv_score = self.features['ad_calib_pctr']*self.features['ad_calib_pcvr']*self.features['up_price']
    ecpm_score = self.features['ad_calib_pctr']*self.features['bid']/100
    self.ad_score = self.output_layer[:, 0:1] * ad_gmv_score + self.output_layer[:, 2:3] * ecpm_score

    self.final_score = tf.where(is_p4p_mask, self.ad_score, self.item_score)
    logging.info("yyz debug item score tensor {} final score tensor {}".format(self.item_score, self.final_score))

    self.metrics['scalar/item_score'] = tf.reduce_mean(self.item_score)
    self.metrics['scalar/ad_score'] = tf.reduce_mean(self.ad_score)
    self.metrics['scalar/se_gmv_score'] = tf.reduce_mean(se_gmv_score)
    self.metrics['scalar/qzt_ecpm_score'] = tf.reduce_mean(qzt_ecpm_score)
    self.metrics['scalar/ad_gmv_score'] = tf.reduce_mean(ad_gmv_score)
    self.metrics['scalar/ecpm_score'] = tf.reduce_mean(ecpm_score)

  # def logits_layer(self):
  #     super(MixRankValueModelCtr, self).logits_layer()

  def reg_loss(self):
    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    self.reg_losses = []
    for reg_loss in reg_losses:
      if reg_loss.name.startswith(self.name) or reg_loss.name.startswith('Share'):
        self.reg_losses.append(reg_loss)

    self.reg_loss = tf.reduce_sum(self.reg_losses)
  
  def loss_op(self):
    with tf.name_scope("{}_Loss_Op".format(self.name)):
      # label = self.label
      # self.loss = tf.reduce_mean(
      #   tf.nn.sigmoid_cross_entropy_with_logits(
      #     logits=self.logits,
      #     labels=label))
      rank_loss_batch_gmv = self.rank_loss_batch_gmv()
      self.metrics['scalar/rank_loss_batch_gmv'] = rank_loss_batch_gmv

      first_rn = tf.sparse_tensor_to_dense(self.features['first_rn_array'], default_value='0')
      self.same_rn_mask = tf.equal(first_rn, tf.transpose(first_rn))
      # rn_mask_sum = tf.reduce_sum(tf.cast(self.same_rn_mask, tf.int32))
      # logging.info("{} model sum of same rn mask: {}".format(self.name, rn_mask_sum))

      rank_loss_rn_pay = self.rank_loss_rn_pay(self.same_rn_mask)
      rank_loss_rn_cost = self.rank_loss_rn_cost(self.same_rn_mask)
      rank_loss_rn_qzt_cost = self.rank_loss_rn_qzt_cost(self.same_rn_mask)

      self.metrics['scalar/rank_loss_batch_gmv'] = rank_loss_batch_gmv
      self.metrics['scalar/rank_loss_rn_pay'] = rank_loss_rn_pay
      self.metrics['scalar/rank_loss_rn_cost'] = rank_loss_rn_cost
      self.metrics['scalar/rank_loss_rn_qzt_cost'] = rank_loss_rn_qzt_cost

      # self.loss = 3*rank_loss_batch_gmv + 12*rank_loss_rn_pay + 3*rank_loss_rn_cost + 0.4*rank_loss_rn_qzt_cost + self.reg_loss
      self.loss = rank_loss_rn_pay + 0.35*rank_loss_rn_cost + 0.01*rank_loss_rn_qzt_cost + self.reg_loss

  def rank_loss_rn_pay(self, mask):
    with tf.name_scope("rank_loss_rn_pay"):
      pairwise_score = self.final_score - tf.transpose(self.final_score)
      pay_label = self.features['pay']
      pairwise_mask = tf.greater(pay_label - tf.transpose(pay_label), 0)
      # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_rn_pay_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_rn_pay_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss

  def rank_loss_batch_gmv(self): #纯在pay上比较 优化gmv
    with tf.name_scope("rank_loss_batch_gmv"):
      pairwise_score = self.final_score - tf.transpose(self.final_score)
      # 针对up_price在自然上空值率过高的情况做一个兜底
      gmv_label1 = self.features['pay']*self.features['up_price']
      gmv_label2 = self.features['pay']*self.features['vp']
      condition = tf.not_equal(gmv_label1,0.0)
      gmv_label = tf.where(condition, gmv_label1, gmv_label2)
      pairwise_gmv_mask = tf.greater(gmv_label - tf.transpose(gmv_label), 0)
      pay_label = self.features['pay']
      pairwise_pay_mask = tf.greater(pay_label + tf.transpose(pay_label), 1) #值为2的位置就是pay和pay对比的位置
      pairwise_mask = tf.logical_and(pairwise_gmv_mask, pairwise_pay_mask)
      self.metrics['scalar/rank_loss_batch_gmv_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask) #only keep score where its mask is true
      self.metrics['scalar/rank_loss_batch_gmv_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss

  def rank_loss_rn_cost(self, mask):
    with tf.name_scope("rank_loss_rn_cost"):
      pairwise_score = self.final_score - tf.transpose(self.final_score)
      cost_label = self.features['ipv']*self.features['bid'] #自然商品的bid为0 会过滤掉自然的点击label
      pairwise_mask = tf.greater(cost_label - tf.transpose(cost_label), 0)
      # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_rn_cost_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_rn_cost_pairwise_score'] = tf.reduce_mean(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss

  def rank_loss_rn_qzt_cost(self, mask):
    with tf.name_scope("rank_loss_rn_qzt_cost"):  
      pairwise_score = self.final_score - tf.transpose(self.final_score)
      cost_label = self.features['ipv']*self.features['qzt_bid_price'] #广告商品和普通自然的qzt_bid_price为0
      pairwise_mask = tf.greater(cost_label - tf.transpose(cost_label), 0)
      # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
      pairwise_mask = tf.logical_and(mask, pairwise_mask)
      self.metrics['scalar/rank_loss_rn_qzt_cost_mask'] = tf.reduce_sum(tf.cast(pairwise_mask,tf.int32))

      # 取出最终logits，并记录metrics
      pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
      self.metrics['scalar/rank_loss_rn_qzt_cost_pairwise_score'] = tf.reduce_sum(pairwise_score)

      pairwise_psudo_label = tf.ones_like(pairwise_score)
      rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        logits=pairwise_score,
        labels=pairwise_psudo_label 
      ))
      rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss
  
  def predictions_op(self):
    with tf.name_scope("{}_Predictions_Op".format(self.name)):
      self.raw_predictions = self.final_score
      self.predictions = tf.sigmoid(self.final_score)
      self.predictions_alpha1 = self.output_layer[:, 0:1]
      self.predictions_alpha2 = self.output_layer[:, 1:2]
      self.predictions_alpha3 = self.output_layer[:, 2:3]

  def metrics_op(self):
    with tf.name_scope("{}_Metrics".format(self.name)):
      with tf.device(self.worker_device):
        logging.info("yyz debug prediction tensor {} label tensor {}".format(self.predictions, self.label))
        self.current_auc, self.total_auc = metrics.auc(labels=self.label,
                                                       predictions=self.predictions,
                                                       num_thresholds=2000)
        self.current_cvr_auc, self.total_cvr_auc = metrics.auc(labels=self.features['pay'],
                                                       predictions=self.predictions,
                                                       num_thresholds=2000)
      # scalar
      self.metrics['scalar/loss'] = self.loss
      self.metrics['scalar/reg_loss'] = self.reg_loss
      self.metrics['scalar/auc'] = self.current_auc
      self.metrics['scalar/cvr_auc'] = self.current_cvr_auc
      self.metrics['scalar/total_auc'] = self.total_auc
      self.metrics['scalar/total_cvr_auc'] = self.total_cvr_auc
      self.metrics['scalar/label_mean'] = tf.reduce_mean(self.label)
      # self.metrics['scalar/logits_mean'] = tf.reduce_mean(self.logits)
      self.metrics['scalar/raw_predictions_mean'] = tf.reduce_mean(self.raw_predictions)
      self.metrics['scalar/predictions_mean'] = tf.reduce_mean(self.predictions)

      self.feature_mean() 

  def mark_output(self):
    with tf.name_scope("{}_Mark_Output".format(self.name)):
      # logistic1 = tf.identity(self.raw_predictions, name="rank_predict_raw_score")
      logistic1 = tf.identity(self.predictions_alpha1, name="rank_predict_alpha1")
      logistic2 = tf.identity(self.predictions_alpha2, name="rank_predict_alpha2")
      logistic3 = tf.identity(self.predictions_alpha3, name="rank_predict_alpha3")

  # 用来打印各个变量tensor的值
  def feature_mean(self):
    with tf.name_scope("feature_mean"):
      # dense tensor
      for feature_name, feature_value in self.features.items():
        if isinstance(feature_value, tf.Tensor) and feature_value.dtype == tf.float32:
          self.metrics["raw_feature_mean/{}".format(feature_name)] = tf.reduce_mean(feature_value, name=feature_name)