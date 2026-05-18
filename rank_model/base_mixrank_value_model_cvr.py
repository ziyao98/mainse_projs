# coding=utf-8
import tensorflow as tf
from tensorflow.contrib import layers

# from model_ops import utils
# from model_ops.attention import multihead_attention, feedforward
from model_ops.tflog import tflogger as logging
from tensorflow.contrib.framework.python.ops import arg_scope
from rank_model.base_model import BaseModel
# from tensorflow.python.ops import variable_scope
from model_ops import ops as base_ops, metrics
# import utils.checkpoint_utils_v2 as checkpoint_utils
# from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
# from model_ops import fc
# from tensorflow.contrib.framework.python.ops import variables as contrib_variables
# from tensorflow.python.ops import nn_ops



class MixRankValueModelCvr(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CVR"):
    super(MixRankValueModelCvr, self).__init__(model_config,
                                                                     training_config,
                                                                     fg,
                                                                     mc,
                                                                     name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns', 'loss_columns']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns']

    self.itemlist_len = 0


  def build_model(self):
    self.embedding_layer()
    self.dnn_layer()
    self.logits_layer()

  def embedding_layer(self):
    super(MixRankValueModelCvr, self).embedding_layer()


  def dnn_layer(self):
      super(MixRankValueModelCvr, self).dnn_layer()

  def logits_layer(self):
      super(MixRankValueModelCvr, self).logits_layer()

  def update_op(self):
    super(MixRankValueModelCvr, self).update_op()
    # check the op in original update op collection
    # update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
    # assert (len(update_ops) == 0)
    #
    # self.update_ops = []
    # update_ops = tf.get_collection(self.name)
    # logging.info("{} model, update op collection name: {}, length:{}".format(self.name, self.name, len(update_ops)))
    # for update_op in update_ops:
    #   logging.info("{} model updae op: {}".format(self.name, update_op))
    #   self.update_ops.append(update_op)

  def reg_loss(self):
    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    self.reg_losses = []
    for reg_loss in reg_losses:
      if reg_loss.name.startswith(self.name) or reg_loss.name.startswith('Share'):
        self.reg_losses.append(reg_loss)

    self.reg_loss = tf.reduce_sum(self.reg_losses)


  def metrics_op(self):
    with tf.name_scope("{}_Metrics".format(self.name)):
      with tf.device(self.worker_device):
        if self.name == 'CVR' and self.training_config.label_with_yushou:
          label = self.features['label_presale']
        else:
          label = self.label
        self.current_auc, self.total_auc = metrics.auc(labels=label,
                                                       predictions=self.predictions,
                                                       num_thresholds=2000)
        if hasattr(self, 'quant_predictions'):
          quant_current_auc, quant_total_auc = metrics.auc(
            labels=label,
            predictions=self.quant_predictions,
            num_thresholds=2000)
          self.metrics['scalar/quant_auc'] = quant_current_auc
          self.metrics['scalar/quant_total_auc'] = quant_total_auc
          self.metrics['scalar/quant_auc_diff'] = quant_current_auc - self.current_auc
          self.metrics['scalar/quant_total_auc_diff'] = quant_total_auc - self.total_auc
      # scalar
      self.metrics['scalar/loss'] = self.loss
      self.metrics['scalar/reg_loss'] = self.reg_loss
      self.metrics['scalar/auc'] = self.current_auc
      self.metrics['scalar/total_auc'] = self.total_auc
      self.metrics['scalar/label_mean'] = tf.reduce_mean(label)
      self.metrics['scalar/logits_mean'] = tf.reduce_mean(self.logits)
      self.metrics['scalar/predictions_mean'] = tf.reduce_mean(self.predictions)


  def trace_sample_op(self):
    self.sample_trace_dict["id"] = self.id
    self.sample_trace_dict["predictions"] = self.predictions
    if self.name == 'CVR' and self.training_config.label_with_yushou:
      self.sample_trace_dict["label"] = self.features['label_presale']
    else: 
      self.sample_trace_dict["label"] = self.features["label"]
    for feature in self.training_config.gauc:
      try:
        self.sample_trace_dict[feature] = tf.sparse_tensor_to_dense(self.features[feature], default_value="")
      except:
        self.sample_trace_dict[feature] = self.features[feature]

  def loss_op(self):
    with tf.name_scope("{}_Loss_Op".format(self.name)):
      label = self.label
      if self.name == 'CVR' and self.training_config.label_with_yushou:
        label = self.features['label_presale']
      self.loss = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(
          logits=self.logits,
          labels=label))
      self.loss = self.loss + self.reg_loss