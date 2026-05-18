# coding=utf-8
import tensorflow as tf
from tensorflow.contrib import layers

from model_ops import utils
from tensorflow.contrib.framework.python.ops import variables as contrib_variables
# from model_ops.attention import multihead_attention, feedforward
from model_ops.tflog import tflogger as logging
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.python.ops import nn_ops
from rank_model.base_model import BaseModel
from tensorflow.python.ops import variable_scope
from model_ops import ops as base_ops, metrics
# import utils.checkpoint_utils_v2 as checkpoint_utils
# from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
# from model_ops import fc
# from tensorflow.contrib.framework.python.ops import variables as contrib_variables
# from tensorflow.python.ops import nn_ops



class MixRankValueModelCvrBias(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CVR"):
    super(MixRankValueModelCvrBias, self).__init__(model_config,
                                                                     training_config,
                                                                     fg,
                                                                     mc,
                                                                     name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ctr_score_columns' ,'ranking_score_columns']
    self.main_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ctr_score_columns' ,'ranking_score_columns']
    self.bias_column_blocks = ['user_columns', 'query_columns', 'ui_columns']

    self.itemlist_len = 0


  def build_model(self):
    self.embedding_layer()
    self.dnn_layer()
    self.logits_layer()

  def embedding_layer(self):
    super(MixRankValueModelCvrBias, self).embedding_layer()



  def dnn_layer(self):
        self.main_net()
        self.bias_net()

  def main_net(self):
        main_net_layer = []
        for block_name in self.main_column_blocks:
            if not self.layer_dict.has_key(block_name):
                logging.warn('[Main net, layer dict] does not has block : {}'.format(block_name))
                continue
            main_net_layer.append(self.layer_dict[block_name])
        with tf.variable_scope(name_or_scope="{}_Main_Score_Network".format(self.name),
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.dnn_partition_size)):
            self.main_net = tf.concat(values=main_net_layer, axis=1)
            with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                for layer_id, num_hidden_units in enumerate(self.config.dnn_hidden_units):
                    with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                        self.main_net = layers.fully_connected(
                            self.main_net,
                            num_hidden_units,
                            utils.getActivationFunctionOp(self.config.activation_op),
                            scope=dnn_hidden_layer_scope,
                            variables_collections=[self.collections_dnn_hidden_layer],
                            outputs_collections=[self.collections_dnn_hidden_output],
                            normalizer_fn=layers.batch_norm,
                            normalizer_params={"scale": True, "is_training": self.is_training})
                        

  def bias_net(self):
        bias_net_layer = []
        for block_name in self.bias_column_blocks:
            if not self.layer_dict.has_key(block_name):
                logging.warn('[Bias net, layer dict] does not has block : {}'.format(block_name))
                continue
            bias_net_layer.append(self.layer_dict[block_name])
        with tf.variable_scope(name_or_scope="{}_Bias_Score_Network".format(self.name),
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.dnn_partition_size)):
            self.bias_net = tf.concat(values=bias_net_layer, axis=1)
            with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                for layer_id, num_hidden_units in enumerate(self.config.bias_dnn_hidden_units):
                    with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                        self.bias_net = layers.fully_connected(
                            self.bias_net,
                            num_hidden_units,
                            utils.getActivationFunctionOp(self.config.activation_op),
                            scope=dnn_hidden_layer_scope,
                            variables_collections=[self.collections_dnn_hidden_layer],
                            outputs_collections=[self.collections_dnn_hidden_output],
                            normalizer_fn=layers.batch_norm,
                            normalizer_params={"scale": True, "is_training": self.is_training})
                        

  def logits_layer(self):
        with tf.variable_scope(name_or_scope="{}_Logits".format(self.name),
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.dnn_partition_size),
                               reuse=tf.AUTO_REUSE) as dnn_logits_scope:
            with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                self.main_logits = layers.linear(
                    self.main_net,
                    1,
                    scope="main_net",
                    variables_collections=[self.collections_dnn_hidden_layer],
                    outputs_collections=[self.collections_dnn_hidden_output],
                    biases_initializer=None)
                self.bias_logits = layers.linear(
                    self.bias_net,
                    1,
                    scope="bias_net",
                    variables_collections=[self.collections_dnn_hidden_layer],
                    outputs_collections=[self.collections_dnn_hidden_output],
                    biases_initializer=None)
                self.bias = contrib_variables.model_variable(
                    'bias_weight',
                    shape=[1],
                    initializer=tf.zeros_initializer(),
                    trainable=True)
                self.logits = nn_ops.bias_add(self.main_logits + self.bias_logits, self.bias)


  # def bias_net(self):
  #   bias_net_layer = []
  #   for block_name in self.user_feature:
  #     if not self.layer_dict.has_key(block_name):
  #       logging.warn('[Bias net, layer dict] does not has block : {}'.format(block_name))
  #       continue
  #     bias_net_layer.append(self.layer_dict[block_name])
  #   with tf.variable_scope(name_or_scope="{}_Bias_Score_Network".format(self.name),
  #                          partitioner=base_ops.partitioner(self.config.ps_num,
  #                                                           self.training_config.dnn_partition_size)):
  #     self.bias_net = tf.concat(values=bias_net_layer, axis=1)
  #     with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
  #       for layer_id, num_hidden_units in enumerate(self.config.bias_dnn_hidden_units):
  #         with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
  #           self.bias_net = fc.fully_connected(self.bias_net,
  #                                              num_hidden_units,
  #                                              utils.getActivationFunctionOp(self.config.activation_op),
  #                                              scope=dnn_hidden_layer_scope,
  #                                              variables_collections=[self.collections_dnn_hidden_layer],
  #                                              outputs_collections=[self.collections_dnn_hidden_output],
  #                                              normalizer_fn=layers.batch_norm,
  #                                              normalizer_params={"scale": True, "is_training": self.is_training,
  #                                                                 "updates_collections": self.name},
  #                                              variance=self.training_config.bias_var
  #                                              )
  #
  #   with tf.variable_scope(name_or_scope="{}_Logits".format(self.name),
  #                          partitioner=base_ops.partitioner(self.config.ps_num,
  #                                                           self.training_config.dnn_partition_size)):
  #     self.bias_logits = layers.linear(
  #       self.bias_net,
  #       1,
  #       scope="bias_net",
  #       variables_collections=[self.collections_dnn_hidden_layer],
  #       outputs_collections=[self.collections_dnn_hidden_output],
  #       biases_initializer=None)

  def update_op(self):
    super(MixRankValueModelCvrBias, self).update_op()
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

