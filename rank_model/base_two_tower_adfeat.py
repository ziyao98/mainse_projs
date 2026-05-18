import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.python.ops import variable_scope

from model_ops import fc
from model_ops import ops as base_ops
from model_ops import utils
from model_ops.tflog import tflogger as logging
from rank_model.base_two_tower import BaseTwoTower
import utils.checkpoint_utils_v2 as checkpoint_utils


class BaseTwoTowerAdfeat(BaseTwoTower):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(BaseTwoTowerAdfeat, self).__init__(model_config,
                                                 training_config,
                                                 fg,
                                                 mc,
                                                 name)
        self.main_column_blocks = ['user_columns', 'query_columns', 'item_columns']
        self.main_column_adfeat_blocks = ['main_adfeat', 'main_adfeat_1', 'main_adfeat_2']
        self.bias_column_blocks = ['user_columns', 'query_columns', 'ui_columns']
        self.bias_column_adfeat_blocks = ['bias_adfeat', 'bias_adfeat_1']

    def dnn_layer(self):
        self.main_net()
        self.bias_net()
        self.warmstart_net()

    def main_net(self):
        main_net_layer = []
        for block_name in self.main_column_blocks:
            if not self.layer_dict.has_key(block_name):
                logging.warn('[Main net, layer dict] does not has block : {}'.format(block_name))
                continue
            main_net_layer.append(self.layer_dict[block_name])
        main_net_layer_adfeat = []
        for block_name in self.main_column_adfeat_blocks:
            if not self.layer_dict.has_key(block_name):
                logging.warn('[Main net add feature, layer dict] does not has block : {}'.format(block_name))
                continue
            main_net_layer_adfeat.append(self.layer_dict[block_name])

        with tf.variable_scope(name_or_scope="{}_Main_Score_Network".format(
                self.training_config.share_name if self.training_config.share_name is not None else self.name),
                partitioner=base_ops.partitioner(self.config.ps_num,
                                                 self.training_config.dnn_partition_size),
                reuse=tf.AUTO_REUSE):
            self.main_net = tf.concat(values=main_net_layer, axis=1)
            if len(main_net_layer_adfeat) > 0:
                self.main_net = [self.main_net] + main_net_layer_adfeat

            with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                for layer_id, num_hidden_units in enumerate(self.config.dnn_hidden_units):
                    with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                        self.main_net = fc.fully_connected(self.main_net,
                                                           num_hidden_units,
                                                           utils.getActivationFunctionOp(self.config.activation_op),
                                                           scope=dnn_hidden_layer_scope,
                                                           variables_collections=[self.collections_dnn_hidden_layer],
                                                           outputs_collections=[self.collections_dnn_hidden_output],
                                                           normalizer_fn=layers.batch_norm,
                                                           normalizer_params={"scale": True,
                                                                              "is_training": self.is_training},
                                                           variance=self.training_config.main_var
                                                           )
                        if self.training_config.drop_out:
                            self.main_net = layers.dropout(self.main_net, keep_prob=self.training_config.keep_prob,
                                                           is_training=self.is_training)

    def bias_net(self):
        bias_net_layer = []
        for block_name in self.bias_column_blocks:
            if not self.layer_dict.has_key(block_name):
                logging.warn('[Bias net, layer dict] does not has block : {}'.format(block_name))
                continue
            bias_net_layer.append(self.layer_dict[block_name])
        bias_net_layer_adfeat = []
        for block_name in self.bias_column_adfeat_blocks:
            if not self.layer_dict.has_key(block_name):
                logging.warn('[Main net add feature, layer dict] does not has block : {}'.format(block_name))
                continue
            bias_net_layer_adfeat.append(self.layer_dict[block_name])

        with tf.variable_scope(name_or_scope="{}_Bias_Score_Network".format(
                self.training_config.share_name if self.training_config.share_name is not None else self.name),
                partitioner=base_ops.partitioner(self.config.ps_num,
                                                 self.training_config.dnn_partition_size),
                reuse=tf.AUTO_REUSE):

            self.bias_net = tf.concat(values=bias_net_layer, axis=1)
            if len(bias_net_layer_adfeat) > 0:
                self.bias_net = [self.bias_net] + bias_net_layer_adfeat

            with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                for layer_id, num_hidden_units in enumerate(self.config.bias_dnn_hidden_units):
                    with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                        self.bias_net = fc.fully_connected(self.bias_net,
                                                           num_hidden_units,
                                                           utils.getActivationFunctionOp(self.config.activation_op),
                                                           scope=dnn_hidden_layer_scope,
                                                           variables_collections=[self.collections_dnn_hidden_layer],
                                                           outputs_collections=[self.collections_dnn_hidden_output],
                                                           normalizer_fn=layers.batch_norm,
                                                           normalizer_params={"scale": True,
                                                                              "is_training": self.is_training},
                                                           variance=self.training_config.bias_var
                                                           )

    def warmstart_net(self):
        if self.config.warmstart and self.config.dnn_checkpoint_dir is not None:
            with tf.name_scope(name="Partially_recovery"):
                if self.config.warmstart_main_net:
                    logging.info("Warmtart {}_Main_Score_Network".format(self.name))
                    checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                          {"{}_Main_Score_Network/".format(
                                                              self.training_config.share_name if self.training_config.share_name is not None else self.name): "{}_Main_Score_Network/".format(
                                                              self.training_config.share_name if self.training_config.share_name is not None else self.name)})

                if self.config.warmstart_bias_net:
                    logging.info("Warmtart {}_Bias_Score_Network".format(self.name))
                    checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                          {"{}_Bias_Score_Network/".format(
                                                              self.training_config.share_name if self.training_config.share_name is not None else self.name): "{}_Bias_Score_Network/".format(
                                                              self.training_config.share_name if self.training_config.share_name is not None else self.name)})

    def logits_layer(self):
        super(BaseTwoTowerAdfeat, self).logits_layer()
        if self.config.warmstart and self.config.dnn_checkpoint_dir is not None:
            with tf.name_scope(name="Partially_recovery"):
                if self.config.warmstart_main_logits_layer:
                    logging.info("Warmstart {}_Logits/main_net/".format(self.name))
                    checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                          {"{}_Logits/main_net/".format(
                                                              self.name): "{}_Logits/main_net/".format(
                                                              self.name)})
                if self.config.warmstart_bias_logits_layer:
                    logging.info("Warmstart {}_Logits/bias_net/".format(self.name))
                    checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                          {"{}_Logits/bias_net/".format(
                                                              self.name): "{}_Logits/bias_net/".format(
                                                              self.name)})
                if self.config.warmstart_bias_weight:
                    logging.info("Warmstart {}_Logits/bias_weight/".format(self.name))
                    checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                          {"{}_Logits/bias_weight/".format(
                                                              self.name): "{}_Logits/bias_weight/".format(
                                                              self.name)})

    def training_op(self):
        super(BaseTwoTowerAdfeat, self).training_op()
        if self.config.warmstart and self.config.warmstart_optimize_layer and self.config.dnn_checkpoint_dir is not None:
            with tf.name_scope(name="Partially_recovery"):
                logging.info("Warmstart Optimize_Layer")
                checkpoint_utils.init_from_checkpoint(self.config.dnn_checkpoint_dir,
                                                      {"Optimize_Layer/": "Optimize_Layer/"})
