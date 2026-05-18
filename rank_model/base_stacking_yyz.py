import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.contrib.framework.python.ops import variables as contrib_variables
from tensorflow.python.ops import nn_ops
from tensorflow.python.ops import variable_scope

from model_ops import ops as base_ops, metrics
from model_ops import utils
from model_ops.tflog import tflogger as logging
from rank_model.base_model import BaseModel
from model_ops import fc
from tensorflow.contrib.layers.python.layers import initializers

class BaseStackingY(BaseModel):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(BaseStackingY, self).__init__(model_config,
                                           training_config,
                                           fg,
                                           mc,
                                           name)
        self.column_blocks = ['user_id_columns', 'user_stat_columns', 'user_qc_columns', 'query_id_columns',
                              'query_stat_columns', 'item_id_columns', 'item_stat_columns',
                              'item_ppl_columns', 'score_columns']
        self.main_column_blocks = ['user_id_columns', 'user_stat_columns', 'user_qc_columns', 'query_id_columns',
                                   'query_stat_columns', 'item_id_columns', 'item_stat_columns', 'item_ppl_columns',
                                   'score_columns']
        self.bias_column_blocks = ['user_id_columns', 'user_stat_columns', 'user_qc_columns', 'query_id_columns',
                                   'query_stat_columns']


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
            for layer_id, num_hidden_units in enumerate(self.config.dnn_hidden_units):
                with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                    self.main_net = fc.fully_connected(self.main_net,
                                                       num_hidden_units,
                                                       utils.getActivationFunctionOp(
                                                           self.config.activation_op),
                                                       scope=dnn_hidden_layer_scope,
                                                       variables_collections=[
                                                           self.collections_dnn_hidden_layer],
                                                       outputs_collections=[
                                                           self.collections_dnn_hidden_output],
                                                       normalizer_fn=layers.batch_norm,
                                                       normalizer_params={"scale": True,
                                                                          "is_training": self.is_training},
                                                       variance=self.training_config.main_var
                                                       )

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
            for layer_id, num_hidden_units in enumerate(self.config.bias_dnn_hidden_units):
                with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                    self.bias_net = fc.fully_connected(self.bias_net,
                                                       num_hidden_units,
                                                       utils.getActivationFunctionOp(
                                                           self.config.activation_op),
                                                       scope=dnn_hidden_layer_scope,
                                                       variables_collections=[
                                                           self.collections_dnn_hidden_layer],
                                                       outputs_collections=[
                                                           self.collections_dnn_hidden_output],
                                                       normalizer_fn=layers.batch_norm,
                                                       normalizer_params={"scale": True,
                                                                          "is_training": self.is_training},
                                                       variance=self.training_config.main_var
                                                       )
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


    def loss_op(self):
        with tf.name_scope("{}_Loss_Op".format(self.name)):
            self.loss = self.reg_loss
            # logging.info("DEBUG: cvr_rank_loss_type:{}".format(self.training_config.cvr_rank_loss_type))
            # cvr_rank_loss = self.rank_loss_v1()
            # self.loss += cvr_rank_loss
            # self.metrics['scalar/cvr_rank_loss'] = cvr_rank_loss
            ce_loss = tf.nn.sigmoid_cross_entropy_with_logits(
                            logits=self.logits,
                            labels=self.label)
            ce_loss = tf.reduce_mean(ce_loss)
            self.loss += ce_loss
            self.metrics['scalar/ce_loss'] = ce_loss

    def rank_loss_v1(self):
        logits = self.logits
        labels = self.label
        pairwise_logits = logits - tf.transpose(logits)
        logging.info("[rank_loss] pairwise logits: {}".format(pairwise_logits))
        pairwise_mask = tf.greater(labels - tf.transpose(labels), 0)
        logging.info("[rank_loss] mask: {}".format(pairwise_mask))
        pairwise_logits = tf.boolean_mask(pairwise_logits, pairwise_mask)
        logging.info("[rank_loss]: after masking: {}".format(pairwise_logits))
        pairwise_psudo_labels = tf.ones_like(pairwise_logits)
        rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            logits=pairwise_logits,
            labels=pairwise_psudo_labels
        ))
        # set rank loss to zero if a batch has no positive sample.
        rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)

        return rank_loss

    def metrics_op(self):
        with tf.name_scope("{}_Metrics".format(self.name)):
            with tf.device(self.worker_device):
                # xg = self.features['xg_zy']
                # filter vb,vu = 0 in AUC.
                labels = self.label
                predictions = self.predictions
                # online_rank_scores = xg
                #online_rank_scores = tf.Print(vu, [vu, vb, xg, labels, predictions], summarize=1024)
                if 'vb_zy' in self.features and 'vu_zy' in self.features:
                    vu = self.features['vu_zy']
                    vb = self.features['vb_zy']
                    filter = tf.logical_and(tf.not_equal(vb, tf.zeros_like(vb)), tf.not_equal(vu, tf.zeros_like(vu)))
                    labels = tf.boolean_mask(labels, filter)
                    predictions = tf.boolean_mask(predictions, filter)
                    online_rank_scores = tf.boolean_mask(online_rank_scores, filter)
                self.current_auc, self.total_auc = metrics.auc(labels=labels,
                                                               predictions=predictions,
                                                               num_thresholds=2000)

                # self.online_auc, self.online_total_auc = metrics.auc(labels=labels,
                #                                                      predictions=online_rank_scores,
                #                                                      num_thresholds=2000)
            # scalar
            self.metrics['scalar/loss'] = self.loss
            self.metrics['scalar/reg_loss'] = self.reg_loss
            self.metrics['scalar/auc'] = self.current_auc
            self.metrics['scalar/total_auc'] = self.total_auc
            # self.metrics['scalar/online_auc'] = self.online_auc
            # self.metrics['scalar/online_total_auc'] = self.online_total_auc
            # self.metrics['scalar/diff_auc'] = self.current_auc - self.online_auc
            # self.metrics['scalar/diff_total_auc'] = self.total_auc - self.online_total_auc
            self.metrics['scalar/label_mean'] = tf.reduce_mean(self.label)
            self.metrics['scalar/logits_mean'] = tf.reduce_mean(self.logits)
            self.metrics['scalar/predictions_mean'] = tf.reduce_mean(self.predictions)
            # self.metrics['scalar/online_rank_score_avg'] = tf.reduce_mean(online_rank_scores)

            # debug.
            if 'vb_zy' in self.features and 'vu_zy' in self.features:
                vu = self.features['vu_zy']
                vb = self.features['vb_zy']
                self.metrics['scalar/vb_avg'] = tf.reduce_mean(vb)
                self.metrics['scalar/vb_zero_percent'] = tf.reduce_mean(
                    tf.where(tf.equal(vb, tf.zeros_like(vb)), tf.ones_like(vb), tf.zeros_like(vb)))
                self.metrics['scalar/vu_avg'] = tf.reduce_mean(vu)
                self.metrics['scalar/vu_zero_percent'] = tf.reduce_mean(
                    tf.where(tf.equal(vu, tf.zeros_like(vu)), tf.ones_like(vu), tf.zeros_like(vu)))
