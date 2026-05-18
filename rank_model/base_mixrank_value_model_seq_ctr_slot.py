# coding=utf-8
import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.python.ops import variable_scope

from model_ops import utils
from model_ops.attention import multihead_attention, feedforward
from model_ops.tflog import tflogger as logging
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
import utils.checkpoint_utils_v2 as checkpoint_utils
from rank_model.base_model import BaseModel
from collections import OrderedDict
from tensorflow.python.framework import ops
# from tensorflow.python.ops import variable_scope
from model_ops import ops as base_ops, metrics
import numpy as np


class MixRankValueModelCtrSeqSlot(BaseModel):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(MixRankValueModelCtrSeqSlot, self).__init__(model_config,
                                                   training_config,
                                                   fg,
                                                   mc,
                                                   name)

        self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns', 'ranking_score_columns', 'mainse_seq_length', 'ad_seq_length', 'page_pos', 'add_columns']
        self.atten_blocks = self.training_config.atten_columns.split('|')
        self.seq_column_blocks = ['mainse_seq', 'ad_seq']
        self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns' ,'ranking_score_columns', 'mainse_seq', 'ad_seq', 'add_columns']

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
                                                                                self.fg.feature_columns_from_column_names(
                                                                                column_names),
                                                                                scope=scope)
                if block_name == "page_pos":
                    self.layer_dict[block_name + "_page_pos"] = tf.sparse_tensor_to_dense(self.features["page_pos"], default_value="0")

        with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.embedding_partitino_size),
                               reuse=tf.AUTO_REUSE) as scope:
            for block_name in self.seq_column_blocks:  # opt_seq
                if (not self.mc.seq_has_block(block_name) or
                        len(self.mc.get_seq_column_names_by_block_name(block_name)) == 0):
                    logging.warn('[Fetch embedding, seq mc conf] does not has block : {}'.format(block_name))
                    continue

                # seq_len = self.fg.get_seq_len_by_block_name(block_name)
                column_names = self.mc.get_seq_column_names_by_block_name(block_name)
                max_len = self.fg.get_seq_len_by_block_name(block_name)  # 理论上应该是fg里写死的序列上限

                seq_features = {}
                for key, value in self.features.items():  # "opt_seq_pricerank", Tf.Tensor [?,50,1]
                    for column in column_names:  # "pricerank"
                        if key == block_name + "_" + column:
                            # seq_features[key[len(block_name) + 1:]] = value # seq_features[column]=value ?
                            seq_features[column] = value
                            logging.info(
                                "============={} value shape {}=============".format(key, value.get_shape().as_list()))
                print
                "=============fg_seq_features==========", seq_features
                fg_seq_columns = self.fg.seq_feature_columns_from_column_names_by_block_name(column_names, block_name)
                print
                "=============fg_seq_columns_origin==========", fg_seq_columns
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

                # seq mask
                seq_real_length_name = '{}_length'.format(block_name)
                seq_real_length = self.layer_dict[seq_real_length_name]  # value; column_type is real value
                seq_real_length = tf.minimum(seq_real_length, max_len)
                sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)

                sequence_stack = tf.reshape(sequence_layer,
                                            [-1, max_len, sequence_layer.get_shape()[-1].value])  # [?,50,80]


                sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
                sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                     sequence_2d, tf.zeros_like(sequence_2d)),
                                            tf.shape(sequence_stack))
                self.sequence_layer_dict[block_name] = sequence_stack  # target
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
                                       partitioner=base_ops.partitioner(self.config.ps_num,
                                                                        self.training_config.dnn_partition_size),
                                       reuse=tf.AUTO_REUSE) as scope:

                    max_len = self.fg.get_seq_len_by_block_name(block_name)  # used in non orc_reader
                    sequence_length = self.layer_dict[
                        '{}_length'.format(block_name)]  # value; column_type is real value
                    seq_real_length = tf.minimum(sequence_length, max_len)
                    sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)

                    sequence = self.sequence_layer_dict[block_name]  # after embedding [B, seq_length, emb_size*N]
                    logging.info('sequence shape {}'.format(sequence.get_shape().as_list()))
                    logging.info('sequence_mask shape {}'.format(sequence_mask.get_shape().as_list()))

                    attention_layer = []
                    for atten_block_name in self.atten_blocks:
                        if not self.layer_dict.has_key(atten_block_name):
                            logging.warn(
                                '[Attention layer, layer dict] does not has block : {}'.format(atten_block_name))
                            continue
                        attention_layer.append(self.layer_dict[atten_block_name])

                    if len(attention_layer) == 0:
                        raise RuntimeError("No existing attention layer.")

                    attention_layer = tf.concat(attention_layer,
                                                axis=1)  # [[B, emb_size],...,[B, emb_size]] -> [B, emb_size * n]
                    attention = tf.expand_dims(attention_layer, 1)  # [B, 1, emb_size * n]
                    ua_item_vec, uatt_vec = multihead_attention(queries=attention,
                                                                keys=sequence,
                                                                num_units=num_units,
                                                                num_output_units=2 * num_units,
                                                                activation_fn=utils.getActivationFunctionOp(
                                                                    self.config.activation_op),
                                                                scope="user_layer_attention",
                                                                atten_mode=self.config.atten_mode,
                                                                reuse=tf.AUTO_REUSE,
                                                                key_masks=sequence_mask,
                                                                query_masks=tf.sequence_mask(
                                                                    tf.ones_like(attention[:, 0, 0], dtype=tf.int32),
                                                                    1),
                                                                variables_collections=[
                                                                    self.atten_collections_dnn_hidden_layer],
                                                                outputs_collections=[
                                                                    self.atten_collections_dnn_hidden_output],
                                                                atten_weights_collections=[
                                                                    self.atten_collections_uq_atten_weights],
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

    # [B,14]
    def logits_layer(self):
        with tf.variable_scope(name_or_scope="{}_Logits".format(self.name),
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.dnn_partition_size)) as dnn_logits_scope:
            with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
                self.logits = layers.linear(
                    self.dnn_net,
                    15,
                    scope=dnn_logits_scope,
                    variables_collections=[self.collections_dnn_hidden_layer],
                    outputs_collections=[self.collections_dnn_hidden_output])

    def update_op(self):
        super(MixRankValueModelCtrSeqSlot, self).update_op()

    def metrics_op(self):
        with tf.name_scope("{}_Metrics".format(self.name)):
            with tf.device(self.worker_device):
                label = self.label

                for i in range(15):
                    pred = self.predictions[:, i:i + 1]
                    self.current_auc, self.total_auc = metrics.auc(labels=label,
                                                                   predictions=pred,
                                                                   num_thresholds=2000)
                    self.metrics['scalar/{}_auc'.format(str(i))] = self.current_auc
                    self.metrics['scalar/{}_total_auc'.format(str(i))] = self.total_auc
            # scalar
            self.metrics['scalar/loss'] = self.loss
            self.metrics['scalar/reg_loss'] = self.reg_loss
            self.metrics['scalar/auc'] = self.current_auc
            self.metrics['scalar/total_auc'] = self.total_auc
            self.metrics['scalar/label_mean'] = tf.reduce_mean(label)

            for i in range(15):
                # [[1],[3]] [B,1]
                # [[[0,1,0,...,0],[0,0,0,1,..,0]]]  [B,1,15]
                one_hot_tensor = tf.one_hot(self.page_pos, depth=15, axis=-1)
                # [B,1,15] -> [B,15]
                one_hot_tensor = tf.squeeze(one_hot_tensor, axis=1)
                # 下面的操作都是取第i列
                la = one_hot_tensor[:, i:i + 1]
                lo = self.logits[:, i:i + 1]
                pr = self.predictions[:, i:i + 1]
                label = tf.reshape(label, [-1, 1])
                page_pos_label = la * label # 只有位置对 且label为1 才会被记为1

                self.metrics['scalar/pos_{}_label_mean'.format(str(i))] = tf.reduce_mean(page_pos_label)
                self.metrics['scalar/pos_{}_logits_mean'.format(str(i))] = tf.reduce_mean(lo)
                self.metrics['scalar/pos_{}_predictions_mean'.format(str(i))] = tf.reduce_mean(pr)

    def predictions_op(self):
        with tf.name_scope("{}_Predictions_Op".format(self.name)):
            self.predictions = tf.sigmoid(self.logits)
            self.page_pos_trace = self.page_pos

    def trace_sample_op(self):
        self.sample_trace_dict["id"] = self.id
        self.sample_trace_dict["predictions"] = self.predictions
        self.sample_trace_dict["page_pos"] = self.page_pos_trace
        self.sample_trace_dict["label"] = self.features["label"]
        for feature in self.training_config.gauc:
            try:
                self.sample_trace_dict[feature] = tf.sparse_tensor_to_dense(self.features[feature], default_value="")
            except:
                self.sample_trace_dict[feature] = self.features[feature]

    def reg_loss(self):
        reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
        self.reg_losses = []
        for reg_loss in reg_losses:
            if reg_loss.name.startswith(self.name) or reg_loss.name.startswith('Share'):
                self.reg_losses.append(reg_loss)

        self.reg_loss = tf.reduce_sum(self.reg_losses)

    def loss_op(self):
        with tf.name_scope("{}_Loss_Op".format(self.name)):
            label = self.label
            self.page_pos = tf.string_to_number(self.layer_dict['page_pos_page_pos'], out_type=tf.float32)
            self.page_pos = tf.cast(self.page_pos, dtype=tf.int32)
            self.page_pos = tf.clip_by_value(self.page_pos, 0, 14)

            batch_size = tf.shape(self.logits)[0]
            batch_indices = tf.range(batch_size) # [0,1,2,...,B]
            batch_indices = tf.expand_dims(batch_indices, axis=1)
            combined_indices = tf.concat([batch_indices, self.page_pos], axis=1) # [[0,pos0],[1,pos1],...,[B,posB]]
            # 提取每条数据中和pos位置对应的logits值
            logits = tf.gather_nd(self.logits, combined_indices) # [0.3,0.2,...,0.5]

            logits = tf.reshape(logits, [-1, 1])
            label = tf.reshape(label, [-1, 1])

            self.loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    logits=logits,
                    labels=label))
            self.loss = self.loss + self.reg_loss

            #num_params = self.count_trainable_params(ops.get_collection(ops.GraphKeys.TRAINABLE_VARIABLES))
            #print("num_params: {}".format(num_params)) 1091799

    def count_trainable_params(self, trainable_variables, except_var_key="Embedding"):
        total_params = 0
        for var in trainable_variables:
            if except_var_key and except_var_key in var.name:
                continue
            total_params += int(np.prod(var.shape))
        return total_params