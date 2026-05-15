#-*- coding: utf-8 -*-

import random
import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.python.ops import variable_scope
from collections import OrderedDict
from tensorflow.python.framework import ops
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
from context.prada_context import PradaContext

from Models.UserDefinedModel.Base.AbstractBaseModel import AbstractBaseModel
from ModuleBlocks.Attention import multihead_attention, feedforward, hiformer_gated_MHSA
from Ops import BasicOps, ParallelOps, OptimOps, SummaryOps, MetricOps
from ModuleBlocks.MTL import mmoe_mlp

random.seed(42)

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("MixrankCtrUvmUpgradeIpvPayGatedHiformer152M", "./MixrankCtrUvmUpgradeIpvPayGatedHiformer152M.log")

# 172M
class MixrankCtrUvmUpgradeIpvPayGatedHiformer152M(AbstractBaseModel):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(MixrankCtrUvmUpgradeIpvPayGatedHiformer152M, self).__init__(model_config, training_config, fg, mc, name)

        self.block_name_to_emb_tensor_dict = OrderedDict()
        self.sample_trace_dict = OrderedDict()

        self.column_blocks = ['rn_attr_columns',
                              'user_attr1_columns',
                              'user_attr2_columns',
                              'user_attr3_columns',
                              'user_stat1_columns',
                              'user_stat2_columns',
                              'query_attr_columns',
                              'query_stat_columns',
                              'item_attr_columns',
                              'item_stat_columns',
                              'item_up_ch_columns',
                              'item_up_s_columns',
                              'item_price_columns',
                              'item_context1_columns',
                              'item_context2_columns',
                              'qi_stat_columns',
                              'ui_stat_columns',
                              'attention_uq',
                              'mainse_seq_length',
                              'ad_seq_length',
                              'opt_seq_length',
                              'client_seq_length',
                              'pvexpose_seq_length',
                              'search_click_seq_length',
                              'offline_page_seq_length',
                              'pv_scene_seq_length',
                              'pv_item_seq_length',
                              'longpay_seq_length',
                              'longtermclick_seq_length']
        self.candidate_seq_blocks = ['mainse_seq', 'ad_seq']
        self.seq_blocks = ['opt_seq',
                           'client_seq',
                           'pvexpose_seq',
                           'search_click_seq',
                           'offline_page_seq',
                           'pv_scene_seq',
                           'pv_item_seq',
                           'longpay_seq',
                           'longtermclick_seq']
        self.label_blocks = ["label"]

        self.num_slots = 15

        self.token_layer_units = 160
        self.block_name_to_token_emb_dict = OrderedDict()
        self.block_name_to_fi_token_emb_dict = OrderedDict()

        self.num_heads = 8
        self.shared_dnn_units = [2048, 2048]
        self.num_experts = 8
        self.expert_num_units_list = [1024, 1024]
        self.gate_num_units_list = [512, 128]
        self.dnn_units = [512, 256, 64]
        self.sequence_mask_dict = OrderedDict()

        # Define model variables collection
        self.atten_collections_dnn_hidden_layer = "{}_atten_dnn_hidden_layer".format(self.name)
        self.atten_collections_dnn_hidden_output = "{}_atten_dnn_hidden_output".format(self.name)
        self.atten_collections_uq_atten_weights = "{}_uq_atten_weights".format(self.name)

        self.collections_dnn_hidden_layer = "{}_dnn_hidden_layer".format(self.name)
        self.collections_dnn_hidden_output = "{}_dnn_hidden_output".format(self.name)

    def build_main_part(self):
        self.build_placeholder()
        self.build_model()
        self.setup_cl_global_step()
        self.reg_loss()
        self.loss_op()
        self.update_op()
        self.training_op()
        self.predictions_op()
        self.mark_output()
        self.metrics_op()
        self.summary_op()
        self.trace_sample_op()

    def build_model(self):
        self.embedding_layer()
        self.tokenization_layer()
        self.feature_interaction_layer()
        self.dnn_layer()
        self.logits_layer()


    def embedding_layer(self):
        # ---------------------------------------------------------------------------- #
        #                                Auxiliary Info                                #
        # ---------------------------------------------------------------------------- #
        with tf.variable_scope(name_or_scope='Label_Layer',
                               partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                       self.training_config.embedding_partitino_size),
                               reuse=tf.AUTO_REUSE) as scope:
            self.pv_label = self.features["pv"]
            self.pv_mask = tf.logical_not(tf.equal(self.pv_label, 0.0))
            self.pv_mask = tf.reshape(self.pv_mask, [-1])

            self.pay_label = self.features["pay"]

            self.page_pos = tf.sparse_tensor_to_dense(self.features["page_pos"], default_value="0")
            self.page_pos = tf.string_to_number(self.page_pos, out_type=tf.int32)
            self.page_pos = tf.clip_by_value(self.page_pos, 0, self.num_slots - 1)
            self.page_pos = tf.reshape(self.page_pos, [-1])

            self.page_pos_mask = tf.one_hot(self.page_pos, depth=self.num_slots, dtype=tf.float32)

        # ---------------------------------------------------------------------------- #
        #                              The Embedding Layer                             #
        # ---------------------------------------------------------------------------- #
        with tf.variable_scope(name_or_scope="Embedding_Layer",
                               partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                       self.training_config.embedding_partitino_size),
                               reuse=tf.AUTO_REUSE) as scope:

            # ----------------------------- No-seq Embedding ----------------------------- #
            for block_name in self.column_blocks:
                column_names = self.mc.get_column_names_by_block_name(block_name)
                self.block_name_to_emb_tensor_dict[block_name] = layers.input_from_feature_columns(self.features,
                                                                                                   self.fg.get_no_seq_feat_cols_by_col_names(column_names),
                                                                                                   scope=scope)

                # logging
                file_logger.info("self.column_blocks, block name:{} & column names:{}".format(block_name, column_names))

            # -------------------------- Candidate Seq Embedding ------------------------- #
            for seq_block_name in self.candidate_seq_blocks:
                column_names = self.mc.get_seq_column_names_by_block_name(seq_block_name)
                max_len = self.fg.get_seq_len(seq_block_name)
                seq_features = {column_name : self.features[seq_block_name + "_" + column_name] for column_name in column_names}

                sequence_layer = _input_from_feature_columns(seq_features,
                                                             self.fg.get_seq_feat_cols_by_seq_name(column_names, seq_block_name),
                                                             weight_collections=None,
                                                             trainable=True,
                                                             scope=scope,
                                                             output_rank=3,
                                                             default_name='seq_input_from_feature_columns')
                sequence_stack = tf.reshape(sequence_layer, [-1, max_len, sequence_layer.get_shape().as_list()[-1]])

                seq_real_length = tf.minimum(self.block_name_to_emb_tensor_dict['{}_length'.format(seq_block_name)], max_len)
                sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)

                sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
                sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                     sequence_2d,
                                                     tf.zeros_like(sequence_2d)),
                                            tf.shape(sequence_stack))

                self.block_name_to_emb_tensor_dict[seq_block_name] = sequence_stack
                self.sequence_mask_dict[seq_block_name] = sequence_mask

            # ------------------------------- Seq Embedding ------------------------------ #
            for seq_block_name in self.seq_blocks:
                column_names = self.mc.get_seq_column_names_by_block_name(seq_block_name)
                max_len = self.fg.get_seq_len(seq_block_name)
                seq_features = {column_name : self.features[seq_block_name + "_" + column_name] for column_name in column_names}

                sequence_layer = _input_from_feature_columns(seq_features,
                                                             self.fg.get_seq_feat_cols_by_seq_name(column_names, seq_block_name),
                                                             weight_collections=None,
                                                             trainable=True,
                                                             scope=scope,
                                                             output_rank=3,
                                                             default_name='seq_input_from_feature_columns')
                sequence_stack = tf.reshape(sequence_layer, [-1, max_len, sequence_layer.get_shape().as_list()[-1]])

                mask_key_name_1, mask_key_name_2 = self.get_seq_mask_key_name(seq_block_name)

                mask_key_1_feature, mask_key_1_match_paiio_hash = PradaContext.check_and_get_feature_for_paiio_hash(self.features[seq_block_name + mask_key_name_1])
                mask_key_2_feature, mask_key_2_match_paiio_hash = PradaContext.check_and_get_feature_for_paiio_hash(self.features[seq_block_name + mask_key_name_2])
                if mask_key_1_match_paiio_hash:
                    mask_key_1_default_value = tf.string_to_hash64(tf.constant("0", dtype=tf.string))
                else:
                    mask_key_1_default_value = tf.constant("0", dtype=tf.string)

                if mask_key_2_match_paiio_hash:
                    mask_key_2_default_value = tf.string_to_hash64(tf.constant("0", dtype=tf.string))
                else:
                    mask_key_2_default_value = tf.constant("0", dtype=tf.string)

                mask_key_1_dense_feat = tf.sparse_tensor_to_dense(mask_key_1_feature, default_value=mask_key_1_default_value)
                mask_key_2_dense_feat = tf.sparse_tensor_to_dense(mask_key_2_feature, default_value=mask_key_2_default_value)

                sequence_mask = tf.logical_not(tf.logical_or(tf.equal(mask_key_1_dense_feat, mask_key_1_default_value),
                                                             tf.equal(mask_key_2_dense_feat, mask_key_2_default_value)))
                sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
                sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                     sequence_2d,
                                                     tf.zeros_like(sequence_2d)),
                                            tf.shape(sequence_stack))

                self.block_name_to_emb_tensor_dict[seq_block_name] = sequence_stack
                self.sequence_mask_dict[seq_block_name] = sequence_mask
        # logging
        for block_name in self.block_name_to_emb_tensor_dict:
            file_logger.info("block_name_to_emb_tensor_dict {}: shape {}".format(block_name, self.block_name_to_emb_tensor_dict[block_name].get_shape().as_list()))


    def tokenization_layer(self):
        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="Tokenization_Layer",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size),
                                   reuse=tf.AUTO_REUSE):
                # ------------------------------- No-seq Tokens ------------------------------ #
                for block_name in self.column_blocks:
                    if block_name.endswith("_length") or block_name == 'attention_uq':
                        continue
                    with variable_scope.variable_scope("{}_Token".format(block_name)) as dnn_hidden_layer_scope:
                        self.block_name_to_token_emb_dict[block_name] = layers.fully_connected(self.block_name_to_emb_tensor_dict[block_name],
                                                                                               self.token_layer_units,
                                                                                               BasicOps.get_activation_func_op(self.config.activation_op),
                                                                                               scope=dnn_hidden_layer_scope,
                                                                                               variables_collections=[self.atten_collections_dnn_hidden_layer],
                                                                                               outputs_collections=[self.atten_collections_dnn_hidden_output])
                # --------------------------- Candidate Seq Tokens --------------------------- #
                attention_layer = []
                for atten_block_name in ['rn_attr_columns',
                                         'item_attr_columns',
                                         'item_stat_columns',
                                         'item_up_ch_columns',
                                         'item_up_s_columns',
                                         'item_price_columns']:
                    attention_layer.append(self.block_name_to_emb_tensor_dict[atten_block_name])
                attention_layer = tf.concat(attention_layer, axis=-1)
                attention = tf.expand_dims(attention_layer, 1)
                for seq_block_name in self.candidate_seq_blocks:
                    with tf.variable_scope(name_or_scope="{}_Token".format(seq_block_name),
                                           partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                                   self.training_config.dnn_partition_size),
                                           reuse=tf.AUTO_REUSE):
                        ua_item_vec, uatt_vec = multihead_attention(queries=attention,
                                                                    keys=self.block_name_to_emb_tensor_dict[seq_block_name],
                                                                    query_masks=tf.sequence_mask(tf.ones_like(attention[:, 0, 0],dtype=tf.int32), 1),
                                                                    key_masks=self.sequence_mask_dict[seq_block_name],
                                                                    atten_scope="MHA",
                                                                    atten_num_units=self.token_layer_units * 2,
                                                                    atten_num_output_units=self.token_layer_units,
                                                                    atten_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                                                    atten_num_heads=self.num_heads,
                                                                    atten_mode=self.config.atten_mode,
                                                                    reuse=tf.AUTO_REUSE,
                                                                    variables_collections=[self.atten_collections_dnn_hidden_layer],
                                                                    outputs_collections=[self.atten_collections_dnn_hidden_output],
                                                                    tensor_to_print=self.tensor_to_print)
                        item_vec = feedforward(inputs=ua_item_vec,
                                               ffn_num_hidden_units=self.token_layer_units * 2,
                                               ffn_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                               ffn_scope="FFN",
                                               ffn_use_layer_norm=False,
                                               reuse=tf.AUTO_REUSE,
                                               variables_collections=[self.atten_collections_dnn_hidden_layer],
                                               outputs_collections=[self.atten_collections_dnn_hidden_output])
                        self.block_name_to_token_emb_dict[seq_block_name] = tf.squeeze(item_vec, 1)

                # -------------------------------- Seq Tokens -------------------------------- #
                for seq_block_name in self.seq_blocks:
                    uq_atten_layer = self.block_name_to_emb_tensor_dict['attention_uq']
                    if seq_block_name in ["longpay_seq", "longtermclick_seq"]:
                        uq_atten_layer = tf.concat([uq_atten_layer, self.block_name_to_token_emb_dict['opt_seq']], axis=1)
                    uq_atten = tf.expand_dims(uq_atten_layer, 1)

                    with tf.variable_scope(name_or_scope="{}_Token".format(seq_block_name),
                                           partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                                   self.training_config.dnn_partition_size),
                                           reuse=tf.AUTO_REUSE):
                        ua_item_vec, uatt_vec = multihead_attention(queries=uq_atten,
                                                                    keys=self.block_name_to_emb_tensor_dict[seq_block_name],
                                                                    query_masks=tf.sequence_mask(tf.ones_like(uq_atten[:, 0, 0],dtype=tf.int32), 1),
                                                                    key_masks=self.sequence_mask_dict[seq_block_name],
                                                                    atten_scope="MHA",
                                                                    atten_num_units=self.token_layer_units * 2,
                                                                    atten_num_output_units=self.token_layer_units,
                                                                    atten_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                                                    atten_num_heads=self.num_heads,
                                                                    atten_mode=self.config.atten_mode,
                                                                    reuse=tf.AUTO_REUSE,
                                                                    variables_collections=[self.atten_collections_dnn_hidden_layer],
                                                                    outputs_collections=[self.atten_collections_dnn_hidden_output],
                                                                    tensor_to_print=self.tensor_to_print)
                        item_vec = feedforward(inputs=ua_item_vec,
                                               ffn_num_hidden_units=self.token_layer_units * 2,
                                               ffn_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                               ffn_scope="FFN",
                                               ffn_use_layer_norm=False,
                                               reuse=tf.AUTO_REUSE,
                                               variables_collections=[self.atten_collections_dnn_hidden_layer],
                                               outputs_collections=[self.atten_collections_dnn_hidden_output])
                        self.block_name_to_token_emb_dict[seq_block_name] = tf.squeeze(item_vec, 1)
        # logging
        for block_name in self.block_name_to_token_emb_dict:
            file_logger.info("block_name_to_token_emb_dict {}: shape {}".format(block_name, self.block_name_to_token_emb_dict[block_name].get_shape().as_list()))


    def feature_interaction_layer(self):
        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="FI_Layer",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size),
                                   reuse=tf.AUTO_REUSE):
                self.block_name_to_fi_token_emb_dict = hiformer_gated_MHSA(input_emb_dict=self.block_name_to_token_emb_dict,
                                                                           atten_scope="Hiformer_MHSA",
                                                                           atten_num_units=self.token_layer_units,
                                                                           atten_num_output_units=self.token_layer_units,
                                                                           atten_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                                                           atten_num_heads=self.num_heads,
                                                                           atten_mode=self.config.atten_mode,
                                                                           gate_nu_num_units_list=[],
                                                                           reuse=tf.AUTO_REUSE,
                                                                           variables_collections=[self.atten_collections_dnn_hidden_layer],
                                                                           outputs_collections=[self.atten_collections_dnn_hidden_output],
                                                                           tensor_to_print=self.tensor_to_print)
                for block_name in self.block_name_to_fi_token_emb_dict.keys():
                    with variable_scope.variable_scope("Heter_FFN_{}".format(block_name)) as scope:
                        self.block_name_to_fi_token_emb_dict[block_name] += self.block_name_to_token_emb_dict[block_name]
                        self.block_name_to_fi_token_emb_dict[block_name] = feedforward(inputs=self.block_name_to_fi_token_emb_dict[block_name],
                                                                                       ffn_num_hidden_units=self.token_layer_units * 2,
                                                                                       ffn_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                                                                       ffn_scope=scope,
                                                                                       ffn_use_layer_norm=False,
                                                                                       variables_collections=[self.atten_collections_dnn_hidden_layer],
                                                                                       outputs_collections=[self.atten_collections_dnn_hidden_output])


    def dnn_layer(self):
        self.dnn_net = tf.concat(list(self.block_name_to_fi_token_emb_dict.values()), axis=-1)

        # ---------------------------- Shared DNN Backbone --------------------------- #
        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="Shared_MLP_Net",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)):
                for layer_id, num_hidden_units in enumerate(self.shared_dnn_units):
                    with variable_scope.variable_scope("Hidden_Layer_{}".format(layer_id)) as scope:
                        self.dnn_net = layers.fully_connected(self.dnn_net,
                                                              num_hidden_units,
                                                              BasicOps.get_activation_func_op(self.config.activation_op),
                                                              scope=scope,
                                                              variables_collections=[self.collections_dnn_hidden_layer],
                                                              outputs_collections=[self.collections_dnn_hidden_output])

        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="Shared_MMOE_Net",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)):
                self.mmoe_outputs, self.gate_weights_list = mmoe_mlp(inputs=self.dnn_net,
                                                                     num_tasks=3,
                                                                     num_experts=self.num_experts,
                                                                     expert_num_units_list=self.expert_num_units_list,
                                                                     expert_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                                                     gate_num_units_list=self.gate_num_units_list,
                                                                     gate_activation_fn=BasicOps.get_activation_func_op(self.config.activation_op),
                                                                     variables_collections=[self.collections_dnn_hidden_layer],
                                                                     outputs_collections=[self.collections_dnn_hidden_output],
                                                                     is_training=self.is_training)

        # ------------------------- Specific DNN Output Head ------------------------- #
        self.pv_net = tf.stop_gradient(self.mmoe_outputs[0])
        self.ipv_net = self.mmoe_outputs[1]
        self.pay_net = self.mmoe_outputs[2]

        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="Pv_MLP_Output_Net",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)):
                for layer_id, num_hidden_units in enumerate(self.dnn_units):
                    with variable_scope.variable_scope("Hidden_Layer_{}".format(layer_id)) as scope:
                        self.pv_net = layers.fully_connected(self.pv_net,
                                                             num_hidden_units,
                                                             BasicOps.get_activation_func_op(self.config.activation_op),
                                                             scope=scope,
                                                             variables_collections=[self.collections_dnn_hidden_layer],
                                                             outputs_collections=[self.collections_dnn_hidden_output])

            with tf.variable_scope(name_or_scope="Ipv_MLP_Output_Net",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)):
                for layer_id, num_hidden_units in enumerate(self.dnn_units):
                    with variable_scope.variable_scope("Hidden_Layer_{}".format(layer_id)) as scope:
                        self.ipv_net = layers.fully_connected(self.ipv_net,
                                                              num_hidden_units,
                                                              BasicOps.get_activation_func_op(self.config.activation_op),
                                                              scope=scope,
                                                              variables_collections=[self.collections_dnn_hidden_layer],
                                                              outputs_collections=[self.collections_dnn_hidden_output])

            with tf.variable_scope(name_or_scope="Pay_MLP_Output_Net",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)):
                for layer_id, num_hidden_units in enumerate(self.dnn_units):
                    with variable_scope.variable_scope("Hidden_Layer_{}".format(layer_id)) as scope:
                        self.pay_net = layers.fully_connected(self.pay_net,
                                                              num_hidden_units,
                                                              BasicOps.get_activation_func_op(self.config.activation_op),
                                                              scope=scope,
                                                              variables_collections=[self.collections_dnn_hidden_layer],
                                                              outputs_collections=[self.collections_dnn_hidden_output])

    def logits_layer(self):
        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="Pv_Logits_Layer",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)) as scope:
                self.pv_logits = layers.linear(self.pv_net,
                                               self.num_slots,
                                               scope=scope,
                                               variables_collections=[self.collections_dnn_hidden_layer],
                                               outputs_collections=[self.collections_dnn_hidden_output])

            with tf.variable_scope(name_or_scope="Ipv_Logits_Layer",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)) as scope:
                self.ipv_logits = layers.linear(self.ipv_net,
                                                self.num_slots,
                                                scope=scope,
                                                variables_collections=[self.collections_dnn_hidden_layer],
                                                outputs_collections=[self.collections_dnn_hidden_output])

            with tf.variable_scope(name_or_scope="Pay_Logits_Layer",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)) as scope:
                self.pay_logits = layers.linear(self.pay_net,
                                                1,
                                                scope=scope,
                                                variables_collections=[self.collections_dnn_hidden_layer],
                                                outputs_collections=[self.collections_dnn_hidden_output])

    def setup_cl_global_step(self):
        global_step = tf.Variable(initial_value=self.training_config.gs_init,
                                  name="{}_global_step".format(self.name),
                                  trainable=False,
                                  dtype=tf.int64,
                                  collections=[tf.GraphKeys.GLOBAL_VARIABLES])
        self.global_step = global_step
        tf.summary.scalar('global_step/' + self.global_step.name, self.global_step)

    def loss_op(self):
        with tf.name_scope("{}_Loss_Op".format(self.name)):
            # page_pos mask
            pv_picked_logits = tf.reduce_sum(self.pv_logits * self.page_pos_mask, axis=1, keepdims=True)
            ipv_picked_logits = tf.reduce_sum(self.ipv_logits * self.page_pos_mask, axis=1, keepdims=True)

            # ESMM
            ipv_pred = tf.sigmoid(ipv_picked_logits)
            pay_pred = tf.sigmoid(self.pay_logits)
            pv2pay_pred = ipv_pred * pay_pred

            self.pv_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(logits=pv_picked_logits, labels=self.pv_label))
            self.ipv_loss = tf.nn.sigmoid_cross_entropy_with_logits(logits=ipv_picked_logits, labels=self.label)
            self.pv2pay_loss = OptimOps.ce_loss_with_prob(probs=pv2pay_pred, labels=self.pay_label)

            self.ipv_loss = tf.cond(tf.reduce_any(self.pv_mask),
                                    lambda: tf.reduce_mean(tf.boolean_mask(self.ipv_loss, self.pv_mask)),
                                    lambda: tf.constant(0.0))
            self.pv2pay_loss = tf.cond(tf.reduce_any(self.pv_mask),
                                       lambda: tf.reduce_mean(tf.boolean_mask(self.pv2pay_loss, self.pv_mask)),
                                       lambda: tf.constant(0.0))

            self.loss = self.pv_loss + self.ipv_loss + self.pv2pay_loss + self.regularization_loss

    def predictions_op(self):
        with tf.name_scope("{}_Predictions_Op".format(self.name)):
            self.pv_pred = tf.sigmoid(self.pv_logits)
            self.ipv_pred = tf.sigmoid(self.ipv_logits)
            self.pay_pred = tf.sigmoid(self.pay_logits)

            self.predictions = self.ipv_pred

    def mark_output(self):
        with tf.name_scope("{}_Mark_Output".format(self.name)):
            logistic = tf.identity(self.predictions, name="rank_predict")
            pv_pred = tf.identity(self.pv_pred, name="rank_predict_pv")
            pay_pred = tf.identity(self.pay_pred, name="rank_predict_pay")

    def metrics_op(self):
        num_params = MetricOps.count_trainable_params(ops.get_collection(ops.GraphKeys.TRAINABLE_VARIABLES))
        # logging
        file_logger.info("num_params:{}".format(num_params))

        with tf.name_scope("{}_Metrics".format(self.name)):
            with tf.device(self.worker_device):
                # pv auc
                pv_picked_logits = tf.reduce_sum(self.pv_logits * self.page_pos_mask, axis=1, keepdims=True)
                pv_pred = tf.sigmoid(pv_picked_logits)
                cur_pv_auc, total_pv_auc = MetricOps.auc(labels=self.pv_label,
                                                         predictions=pv_pred,
                                                         num_thresholds=2000)
                # ipv auc
                ipv_picked_logits = tf.reduce_sum(self.ipv_logits * self.page_pos_mask, axis=1, keepdims=True)
                ipv_pred = tf.sigmoid(ipv_picked_logits)
                masked_ipv_pred = tf.cond(tf.reduce_any(self.pv_mask),
                                          lambda: tf.boolean_mask(ipv_pred, self.pv_mask),
                                          lambda: tf.constant(0.0))
                masked_ipv_label = tf.cond(tf.reduce_any(self.pv_mask),
                                           lambda: tf.boolean_mask(self.label, self.pv_mask),
                                           lambda: tf.constant(0.0))
                cur_ipv_auc, total_ipv_auc = MetricOps.auc(labels=masked_ipv_label,
                                                           predictions=masked_ipv_pred,
                                                           num_thresholds=2000)
                # pay auc
                pay_pred = tf.sigmoid(self.pay_logits)
                pay_mask = tf.logical_not(tf.equal(self.label, 0.0))
                pay_mask = tf.reshape(pay_mask, [-1])
                masked_pay_pred = tf.cond(tf.reduce_any(pay_mask),
                                          lambda: tf.boolean_mask(pay_pred, pay_mask),
                                          lambda: tf.constant(0.0))
                masked_pay_label = tf.cond(tf.reduce_any(pay_mask),
                                           lambda: tf.boolean_mask(self.pay_label, pay_mask),
                                           lambda: tf.constant(0.0))
                cur_pay_auc, total_pay_auc = MetricOps.auc(labels=masked_pay_label,
                                                           predictions=masked_pay_pred,
                                                           num_thresholds=2000)

            self.current_auc, self.total_auc = cur_ipv_auc, total_ipv_auc
            self.metrics['scalar/loss'] = self.loss
            self.metrics['scalar/reg_loss'] = self.regularization_loss
            self.metrics['scalar/auc'] = self.current_auc
            self.metrics['scalar/total_auc'] = self.total_auc
            self.metrics['scalar/pv_auc'] = cur_pv_auc
            self.metrics['scalar/total_pv_auc'] = total_pv_auc
            self.metrics['scalar/ipv_auc'] = cur_ipv_auc
            self.metrics['scalar/total_ipv_auc'] = total_ipv_auc
            self.metrics['scalar/pay_auc'] = cur_pay_auc
            self.metrics['scalar/total_pay_auc'] = total_pay_auc

            self.metrics['scalar/pv_pred_mean'] = tf.reduce_mean(pv_pred)
            self.metrics['scalar/pv_label_mean'] = tf.reduce_mean(self.pv_label)
            self.metrics['scalar/ipv_pred_mean'] = tf.reduce_mean(masked_ipv_pred)
            self.metrics['scalar/ipv_label_mean'] = tf.reduce_mean(masked_ipv_label)
            self.metrics['scalar/pay_pred_mean'] = tf.reduce_mean(masked_pay_pred)
            self.metrics['scalar/pay_label_mean'] = tf.reduce_mean(masked_pay_label)

    def trace_sample_op(self):
        self.sample_trace_dict["id"] = self.id
        self.sample_trace_dict["predictions"] = tf.reduce_sum(self.predictions * self.page_pos_mask, axis=1, keepdims=True)
        self.sample_trace_dict["label"] = self.features["label"]
        self.sample_trace_dict["is_p4p"] = tf.sparse_tensor_to_dense(self.features["is_p4p"], default_value="false")
        self.sample_trace_dict["page_pos"] = tf.expand_dims(self.page_pos, axis=1)
        self.sample_trace_dict["pv"] = self.features["pv"]
        self.sample_trace_dict["pv_pred"] = tf.reduce_sum(self.pv_pred * self.page_pos_mask, axis=1, keepdims=True)
        self.sample_trace_dict["ipv_pred"] = tf.reduce_sum(self.ipv_pred * self.page_pos_mask, axis=1, keepdims=True)
        self.sample_trace_dict["pay_pred"] = self.pay_pred

    def get_seq_mask_key_name(self, block_name):
        if block_name in ('opt_seq', 'client_seq', 'pvexpose_seq', 'longtermclick_seq', 'longpay_seq'):
            item_feat_name = '_item_id_d'
            seller_feat_name = '_item_seller_id_d'
        elif block_name == 'pv_item_seq':
            item_feat_name = '_expose_item'
            seller_feat_name = '_expose_item'
        elif block_name == 'pv_scene_seq':
            item_feat_name = '_scene'
            seller_feat_name = '_scene'
        elif block_name in ('mainse_seq', 'ad_seq'):
            item_feat_name = '_cate_id'
            seller_feat_name = '_seller_id'
        elif block_name in ('offline_page_seq', 'search_click_seq'):
            item_feat_name = '_item_id'
            seller_feat_name = '_seller_id'
        else:
            raise ValueError("seq_name {} not support".format(block_name))
        return item_feat_name, seller_feat_name