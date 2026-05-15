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
from Ops import BasicOps, ParallelOps, OptimOps, SummaryOps, MetricOps

random.seed(42)

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("MixrankCtrUvmUpgradeDebug", "./MixrankCtrUvmUpgradeDebug.log")

class MixrankCtrUvmUpgradeDebug(AbstractBaseModel):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(MixrankCtrUvmUpgradeDebug, self).__init__(model_config, training_config, fg, mc, name)

        self.block_name_to_emb_tensor_dict = OrderedDict()
        self.sample_trace_dict = OrderedDict()

        self.column_blocks = ['usersex_d', 'userpower_d', 'userage_d', 'usertag', 'is_first_page', 'page_all_clicks',
                              'page_all_pays', 'hour_all_clicks', 'hour_all_pays', 'hs_inshop', 'model_type',
                              'pay_ord_cnt_3m_013', 'pay_ord_amt_3m_019', 'pay_ord_cnt_6m_012', 'pay_ord_amt_6m_017',
                              'pay_ord_cnt_1y_010', 'pay_ord_amt_1y_009', 'pay_amt_ind_pm_1y', 'scene_active_days',
                              'pay_ord_amt_1m_107', 'content_consume_prefer', 'content_level1_prefer',
                              'content_level2_prefer', 'st_visit_motivation', 'decline_pred',
                              'key_interest_of_consumers', 'passive_visit', 'decisive_factor_achievement_pred',
                              'decisive_factor_coupon_pred', 'decisive_factor_item_pred',
                              'decisive_factor_virtual_pred', 'top_sensitivity', 'price_sensitivity', 'xf', 'xg', 'uw',
                              'uc', 'ctr', 'cvr', 'bid', 'qzt_ecpm', 'qzt_bid_price', 'vp', 'up_price',
                              'selected_sku_est_price', 'price_all_clicks', 'price_all_pays',
                              'context_match_cate_id_pv', 'context_match_brand_id_pv', 'context_match_seller_id_pv',
                              'context_rank_price', 'context_rank_s_pv', 'context_rank_s_ipv', 'context_rank_all_ipv',
                              'context_compare_avg_price', 'context_compare_avg_s_pv', 'context_compare_avg_s_ipv',
                              'context_compare_avg_all_ipv', 'context_diff_avg_price', 'context_diff_avg_s_pv',
                              'context_diff_avg_s_ipv', 'context_diff_avg_all_ipv', 'click_context_match_cate_id_pv',
                              'click_context_match_brand_id_pv', 'click_context_match_seller_id_pv',
                              'click_context_rank_price', 'click_context_rank_s_pv', 'click_context_rank_s_ipv',
                              'click_context_compare_avg_price', 'click_context_compare_avg_s_pv',
                              'click_context_compare_avg_s_ipv', 'click_context_compare_avg_all_ipv',
                              'click_context_rank_all_ipv', 'click_context_diff_avg_price',
                              'click_context_diff_avg_s_pv', 'click_context_diff_avg_s_ipv',
                              'last_click_context_match_cate_id', 'last_click_context_match_brand_id',
                              'last_click_context_match_seller_id', 'last_click_context_compare_price',
                              'last_click_context_compare_pv', 'last_click_context_compare_s_ipv',
                              'click_context_diff_avg_all_ipv', 'last_click_context_compare_all_ipv',
                              'last_click_context_diff_price', 'last_click_context_diff_s_pv',
                              'last_click_context_diff_s_ipv', 'last_click_context_diff_all_ipv', 'context_ipv',
                              'context_pv', 'context_ctr', 'context_stay_time', 'context_skip_items',
                              'context_rank_s_pay', 'context_rank_all_pay', 'context_compare_avg_s_pay',
                              'context_compare_avg_all_pay', 'context_diff_avg_s_pay', 'context_diff_avg_all_pay',
                              'click_context_rank_s_pay', 'click_context_rank_all_pay',
                              'click_context_compare_avg_s_pay', 'click_context_compare_avg_all_pay',
                              'click_context_diff_avg_s_pay', 'click_context_diff_avg_all_pay',
                              'last_click_context_compare_s_pay', 'last_click_context_compare_all_pay',
                              'last_click_context_diff_s_pay', 'last_click_context_diff_all_pay', 'query_item_pv_90',
                              'query_item_pv_180', 'query_item_ipv_90', 'query_item_ipv_180', 'query_item_pay_90',
                              'query_item_pay_180', 'query_item_cart_180', 'query_item_pv_30', 'query_item_ipv_30',
                              'query_item_pay_30', 'query_item_cart_30', 'query_item_pdb_btn_cnt_30',
                              'query_item_ui_pos_avg_30', 'query_item_pre_ctr_30', 'query_item_pre_cvr_30',
                              'query_seller_pv_30', 'query_seller_ipv_30', 'query_seller_pay_30',
                              'query_seller_cart_30', 'query_seller_pre_cvr_30', 'u2i_long_pv_num', 'u2i_long_pv_time',
                              'u2i_real_pv_num', 'u2i_real_pv_time', 'u2i_real_pv_seller_cnt_new',
                              'u2i_real_pv_seller_delta_time_new', 'u2i_pv_seller_cnt_new',
                              'u2i_pv_seller_delta_time_new', 'u2i_real_pv_brand_cnt_new',
                              'u2i_real_pv_brand_delta_time_new', 'u2i_pv_brand_cnt_new', 'u2i_pv_brand_delta_time_new',
                              'u2i_real_pv_cate_cnt_new', 'u2i_real_pv_cate_delta_time_new', 'u2i_pv_cate_cnt_new',
                              'u2i_pv_cate_delta_time_new', 'u2i_real_pv_newpid_cnt_new',
                              'u2i_real_pv_newpid_delta_time_new', 'u2i_pv_newpid_cnt_new',
                              'u2i_pv_newpid_delta_time_new', 'pv_u2i_delta_time_new', 'pv_is_u2i', 'qit_diversity',
                              'ipv_cate1_2w', 'ipv_cate_1m', 'cart_cnt_cate_1m', 'stay_time_len_cate_1m',
                              'stay_time_len_cate1_2w', 'stay_time_len_cate2_2w', 'ipv_cate2_2w', 'ipv_cate_2w',
                              'stay_time_len_cate_2w', 'cate_level1_purchase_power_level',
                              'cate_level2_purchase_power_level', 'cate1_preference_of_users',
                              'cate2_preference_of_users', 'uid', 'gd_industry', 'lst_vist_ip_province',
                              'lst_vist_ip_city', 'is_not_main_account', 'is_risk_device', 'is_has_pet_pred',
                              'pp_level', 'id_gender', 'is_foreign', 'pred_has_house', 'pred_baby_age',
                              'pred_life_stage_hasbaby', 'county_name', 'city_level', 'city_name', 'phone_brand',
                              'id_birthyear', 'prov_name', 'pred_is_undergraduate', 'pred_gender', 'car_series',
                              'id_age', 'tm_level', 'phone_model', 'buyer_star_name', 'is_seller', 'country_code',
                              'client_type', 'search_from', 'tjb_lifecycle', 'taofriends_num', 'share_freq',
                              'predict_income', 'house_price', 'neibor_predict_income', 'house_price_country_iv',
                              'phone_use_month', 'tq_score', 'tq_level', 'user_regdate', 'click_item_price',
                              'click_rank_score', 'final_rank_score', 'vst_cate_lvl1_cnt_1m', 'vst_days_1m',
                              'luxury_visit_cnt_1y', 'luxury_deal_amt_1y', 'ipv_1m', 'pv_1m', 'stay_time_len_1m',
                              'click_leafcat_cnt', 'click_cnt', 's_day30_pv', 's_day30_ipv', 's_day30_cart_cnt',
                              'all_day30_ipv', 'all_day30_collect_cnt', 'all_day30_cart_cnt', 'user_seller_ipv_90',
                              'user_seller_ipv_180', 'user_seller_st_90', 'user_seller_st_180', 'user_seller_cart_180',
                              's_day30_pay_fee', 's_day30_pay_cnt', 'all_day30_pay_fee', 'all_day30_pay_cnt',
                              'pay_leafcat_cnt', 'pay_cnt', 'pay_vip_type', 'pay_fee_rank_score', 'pay_rank_score',
                              'pay_quantity', 'pay_fee', 'pay_hdj', 'per_ord_amt_1y', 'pay_ord_days_1y',
                              'pay_ord_days_1m', 'pay_ord_days_3m', 'pay_ord_itm_cnt_6m', 'pay_ord_amt_1y',
                              'pay_ord_itm_qty_1y', 'pay_ord_itm_qty_1m', 'pay_ord_amt_1m', 'pay_ord_itm_qty_3m',
                              'pay_ord_amt_3m', 'pay_ord_cnt_1y', 'pay_ord_itm_cnt_1m', 'pay_ord_itm_cnt_3m',
                              'pay_ord_cnt_3m', 'pay_ord_cnt_1m', 'pay_ord_itm_cnt_1y', 'pay_ord_cnt_6m',
                              'pay_ord_amt_6m', 'pay_ord_days_6m', 'user_seller_pay_90', 'user_seller_pay_180',
                              'user_seller_gmv_90', 'user_seller_gmv_180', 'queryseg_norm_d', 'queryseg_norm',
                              'query_norm', 'rel_cate', 'rel_leaf_cate', 'rel_top1_cate', 'query_brand',
                              'rel_top1_leaf_cate', 'is_contains_zh', 'query_has_brand', 'mlrscore', 'qsn_pv7',
                              'qsn_ipv7', 'qsn_uitem14', 'qsn_pv14', 'qsn_ipv14', 'qsn_pay14', 'qsn_pay_amt14',
                              'qn_trans_num_avg_30d', 'qn_pv_avg_30d', 'qn_pv_first_avg_30d', 'qn_payuv_avg_30d',
                              'qn_trans_amt_avg_30d', 'qn_ipv_avg_30d', 'qn_ipvuv_avg_30d', 'qn_uv_avg_30d', 'ui_page',
                              'ui_pos', 'style', 'item_id_d', 'item_cate_id_d', 'item_brand_id_d', 'item_seller_id_d',
                              'title', 'item_sex_d', 'item_price_d', 'item_age_d', 'itemtag', 'seller_level',
                              'bc_type_c2c', 'userSeedInfoNew', 'launch_time_c2c', 'comment_count', 'pricerank',
                              'qt_score', 'uvsum', 'uvsum_suc', 's_nid_pv30_c2c', 's_nid_ipv30_c2c',
                              's_nid_payuv30_c2c', 's_nid_gmv30_c2c', 'all_nid_ipv30_c2c', 'all_nid_payuv30_c2c',
                              's_seller_pv30_c2c', 's_seller_ipv30_c2c', 's_seller_payuv30_c2c', 'all_seller_ipv30_c2c',
                              'all_seller_payuv30_c2c', 'all_seller_payuv7_c2c', 's_seller_payuv7_c2c',
                              's_seller_ipv7_c2c', 's_seller_pv7_c2c', 'all_nid_payuv14_c2c', 'all_nid_payuv7_c2c',
                              'all_nid_ipv7_c2c', 's_nid_ipv14_c2c', 's_nid_payuv14_c2c', 's_nid_gmv7_c2c',
                              's_nid_payuv7_c2c', 's_nid_ipv7_c2c', 's_nid_pv7_c2c', 'is_supply', 'is_o2o', 'is_qzt',
                              'is_dynamic_ad', 'is_p4p', 'card_type', 'ch_type',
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

        self.num_heads = 8
        self.atten_units = 128
        self.dnn_units = [128]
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

            self.allnet_click_label = self.features["allnet_click"]
            self.allnet_pay_label = self.features["allnet_pay"]
            self.cart_label = self.features["cart"]
            self.stay_time_label = self.features["stay_time"]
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


    def dnn_layer(self):
        self.dnn_net = []
        for block_name in self.block_name_to_emb_tensor_dict:
            if "seq" in block_name:
                continue
            self.dnn_net.append(self.block_name_to_emb_tensor_dict[block_name])
        self.dnn_net = tf.stop_gradient(tf.concat(self.dnn_net, axis=-1))

        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="MLP_Output_Net",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)):
                for layer_id, num_hidden_units in enumerate(self.dnn_units):
                    with variable_scope.variable_scope("Hidden_Layer_{}".format(layer_id)) as dnn_hidden_layer_scope:
                        self.dnn_net = layers.fully_connected(self.dnn_net,
                                                              num_hidden_units,
                                                              BasicOps.get_activation_func_op(self.config.activation_op),
                                                              scope=dnn_hidden_layer_scope,
                                                              variables_collections=[self.collections_dnn_hidden_layer],
                                                              outputs_collections=[self.collections_dnn_hidden_output])

    def logits_layer(self):
        with arg_scope(BasicOps.get_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
            with tf.variable_scope(name_or_scope="Logits_Layer",
                                   partitioner=ParallelOps.get_partitioner(self.config.ps_num,
                                                                           self.training_config.dnn_partition_size)) as dnn_logits_scope:
                self.logits = layers.linear(self.dnn_net,
                                            self.num_slots,
                                            scope=dnn_logits_scope,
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
            picked_logits = tf.reduce_sum(self.logits * self.page_pos_mask, axis=1, keepdims=True)
            self.loss = tf.nn.sigmoid_cross_entropy_with_logits(logits=picked_logits, labels=self.label)

            # pv mask
            self.loss = tf.cond(tf.reduce_any(self.pv_mask),
                                lambda: tf.reduce_mean(tf.boolean_mask(self.loss, self.pv_mask)),
                                lambda: tf.constant(0.0))

            self.loss = self.loss + self.regularization_loss

    def predictions_op(self):
        with tf.name_scope("{}_Predictions_Op".format(self.name)):
            self.predictions = tf.sigmoid(self.logits)

    def mark_output(self):
        with tf.name_scope("{}_Mark_Output".format(self.name)):
            logistic = tf.identity(self.predictions, name="rank_predict")

            # Output the norm of each block embedding for debug
            output_norm = []
            output_name = []
            for block_name in sorted(self.block_name_to_emb_tensor_dict.keys()):
                if "seq_length" in block_name: # Skip the seq features
                    continue
                elif 'seq' in block_name:
                    output_name.append(block_name)
                    output_norm.append(tf.expand_dims(tf.reduce_mean(self.block_name_to_emb_tensor_dict[block_name], axis=[-2, -1]), axis=1) * 1000)
                else:
                    output_name.append(block_name)
                    output_norm.append(tf.expand_dims(tf.reduce_mean(self.block_name_to_emb_tensor_dict[block_name], axis=-1), axis=1) * 1000)
            self.output_norm = tf.concat(output_norm, axis=1)
            output_norm_online = tf.identity(self.output_norm, name="rank_predict_norm")

            # logging
            file_logger.info("output_name:{}".format(output_name))


    def metrics_op(self):
        num_params = MetricOps.count_trainable_params(ops.get_collection(ops.GraphKeys.TRAINABLE_VARIABLES))
        # logging
        file_logger.info("num_params:{}".format(num_params))

        with tf.name_scope("{}_Metrics".format(self.name)):
            with tf.device(self.worker_device):
                picked_logits = tf.reduce_sum(self.logits * self.page_pos_mask, axis=1, keepdims=True)
                picked_pred = tf.sigmoid(picked_logits)
                pv_masked_pred = tf.cond(tf.reduce_any(self.pv_mask),
                                         lambda: tf.boolean_mask(picked_pred, self.pv_mask),
                                         lambda: tf.constant(0.0))
                pv_masked_label = tf.cond(tf.reduce_any(self.pv_mask),
                                          lambda: tf.boolean_mask(self.label, self.pv_mask),
                                          lambda: tf.constant(0.0))
                cur_auc, total_auc = MetricOps.auc(labels=pv_masked_label,
                                                   predictions=pv_masked_pred,
                                                   num_thresholds=2000)
            self.current_auc = cur_auc
            self.total_auc = total_auc
            self.metrics['scalar/loss'] = self.loss
            self.metrics['scalar/reg_loss'] = self.regularization_loss
            self.metrics['scalar/auc'] = self.current_auc
            self.metrics['scalar/total_auc'] = self.total_auc
            self.metrics['scalar/logits_mean'] = tf.cond(tf.reduce_any(self.pv_mask),
                                                        lambda: tf.reduce_mean(picked_logits),
                                                        lambda: tf.constant(0.0))
            self.metrics['scalar/pred_mean'] = tf.reduce_mean(pv_masked_pred)
            self.metrics['scalar/label_mean'] = tf.reduce_mean(pv_masked_label)

    def trace_sample_op(self):
        self.sample_trace_dict["id"] = self.id
        self.sample_trace_dict["predictions"] = tf.reduce_sum(self.predictions * self.page_pos_mask, axis=1, keepdims=True)
        self.sample_trace_dict["label"] = self.features["label"]
        self.sample_trace_dict["is_p4p"] = tf.sparse_tensor_to_dense(self.features["is_p4p"], default_value="false")
        self.sample_trace_dict["page_pos"] = tf.expand_dims(self.page_pos, axis=1)
        self.sample_trace_dict["pv"] = self.features["pv"]
        self.sample_trace_dict["norm"] = self.output_norm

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