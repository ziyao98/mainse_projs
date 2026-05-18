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


class MixrankScoreLtrTest3(BaseModel):
    def __init__(self, model_config, training_config, fg, mc, name="CTR"):
        super(MixrankScoreLtrTest3, self).__init__(
            model_config, training_config, fg, mc, name
        )

        self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','rel_columns']
        self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns','ranking_score_columns','rel_columns']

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
            if reg_loss.name.startswith(self.name) or reg_loss.name.startswith("Share"):
                self.reg_losses.append(reg_loss)

        self.reg_loss = tf.reduce_sum(self.reg_losses)

    def loss_op(self):
        with tf.name_scope("{}_Loss_Op".format(self.name)):

            first_rn = tf.sparse_tensor_to_dense(
                self.features["rn_array"], default_value="0"
            )
            self.same_rn_mask = tf.equal(first_rn, tf.transpose(first_rn))

            # rank_loss_pay = self.rank_loss_pay(self.same_rn_mask)
            rank_loss_pgmv = self.rank_loss_pgmv(self.same_rn_mask)
            # rank_loss_rel = self.rank_loss_rel(self.same_rn_mask)
            rank_loss_qzt_cost = self.rank_loss_qzt_cost(self.same_rn_mask)

            rank_loss_qzt_bid = self.rank_loss_qzt_bid(self.same_rn_mask)

            # self.metrics["scalar/rank_loss_pay"] = rank_loss_pay
            self.metrics["scalar/rank_loss_pgmv"] = rank_loss_pgmv
            self.metrics["scalar/rank_loss_qzt"] = rank_loss_qzt_cost
            self.metrics["scalar/rank_loss_qzt_bid"] = rank_loss_qzt_bid

            self.loss = (
                rank_loss_pgmv
                # + rank_loss_pay
                + 0.015 * rank_loss_qzt_cost  # 1 的话qzt能+30%，0.01的话 -4%，考虑0.05
                + 0.01 * rank_loss_qzt_bid
                + self.reg_loss
            )

    def rank_loss_pay(self, mask):
        with tf.name_scope("rank_loss_pay"):
            pairwise_score = self.logits - tf.transpose(self.logits)

            pay_label = self.features["pay"]
            click_label = self.features["ipv"]
            final_label = 1000 * pay_label + click_label

            pairwise_mask = tf.greater(final_label - tf.transpose(final_label), 0.0)
            pairwise_mask = tf.logical_and(mask, pairwise_mask)
            self.metrics["scalar/rank_loss_pay_mask"] = tf.reduce_sum(
                tf.cast(pairwise_mask, tf.int32)
            )

            # 取出最终logits，并记录metrics
            pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
            self.metrics["scalar/rank_loss_pay_pairwise_score"] = tf.reduce_mean(
                pairwise_score
            )

            pairwise_psudo_label = tf.ones_like(pairwise_score)
            rank_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    logits=pairwise_score, labels=pairwise_psudo_label
                )
            )
            rank_loss = tf.where(
                tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
            )
        return rank_loss

    def rank_loss_pgmv(self, mask):
        with tf.name_scope("rank_loss_pgmv"):
            pairwise_score = self.logits - tf.transpose(self.logits)

            pay_label = self.features["pay"]
            click_label = self.features["ipv"]
            pgmv_label = (
                self.features["xf"]
                * self.features["xg"]
                * tf.pow(self.features["vp"], 1.1)  # 提升笔数的比重
            )
            pgmv_label = 10000 * pay_label + 100 * click_label + pgmv_label
            pairwise_mask = tf.greater(pgmv_label - tf.transpose(pgmv_label), 0.0)
            pairwise_mask = tf.logical_and(mask, pairwise_mask)
            self.metrics["scalar/rank_loss_pgmv_mask"] = tf.reduce_sum(
                tf.cast(pairwise_mask, tf.int32)
            )

            # 取出最终logits，并记录metrics
            pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
            self.metrics["scalar/rank_loss_pgmv_pairwise_score"] = tf.reduce_mean(
                pairwise_score
            )

            pairwise_psudo_label = tf.ones_like(pairwise_score)
            rank_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    logits=pairwise_score, labels=pairwise_psudo_label
                )
            )
            rank_loss = tf.where(
                tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
            )
        return rank_loss

    def rank_loss_qzt_cost(self, mask):
        with tf.name_scope("rank_loss_qzt_cost"):
            pairwise_score = self.logits - tf.transpose(self.logits)
            cost_label = (
                self.features["ipv"] * self.features["qzt_bid_price"]
            )  # 广告商品和普通自然的qzt_bid_price为0
            pairwise_mask = tf.greater(cost_label - tf.transpose(cost_label), 0)
            # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
            pairwise_mask = tf.logical_and(mask, pairwise_mask)
            self.metrics["scalar/rank_loss_qzt_cost_mask"] = tf.reduce_sum(
                tf.cast(pairwise_mask, tf.int32)
            )

            # 取出最终logits，并记录metrics
            pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
            self.metrics["scalar/rank_loss_qzt_cost_pairwise_score"] = tf.reduce_sum(
                pairwise_score
            )

            pairwise_psudo_label = tf.ones_like(pairwise_score)
            rank_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    logits=pairwise_score, labels=pairwise_psudo_label
                )
            )
            rank_loss = tf.where(
                tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
            )
        return rank_loss

    def rank_loss_qzt_bid(self, mask):
        with tf.name_scope("rank_loss_qzt_bid"):
            pairwise_score = self.logits - tf.transpose(self.logits)
            bid_label = self.features[
                "qzt_bid_price"
            ]  # 广告商品和普通自然的qzt_bid_price为0
            pairwise_mask = tf.greater(bid_label - tf.transpose(bid_label), 0)
            # pairwise_mask = tf.where(mask, pairwise_mask, False) #calculate within rn
            pairwise_mask = tf.logical_and(mask, pairwise_mask)
            self.metrics["scalar/rank_loss_qzt_cost_mask"] = tf.reduce_sum(
                tf.cast(pairwise_mask, tf.int32)
            )

            # 取出最终logits，并记录metrics
            pairwise_score = tf.boolean_mask(pairwise_score, pairwise_mask)
            self.metrics["scalar/rank_loss_qzt_cost_pairwise_score"] = tf.reduce_sum(
                pairwise_score
            )

            pairwise_psudo_label = tf.ones_like(pairwise_score)
            rank_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    logits=pairwise_score, labels=pairwise_psudo_label
                )
            )
            rank_loss = tf.where(
                tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss
            )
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
                self.current_auc, self.total_auc = metrics.auc(
                    labels=self.features["pay"],
                    predictions=self.predictions,
                    num_thresholds=2000,
                )
                self.current_click_auc, self.total_click_auc = metrics.auc(
                    labels=self.features["ipv"],
                    predictions=self.predictions,
                    num_thresholds=2000,
                )
                self.current_qzt_auc, self.total_qzt_auc = metrics.auc(
                    labels=self.features["ipv"] * self.features["qzt_bid_price"],
                    predictions=self.predictions,
                    num_thresholds=2000,
                )

            # scalar
            self.metrics["scalar/loss"] = self.loss
            self.metrics["scalar/reg_loss"] = self.reg_loss
            self.metrics["scalar/auc"] = self.current_auc
            self.metrics["scalar/total_auc"] = self.total_auc
            self.metrics["scalar/click_auc"] = self.current_click_auc
            self.metrics["scalar/total_click_auc"] = self.total_click_auc
            self.metrics["scalar/qzt_auc"] = self.current_qzt_auc
            self.metrics["scalar/total_qzt_auc"] = self.total_qzt_auc
            self.metrics["scalar/label_mean"] = tf.reduce_mean(self.features["pay"])
            self.metrics["scalar/logits_mean"] = tf.reduce_mean(self.logits)
            # self.metrics['scalar/raw_predictions_mean'] = tf.reduce_mean(self.raw_predictions)
            self.metrics["scalar/predictions_mean"] = tf.reduce_mean(self.predictions)

            self.feature_mean()

    def trace_sample_op(self):
        super(MixrankScoreLtrTest3, self).trace_sample_op()
        self.sample_trace_dict['pay_label'] = self.features['pay']
        self.sample_trace_dict['rn_array'] = tf.sparse_tensor_to_dense(self.features['rn_array'], default_value='0')
        self.sample_trace_dict["logits"] = self.logits

    # 用来打印各个变量tensor的值
    def feature_mean(self):
        with tf.name_scope("feature_mean"):
            # dense tensor
            for feature_name, feature_value in self.features.items():
                if (
                    isinstance(feature_value, tf.Tensor)
                    and feature_value.dtype == tf.float32
                ):
                    self.metrics["raw_feature_mean/{}".format(feature_name)] = (
                        tf.reduce_mean(feature_value, name=feature_name)
                    )

    def mark_output(self):
        with tf.name_scope("{}_Mark_Output".format(self.name)):
            logistic = tf.identity(self.logits, name="rank_predict")
