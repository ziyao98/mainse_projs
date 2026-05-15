#-*- coding: utf-8 -*-

import os
import random
from collections import OrderedDict

import tensorflow as tf
from tensorflow.python.framework import ops
from tensorflow.contrib import layers
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
from tensorflow.python.ops import variable_scope as vs
from abc import ABCMeta, abstractmethod

from Utils.BasicUtils import strip_dict_key_prefix
from Ops import OptimOps, SummaryOps, BasicOps
random.seed(42)

class AbstractBaseModel(object):
    __metaclass__ = ABCMeta

    @abstractmethod
    def __init__(self, model_config, training_config, fg, mc, name='CTR'):
        self.name = name
        self.config = model_config
        self.training_config = training_config
        self.fg = fg
        self.mc = mc
        self.worker_device = "/job:{}/task:{}".format(os.environ['role_name'], self.training_config.task_id)

        self.block_name_to_emb_tensor_dict = OrderedDict()

        # Regularization loss
        self.reg_loss_list = []
        self.reg_loss_name_list = []
        self.regularization_loss = tf.constant(0.0, dtype=tf.float32)

        # update operations
        self.update_ops = []

        # Metrics & Summary
        self.metrics = OrderedDict()

        # logging
        self.tensor_to_print = OrderedDict()

    @abstractmethod
    def build_main_part(self):
        """
        Build the execution graph of the DNN model.
        """
        pass

    @abstractmethod
    def loss_op(self):
        """
        Calculate the loss.
        """
        pass

    @abstractmethod
    def mark_output(self):
        """
        Mark the output tensor, for the purpose of online serving.
        The string "rank_predict" must be included in the output tensor name.
        """
        pass

    @abstractmethod
    def predictions_op(self):
        """
        Calculate the predictions.
        """
        pass

    @abstractmethod
    def trace_sample_op(self):
        """
        Trace the samples for offline evaluation.
        """
        pass

    def build_placeholder(self):
        self.is_training = self.config.is_training

    def gen_features(self, batch_data_list):
        # If a block name in conf_mc.json ends with "_seq", it is treated as a sequence block,
        # In batch_data_list, the block name is prepended to the column names within seq blocks.
        # E.g., batch_data_list.keys() = [feature_prov_name,
        #                                 feature_pay_leafcat_cnt, ...,
        #                                 feature_opt_seq_title,
        #                                 feature_opt_seq_itemtag,
        #                                 feature_opt_seq_pricerank, ...]
        features = strip_dict_key_prefix(batch_data_list, prefix='feature_')
        features['label'] = tf.reshape(tf.cast(features["label"], tf.float32), [-1, 1])
        features['id'] = tf.reshape(features['id'], [-1, 1])

        self.features = features
        self.label = features['label']
        self.id = features['id']

        return None, None, None

    def training_op(self):
        if self.training_config.predict:
            self.train_op = None
            return

        with tf.variable_scope(name_or_scope="Optimize_Layer", reuse=tf.AUTO_REUSE):
            lr = tf.constant(self.training_config.initial_learning_rate,
                             dtype=tf.float32,
                             name="learning_rate")
            tf.add_to_collection("LEARNING_RATE", lr)
            self.train_op, _, _ = OptimOps.optimize_loss(loss=self.loss,
                                                         global_step=self.global_step,
                                                         optimizer=OptimOps.get_optimizer(self.training_config,
                                                                                          global_step=tf.train.get_or_create_global_step(),
                                                                                          lr=lr),
                                                         clip_gradients=self.training_config.clip_gradients,
                                                         update_ops=self.update_ops,
                                                         variables=ops.get_collection(ops.GraphKeys.TRAINABLE_VARIABLES),
                                                         tensor_to_print=self.tensor_to_print)

    def reg_loss(self):
        reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
        for loss in reg_losses:
            self.reg_loss_list.append(loss)
            self.reg_loss_name_list.append(loss.name)
        self.regularization_loss = tf.reduce_sum(self.reg_loss_list)

    def update_op(self):
        update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
        for op in update_ops:
            self.update_ops.append(op)

    def summary_op(self):
        with tf.name_scope("Metrics_Scalar"):
            for key, metric in self.metrics.items():
                tf.summary.scalar(name=key, tensor=metric)

        with tf.name_scope("Embedding_Layer_Summary"):
            for block_name in self.block_name_to_emb_tensor_dict.keys():
                tf.summary.scalar(name=block_name + "_mean", tensor=tf.sqrt(tf.reduce_mean(tf.square(self.block_name_to_emb_tensor_dict[block_name]))))

    @property
    def model_name(self):
        return self.name

    @property
    def reg_loss_names(self):
        return '\n' + ',\n'.join(self.reg_loss_name_list)