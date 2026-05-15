#-*- coding: utf-8 -*-

import re
import traceback
import tensorflow as tf
from tensorflow.python.ops import math_ops

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("SummaryOps", "./SummaryOps.log")

def combine_parted_variables(vs, combine_postfix='/combine'):
    res_map = {}
    for v in vs:
        var_key = re.sub('/part_[0-9]*:', '/', v.name)
        if var_key in res_map:
            res_map[var_key].append(v)
        else:
            res_map[var_key] = [v]
    return [tf.concat(v, axis=0, name=k.replace(':', '_') + combine_postfix) for k, v in res_map.items()]


def add_embed_layer_norm(layer_tensor, columns):
    if layer_tensor is None:
        return
    i = 0
    for column in sorted(set(columns), key=lambda x: x.key):
        try:
            dim = column.dimension
        except:
            dim = column.embedding_dimension
        tf.summary.scalar(name=column.name, tensor=tf.reduce_mean(tf.norm(layer_tensor[:, i:i + dim], axis=-1)))
        i += dim


def add_seq_embed_layer_norm(layer_tensor, columns, seq_length):
    if layer_tensor is None:
        return
    i = 0
    for column in sorted(set(columns), key=lambda x: x.key):
        try:
            dim = column.dimension
        except:
            dim = column.embedding_dimension
        mean_norm = tf.reduce_sum(tf.norm(layer_tensor[:, i:i + dim], axis=-1)) / (tf.reduce_sum(seq_length) + 1e-6)
        tf.summary.scalar(name=column.name, tensor=mean_norm)
        i += dim


def add_norm2_summary(collection_name, summary_prefix="Norm2/", contain_string=""):
    variables = tf.get_collection(collection_name)
    vv = combine_parted_variables(variables)
    for x in vv:
        if contain_string in x.name:
            try:
                tf.summary.scalar(name=summary_prefix + x.name.replace(":", "_"), tensor=tf.norm(x))
            except:
                tf.summary.scalar(name=summary_prefix + x.name.replace(":", "_"), tensor=tf.norm(x, axis=[-2, -1]))


def add_weight_summary(collection_name, summary_prefix="Weight/", contain_string=""):
    variables = tf.get_collection(collection_name)
    vv = combine_parted_variables(variables)
    for x in vv:
        if contain_string in x.name:
            try:
                name = x.name.replace(":", "_")
                x = tf.reshape(x, [-1])

                tf.summary.scalar(name=summary_prefix + "Norm2/" + name,
                                  tensor=tf.norm(x, axis=-1))
                tf.summary.histogram(name=summary_prefix + "Hist/" + name,
                                     values=x)
                mean, variance = tf.nn.moments(x, axes=0)
                tf.summary.scalar(name=summary_prefix + "Mean/" + name,
                                  tensor=mean)
                tf.summary.scalar(name=summary_prefix + "Variance/" + name,
                                  tensor=variance)
                tf.summary.scalar(name=summary_prefix + "PosRatio/" + name, tensor=greater_zero_fraction(x))
            except Exception as e:
                file_logger.info("SummaryOps.add_weight_summary, got exception run : %s | %s" % (e, traceback.format_exc()))


def add_dense_output_summary(collection_name, summary_prefix="DenseOutput/", contain_string=""):
    variables = tf.get_collection(collection_name)
    for x in variables:
        if contain_string in x.name:
            try:
                if len(x.shape) == 3:
                    tf.summary.scalar(name=summary_prefix + "Norm2/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(tf.norm(x)))
                    tf.summary.histogram(name=summary_prefix + "AbsHistMax/" + x.name.replace(":", "_"),
                                         values=tf.reduce_max(tf.abs(x), axis=-1))
                    mean, variance = tf.nn.moments(x, axes=[0, 1])
                    tf.summary.scalar(name=summary_prefix + "Mean/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(mean))
                    tf.summary.scalar(name=summary_prefix + "Variance/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(variance))
                    tf.summary.histogram(name=summary_prefix + "PosR/" + x.name.replace(":", "_"),
                                         values=greater_zero_histogram(x))
                elif x.shape[1] > 1:
                    tf.summary.scalar(name=summary_prefix + "Norm2/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(tf.norm(x, axis=-1)))
                    tf.summary.histogram(name=summary_prefix + "AbsHistMax/" + x.name.replace(":", "_"),
                                         values=tf.reduce_max(tf.abs(x), axis=-1))
                    mean, variance = tf.nn.moments(x, axes=-1)
                    tf.summary.scalar(name=summary_prefix + "Mean/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(mean))
                    tf.summary.scalar(name=summary_prefix + "Variance/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(variance))
                    tf.summary.histogram(name=summary_prefix + "PosR/" + x.name.replace(":", "_"),
                                         values=greater_zero_histogram(x))
                else:
                    tf.summary.scalar(name=summary_prefix + "Norm2/" + x.name.replace(":", "_"),
                                      tensor=tf.reduce_mean(tf.norm(x, axis=-1)))
                    tf.summary.histogram(name=summary_prefix + "AbsHistMax/" + x.name.replace(":", "_"),
                                         values=tf.reduce_max(tf.abs(x)))
                    mean, variance = tf.nn.moments(x, axes=0)
                    tf.summary.scalar(name=summary_prefix + "Mean/" + x.name.replace(":", "_"),
                                      tensor=mean[0])
                    tf.summary.scalar(name=summary_prefix + "Variance/" + x.name.replace(":", "_"),
                                      tensor=variance[0])
                tf.summary.scalar(name=summary_prefix + "PosRatio/" + x.name.replace(":", "_"),
                                  tensor=greater_zero_fraction(x))
            except Exception as e:
                file_logger.info("SummaryOps.add_dense_output_summary, got exception run : %s | %s" % (e, traceback.format_exc()))


# overall fraction
def greater_zero_fraction(value, name=None):
    with tf.name_scope(name, "greater_fraction", [value]):
        value = tf.convert_to_tensor(value, name="value")
        zero = tf.constant(0, dtype=value.dtype, name="zero")
        return math_ops.reduce_mean(
            math_ops.cast(math_ops.greater(value, zero), tf.float32))


# histogram of each sample's zero fraction
def greater_zero_histogram(value, name=None):
    with tf.name_scope(name, "greater_histogram", [value]):
        value = tf.convert_to_tensor(value, name="value")
        zero = tf.constant(0, dtype=value.dtype, name="zero")
        return math_ops.reduce_mean(
            math_ops.cast(math_ops.greater(value, zero), tf.float32), axis=-1)


# attention weight
def add_attention_summary(collection_name, summary_prefix="Att_Weight/", contain_string=""):
    variables = tf.get_collection(collection_name)
    vv = combine_parted_variables(variables)
    for x in vv:
        if contain_string in x.name:
            try:
                tf.summary.scalar(name=summary_prefix + x.name.replace(":", "_"), tensor=tf.reduce_mean(x))
            except Exception as e:
                raise e