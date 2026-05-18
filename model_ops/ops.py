import re
import traceback

import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.contrib.layers.python.layers import initializers
from tensorflow.contrib.layers.python.layers import layers
from tensorflow.contrib.layers.python.layers import regularizers
from tensorflow.python.ops import init_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import partitioned_variables

from model_ops import fc
from model_ops.tflog import tflogger as logging


def partitioner(ps_num, mem=8 * 1024 * 1024):
  linear_partitioner = partitioned_variables.min_max_variable_partitioner(
    max_partitions=ps_num,
    min_slice_size=mem)
  return linear_partitioner


def fix_partitioner(ps_num):
  linear_partitioner = partitioned_variables.fixed_size_partitioner(
    num_shards=ps_num)
  return linear_partitioner


def combine_parted_variables(vs, combine_postfix='/combine'):
  mmap = {}
  for x in vs:
    mkey = re.sub('/part_[0-9]*:', '/', x.name)
    if mkey in mmap:
      mmap[mkey].append(x)
    else:
      mmap[mkey] = [x]
  return [tf.concat(t, 0, name=k.replace(':', '_') + combine_postfix) for k, t in mmap.items()]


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
    tf.summary.histogram(name="embedding/" + column.name, values=layer_tensor[:, i:i + dim])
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
      logging.info("add norm2 %s to summary with shape %s" % (str(x.name), str(x.shape)))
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
        logging.info("add weight %s to summary with shape %s" % (str(x.name), str(x.shape)))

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
        logging.warn('Got exception run : %s | %s' % (e, traceback.format_exc()))
        logging.warn("add_dense_output_summary with rank not 2: [%s],shape=[%s]" % (str(x.name), str(x.shape)))


def add_dense_output_summary(collection_name, summary_prefix="DenseOutput/", contain_string=""):
  variables = tf.get_collection(collection_name)
  for x in variables:
    if contain_string in x.name:
      try:
        logging.info("add dense_output %s to summary with shape %s" % (str(x.name), str(x.shape)))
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
        tf.summary.scalar(name=summary_prefix + "PosRatio/" + x.name.replace(":", "_"), tensor=greater_zero_fraction(x))
      except Exception as e:
        logging.warn('Got exception run : %s | %s' % (e, traceback.format_exc()))
        logging.warn("add_dense_output_summary with rank not 2: [%s],shape=[%s]" % (str(x.name), str(x.shape)))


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


def add_layer_summary(value, tag):
  tf.summary.scalar("%s/fraction_of_zero_values" % tag, tf.nn.zero_fraction(value))
  tf.summary.histogram("%s/activation" % tag, value)


def add_logits_summary(name, tensor):
  tf.summary.scalar("%s/scalar/mean" % name, tf.reduce_mean(tensor))
  tf.summary.scalar("%s/scalar/max" % name, tf.reduce_max(tensor))
  tf.summary.scalar("%s/scalar/min" % name, tf.reduce_min(tensor))
  tf.summary.histogram("%s/histogram" % name, tensor)


def model_arg_scope(weight_decay=0.0005, weights_initializer=initializers.xavier_initializer(),
                    biases_initializer=init_ops.zeros_initializer()):
  with arg_scope(
      [layers.fully_connected, layers.conv2d, fc.fully_connected],
      weights_initializer=weights_initializer,
      weights_regularizer=regularizers.l2_regularizer(weight_decay),
      biases_initializer=init_ops.zeros_initializer()) as arg_sc:
    return arg_sc


# attention weight
def add_attention_summary(collection_name, summary_prefix="Att_Weight/", contain_string=""):
  variables = tf.get_collection(collection_name)
  vv = combine_parted_variables(variables)
  for x in vv:
    if contain_string in x.name:
      logging.info("add att %s to summary with shape %s" % (str(x.name), str(x.shape)))
      try:
        tf.summary.scalar(name=summary_prefix + x.name.replace(":", "_"), tensor=tf.reduce_mean(x))
      except Exception, e:
        raise e

def add_norm2_summary_v2(collection_name, summary_prefix="Norm2/", contain_string="", exclude_string=""):
  variables = tf.get_collection(collection_name)
  vv = combine_parted_variables_v2(variables)
  for x in vv:
    if contain_string in x.name and exclude_string not in x.name:
      try:
        tf.summary.scalar(name=summary_prefix + x.name.replace(":", "_"), tensor=tf.norm(x))
        logging.info("add norm2 %s to summary with shape %s" % (str(x.name), str(x.shape)))
      except:
        logging.info("WARN: add norm2 %s to summary with shape %s FAILED." % (str(x.name), str(x.shape)))

def combine_parted_variables_v2(vs, combine_postfix='/combine'):
  mmap = {}
  for x in vs:
    mkey = re.sub('/part_[0-9]*/', '/', x.name)
    if mkey in mmap:
      mmap[mkey].append(x)
    else:
      mmap[mkey] = [x]
  return [tf.concat(t, 0, name=k.replace(':', '_') + combine_postfix) for k, t in mmap.items()]