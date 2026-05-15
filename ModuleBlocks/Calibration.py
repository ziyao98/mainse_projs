# -*- coding: utf-8 -*-

import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.python.ops import variable_scope


def basic_isotonic_reg_calib(predictions,
                             num_bins=100,
                             scope="Basic_Isotonic_Calib",
                             reuse=None,
                             variables_collections=None):
    with tf.variable_scope(scope, reuse=reuse):
        ori_shape = tf.shape(predictions)
        pred_flat = tf.reshape(predictions, [-1])

        # Construct a differentiable sequence that is nonnegative and monotonically increasing
        bin_deltas = tf.get_variable(name="Bin_Deltas",
                                     shape=[num_bins],
                                     dtype=tf.float32,
                                     initializer=tf.constant_initializer(1.0 / num_bins),
                                     collections=variables_collections,
                                     trainable=True)
        epsilon = 1e-7
        bin_deltas = tf.nn.softplus(bin_deltas) + epsilon
        bin_cumsum = tf.cumsum(bin_deltas)
        bin_cumsum = bin_cumsum / (tf.reduce_max(bin_cumsum) + epsilon)

        # Find the bin index corresponding to the original predictions
        bin_indices = tf.cast(pred_flat * num_bins, tf.int32)
        bin_indices = tf.clip_by_value(bin_indices, 0, num_bins - 1)

        # Calibrate the predictions
        calib_pred_flat = tf.gather(bin_cumsum, bin_indices)
        calib_pred = tf.reshape(calib_pred_flat, ori_shape)

        return calib_pred