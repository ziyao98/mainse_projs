from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import tensorflow as tf
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.framework import sparse_tensor
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import check_ops
from tensorflow.python.ops import confusion_matrix
from tensorflow.python.ops import control_flow_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import nn
from tensorflow.python.ops import sets
from tensorflow.python.ops import sparse_ops
from tensorflow.python.ops import state_ops
from tensorflow.python.ops import variable_scope
from tensorflow.python.ops import weights_broadcast_ops

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("MetricOps", "./MetricOps.log")

def count_trainable_params(trainable_variables, except_var_key="Embedding"):
    total_params = 0
    for var in trainable_variables:
        if except_var_key and except_var_key in var.name:
            continue
        total_params += int(np.prod(var.shape))
    return total_params

def _remove_squeezable_dimensions(predictions, labels, weights):
    predictions = ops.convert_to_tensor(predictions)
    if labels is not None:
        labels, predictions = confusion_matrix.remove_squeezable_dimensions(labels, predictions)
        predictions.get_shape().assert_is_compatible_with(labels.get_shape())

    if weights is None:
        return predictions, labels, None

    weights = ops.convert_to_tensor(weights)
    weights_shape = weights.get_shape()
    weights_rank = weights_shape.ndims
    if weights_rank == 0:
        return predictions, labels, weights

    predictions_shape = predictions.get_shape()
    predictions_rank = predictions_shape.ndims
    if (predictions_rank is not None) and (weights_rank is not None):
        # Use static rank.
        if weights_rank - predictions_rank == 1:
            weights = array_ops.squeeze(weights, [-1])
        elif predictions_rank - weights_rank == 1:
            weights = array_ops.expand_dims(weights, [-1])
    else:
        # Use dynamic rank.
        weights_rank_tensor = array_ops.rank(weights)
        rank_diff = weights_rank_tensor - array_ops.rank(predictions)

        def _maybe_expand_weights():
            return control_flow_ops.cond(
                math_ops.equal(rank_diff, -1),
                lambda: array_ops.expand_dims(weights, [-1]),
                lambda: weights)

        # Don't attempt squeeze if it will fail based on static check.
        if ((weights_rank is not None) and
                (not weights_shape.dims[-1].is_compatible_with(1))):
            maybe_squeeze_weights = lambda: weights
        else:
            maybe_squeeze_weights = lambda: array_ops.squeeze(weights, [-1])

        def _maybe_adjust_weights():
            return control_flow_ops.cond(
                math_ops.equal(rank_diff, 1),
                maybe_squeeze_weights,
                _maybe_expand_weights)

        # If weights are scalar, do nothing. Otherwise, try to add or remove a
        # dimension to match predictions.
        weights = control_flow_ops.cond(
            math_ops.equal(weights_rank_tensor, 0),
            lambda: weights, _maybe_adjust_weights)
    return predictions, labels, weights


def _create_local(name, shape, collections=None, validate_shape=True,
                  dtype=dtypes.float32):
    collections = list(collections or [])
    collections += [ops.GraphKeys.LOCAL_VARIABLES]
    return variable_scope.variable(
        array_ops.zeros(shape, dtype=dtype),
        name=name,
        trainable=False,
        collections=collections,
        validate_shape=validate_shape)


def _confusion_matrix_at_thresholds(labels, predictions, thresholds, weights=None):
    includes = ('tp', 'fn', 'tn', 'fp')

    predictions, labels, weights = _remove_squeezable_dimensions(predictions=math_ops.to_float(predictions),
                                                                 labels=math_ops.cast(labels, dtype=dtypes.bool),
                                                                 weights=weights)

    num_thresholds = len(thresholds)

    # Reshape predictions and labels.
    predictions_2d = array_ops.reshape(predictions, [-1, 1])
    labels_2d = array_ops.reshape(
        math_ops.cast(labels, dtype=dtypes.bool), [1, -1])

    # Use static shape if known.
    num_predictions = predictions_2d.get_shape().as_list()[0]

    # Otherwise use dynamic shape.
    if num_predictions is None:
        num_predictions = array_ops.shape(predictions_2d)[0]
    thresh_tiled = array_ops.tile(
        array_ops.expand_dims(array_ops.constant(thresholds), [1]),
        array_ops.stack([1, num_predictions]))

    # Tile the predictions after thresholding them across different thresholds.
    pred_is_pos = math_ops.greater(
        array_ops.tile(array_ops.transpose(predictions_2d), [num_thresholds, 1]),
        thresh_tiled)
    if ('fn' in includes) or ('tn' in includes):
        pred_is_neg = math_ops.logical_not(pred_is_pos)

    # Tile labels by number of thresholds
    label_is_pos = array_ops.tile(labels_2d, [num_thresholds, 1])
    if ('fp' in includes) or ('tn' in includes):
        label_is_neg = math_ops.logical_not(label_is_pos)

    if weights is not None:
        weights = weights_broadcast_ops.broadcast_weights(
            math_ops.to_float(weights), predictions)
        weights_tiled = array_ops.tile(array_ops.reshape(
            weights, [1, -1]), [num_thresholds, 1])
        thresh_tiled.get_shape().assert_is_compatible_with(
            weights_tiled.get_shape())
    else:
        weights_tiled = None

    values = {}
    update_ops = {}

    if 'tp' in includes:
        true_p = _create_local('true_positives', shape=[num_thresholds])
        is_true_positive = math_ops.to_float(
            math_ops.logical_and(label_is_pos, pred_is_pos))
        if weights_tiled is not None:
            is_true_positive *= weights_tiled
        update_ops['tp'] = state_ops.assign_add(
            true_p, math_ops.reduce_sum(is_true_positive, 1))
        # values['tp'] = true_p
        values['tp'] = math_ops.reduce_sum(is_true_positive, 1)

    if 'fn' in includes:
        false_n = _create_local('false_negatives', shape=[num_thresholds])
        is_false_negative = math_ops.to_float(
            math_ops.logical_and(label_is_pos, pred_is_neg))
        if weights_tiled is not None:
            is_false_negative *= weights_tiled
        update_ops['fn'] = state_ops.assign_add(
            false_n, math_ops.reduce_sum(is_false_negative, 1))
        # values['fn'] = false_n
        values['fn'] = math_ops.reduce_sum(is_false_negative, 1)

    if 'tn' in includes:
        true_n = _create_local('true_negatives', shape=[num_thresholds])
        is_true_negative = math_ops.to_float(
            math_ops.logical_and(label_is_neg, pred_is_neg))
        if weights_tiled is not None:
            is_true_negative *= weights_tiled
        update_ops['tn'] = state_ops.assign_add(
            true_n, math_ops.reduce_sum(is_true_negative, 1))
        # values['tn'] = true_n
        values['tn'] = math_ops.reduce_sum(is_true_negative, 1)

    if 'fp' in includes:
        false_p = _create_local('false_positives', shape=[num_thresholds])
        is_false_positive = math_ops.to_float(
            math_ops.logical_and(label_is_neg, pred_is_pos))
        if weights_tiled is not None:
            is_false_positive *= weights_tiled
        update_ops['fp'] = state_ops.assign_add(
            false_p, math_ops.reduce_sum(is_false_positive, 1))
        # values['fp'] = false_p
        values['fp'] = math_ops.reduce_sum(is_false_positive, 1)

    return values, update_ops


def auc(labels,
        predictions,
        weights=None,
        num_thresholds=200,
        metrics_collections=None,
        updates_collections=None,
        curve='ROC',
        name=None):
    with variable_scope.variable_scope(name, 'auc', (labels, predictions, weights)):
        if curve != 'ROC' and curve != 'PR':
            raise ValueError('curve must be either ROC or PR, %s unknown' % curve)

        kepsilon = 1e-7
        thresholds = [(i + 1) * 1.0 / (num_thresholds - 1) for i in range(num_thresholds - 2)]
        thresholds = [0.0 - kepsilon] + thresholds + [1.0 + kepsilon]

        values, update_ops = _confusion_matrix_at_thresholds(labels, predictions, thresholds, weights)

        # Add epsilons to avoid dividing by 0.
        epsilon = 1.0e-6

        def compute_auc(tp, fn, tn, fp, name):
            """Computes the roc-auc or pr-auc based on confusion counts."""
            rec = math_ops.div(tp + epsilon, tp + fn + epsilon)
            if curve == 'ROC':
                fp_rate = math_ops.div(fp, fp + tn + epsilon)
                x = fp_rate
                y = rec
            else:  # curve == 'PR'.
                prec = math_ops.div(tp + epsilon, tp + fp + epsilon)
                x = rec
                y = prec
            return math_ops.reduce_sum(math_ops.multiply(x[:num_thresholds - 1] - x[1:], (y[:num_thresholds - 1] + y[1:]) / 2.),
                                       name=name)

        # sum up the areas of all the trapeziums
        auc_value = compute_auc(values['tp'], values['fn'], values['tn'], values['fp'], 'value')
        update_op = compute_auc(update_ops['tp'], update_ops['fn'], update_ops['tn'], update_ops['fp'],'update_op')

        if metrics_collections:
            ops.add_to_collections(metrics_collections, auc_value)

        if updates_collections:
            ops.add_to_collections(updates_collections, update_op)

        return auc_value, update_op