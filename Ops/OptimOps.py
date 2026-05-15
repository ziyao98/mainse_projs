#-*- coding: utf-8 -*-
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import OrderedDict

import tensorflow as tf
from tensorflow.contrib import framework as contrib_framework
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import clip_ops
from tensorflow.python.ops import control_flow_ops
from tensorflow.python.ops import init_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import random_ops
from tensorflow.python.ops import variable_scope as vs
from tensorflow.python.summary import summary
from tensorflow.python.training import moving_averages
from tensorflow.python.training import optimizer as optimizer_
from tensorflow.python.training import training as train

from Utils.LogUtil import FileLogger
from Ops import  BasicOps
file_logger = FileLogger.get("OptimOps", "./OptimOps.log")

OPTIMIZER_CLS_NAMES = {"Adagrad": train.AdagradOptimizer,
                       "Adam": train.AdamOptimizer,
                       "Ftrl": train.FtrlOptimizer,
                       "Momentum": train.MomentumOptimizer,
                       "RMSProp": train.RMSPropOptimizer,
                       "SGD": train.GradientDescentOptimizer,
                       "AdaDelta": train.AdadeltaOptimizer}


def get_zero_loss():
    return tf.constant(0.0, dtype=tf.float32)


def ce_loss_with_prob(probs, labels):
    """
    Calculate binary cross-entropy loss with probability as input.

    Args:
        probs: Predicted probabilities in range [0,1], same shape as labels
        labels: Ground truth labels/scores

    Returns: the binary CE loss before reduction
    """

    epsilon = 1e-7
    prob_pred_clip = tf.clip_by_value(probs, epsilon, 1.0 - epsilon)
    loss = - labels * tf.log(prob_pred_clip) - (1 - labels) * tf.log(1 - prob_pred_clip)
    return loss


def sigmoid_pariwise_ce_loss_with_logits(logits, labels):
    """
    Computes pairwise ranking loss using sigmoid cross entropy with logits as input.

    Args:
        logits: Predicted logits, same shape as labels
        labels: Ground truth labels/scores

    Returns:
        rank_loss: Pairwise ranking loss (0 if no valid pairs exist)
    """

    logits_diff_mat = logits - tf.transpose(logits)
    label_mask = tf.greater(labels - tf.transpose(labels), 0)
    logits_diff_mat = tf.boolean_mask(logits_diff_mat, label_mask)
    psudo_labels = tf.ones_like(logits_diff_mat)
    rank_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(logits=logits_diff_mat,
                                                                       labels=psudo_labels))
    rank_loss = tf.where(tf.is_nan(rank_loss), tf.zeros_like(rank_loss), rank_loss)
    return rank_loss


def get_cold_start_lr(target_lr, global_step, init_lr, num_step):
    """
    Linear learning rate warm-up.

    Args:
        target_lr: The target learning rate.
        global_step: The global step.
        init_lr: The initial learning rate.
        num_step: The number of steps to warm-up.
    Returns: The learning rate.
    """

    target_lr = tf.convert_to_tensor(target_lr, dtype=tf.float32)
    init_lr = tf.convert_to_tensor(init_lr, dtype=tf.float32)
    num_step = tf.convert_to_tensor(num_step, dtype=tf.float32)

    cur_lr = init_lr + (target_lr - init_lr) * tf.cast(global_step, tf.float32) / num_step
    cur_lr = tf.minimum(target_lr, tf.maximum(init_lr, cur_lr))
    return cur_lr


def get_optimizer(training_config,
                  global_step=None,
                  lr=None):
    if training_config.optimizer == "AdagradDecayV2":
        if lr == None:
            lr = 1e-3
        opt = tf.train.AdagradDecayOptimizerV2(lr,
                                               global_step,
                                               accumulator_decay_step=training_config.decay_step,
                                               accumulator_decay_rate=training_config.decay_rate)
        return opt
    else:
        raise RuntimeError(".get_optimizer, optimizer not support: %s" % training_config.optimizer)


def optimize_loss(loss,
                  global_step,
                  optimizer,
                  clip_gradients=None,
                  update_ops=None,
                  variables=None,
                  name=None,
                  colocate_gradients_with_ops=False,
                  tensor_to_print=None):
    """ Basic loss optimization.
    """

    loss = ops.convert_to_tensor(loss)
    contrib_framework.assert_scalar(loss)
    if global_step is None:
        global_step = train.get_global_step()
    else:
        train.assert_global_step(global_step)

    summary.scalar("loss", loss)
    lr = lr = tf.get_collection("LEARNING_RATE")[0]
    summary.scalar("learning_rate", lr)

    with vs.variable_scope(name, "OptimizeLoss", [loss, global_step]):
        # --------------------------- Check the Update Ops --------------------------- #
        if update_ops is None:
            update_ops = set(ops.get_collection(ops.GraphKeys.UPDATE_OPS))
        if update_ops:
            loss = control_flow_ops.with_dependencies(list(update_ops), loss)

        # ---------------------------- Check the Optimizer --------------------------- #
        if isinstance(optimizer, optimizer_.Optimizer):
            opt = optimizer
        else:
            raise ValueError(".optimize_loss, optimizer should be an instance of tf.train.Optimizer.")

        # ---------------------------- Check the Variables --------------------------- #
        if variables is None:
            variables = tensorflow.python.ops.variables.trainable_variables()

        # --------------------------- Compute the Gradients -------------------------- #
        gradients = opt.compute_gradients(loss, variables, colocate_gradients_with_ops=colocate_gradients_with_ops)

        # Summary
        summary.scalar("global_norm/gradient_norm", clip_ops.global_norm(list(zip(*gradients))[0]))
        for grad, var in gradients:
            # logging
            file_logger.info(".optimize_loss, var {} has grad.".format(var.name))

            if isinstance(grad, ops.IndexedSlices):
                grad_values = grad.values
            else:
                grad_values = grad

            if grad_values is not None:
                var_name = var.name.replace(":", "_")
                if 'part_0_0' not in var_name:
                    continue
                summary.scalar("gradient_norm/%s" % var_name, clip_ops.global_norm([grad_values]))

        # Clip gradients
        if isinstance(clip_gradients, float):
            gradients_clip = clip_grad_by_norm(gradients, clip_gradients)
        elif callable(clip_gradients):
            gradients_clip = clip_gradients(gradients)
        elif clip_gradients is not None:
            raise ValueError("Unknown type %s for clip_gradients" % type(clip_gradients))
        else:
            gradients_clip = gradients

        # Summary
        summary.scalar("global_norm/clipped_gradient_norm", clip_ops.global_norm(list(zip(*gradients_clip))[0]))

        # ------------------------------ Apply Gradients ----------------------------- #
        grad_updates = opt.apply_gradients(gradients_clip,
                                           global_step=global_step,
                                           name="train")
        train_tensor = control_flow_ops.with_dependencies([grad_updates], loss)

        return train_tensor, -1, -1


def clip_grad_by_norm(grads_and_vars, clip_norm):
  gradients, variables = zip(*grads_and_vars)
  clipped_gradients, _ = clip_ops.clip_by_global_norm(gradients, clip_norm)
  return list(zip(clipped_gradients, variables))


def _add_scaled_noise_to_gradients(grads_and_vars, gradient_noise_scale):
    gradients, variables = zip(*grads_and_vars)
    noisy_gradients = []
    for gradient in gradients:
        if gradient is None:
            noisy_gradients.append(None)
            continue

        if isinstance(gradient, ops.IndexedSlices):
            noise_on_values = random_ops.truncated_normal(tf.shape(gradient.values)) * gradient_noise_scale
            final_gradient = tf.IndexedSlices(values=gradient.values + noise_on_values,
                                              indices=gradient.indices,
                                              dense_shape=gradient.dense_shape)
            noisy_gradients.append(final_gradient)
        else:
            noise = random_ops.truncated_normal(tf.shape(gradient)) * gradient_noise_scale
            noisy_gradients.append(gradient + noise)
    return list(zip(noisy_gradients, variables))


def _multiply_gradients(grads_and_vars, gradient_multipliers):
    multiplied_grads_and_vars = []
    for grad, var in grads_and_vars:
        if (grad is not None and (var in gradient_multipliers or var.name in gradient_multipliers)):
            key = var if var in gradient_multipliers else var.name
            multiplier = constant_op.constant(gradient_multipliers[key], dtype=dtypes.float32)
            if isinstance(grad, ops.IndexedSlices):
                grad_values = grad.values * multiplier
                grad = ops.IndexedSlices(grad_values, grad.indices, grad.dense_shape)
            else:
                grad *= multiplier
        multiplied_grads_and_vars.append((grad, var))
    return multiplied_grads_and_vars
