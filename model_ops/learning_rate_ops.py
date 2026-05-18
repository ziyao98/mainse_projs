# coding=utf-8
import tensorflow as tf


def lr_cold_start(lr_tensor, global_step, lrcs_init_lr, lrcs_step):
  """
  Linear  interpolation increase learning rate from "lrcs_init_lr" to "lr_tensor"
  when global step increase from 0 to "lrcs_step"
  :param lr_tensor:
  :param globalstep:
  :param lrcs_init_lr:
  :param lrcs_step:
  :return: Tensor represents new learning rate
  """
  lrcs_init_lr = tf.convert_to_tensor(lrcs_init_lr, dtype=tf.float32)
  lrcs_step = tf.convert_to_tensor(lrcs_step, dtype=tf.float32)
  tlr = lrcs_init_lr + (lr_tensor - lrcs_init_lr) * tf.cast(global_step, tf.float32) / lrcs_step
  tlr = tf.minimum(lr_tensor, tf.maximum(lrcs_init_lr, tlr))
  return tlr
