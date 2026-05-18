# -*- coding: utf-8 -*-
import tensorflow as tf
from tensorflow.contrib import layers


def SKConv(input, filters=1, width=3, M=2, r=16, L=32, G=1, name='skconv'):
  branches = []
  min_channels = 32
  mid_channels = max(input.shape[-1].value // r, min_channels)
  for i in range(M):
    dilation = 1 + i
    conv_result = layers.conv2d(inputs=input, filters=filters, kernel_size=(width, 1),
                                padding='same', activation=tf.nn.relu, dilation_rate=(dilation, 1))
    branches.append(conv_result)
  y = tf.stack(branches, axis=1)
  u = tf.reduce_sum(y, axis=1)
  s = tf.reduce_mean(u, axis=[1, 2])
  s = tf.expand_dims(tf.expand_dims(s, axis=1), axis=1)
  fc1 = layers.conv2d(inputs=s, num_outputs=mid_channels, kernel_size=(1, 1), padding='valid')
  fc2 = layers.conv2d(inputs=fc1, num_outputs=filters * M, kernel_size=(1, 1), padding='valid')
  w = tf.reshape(fc2, [-1, M, filters])
  w = tf.nn.softmax(w, dim=1)
  w = tf.expand_dims(tf.expand_dims(w, axis=2), axis=2)
  y = tf.multiply(y, w)
  y = tf.reduce_sum(y, axis=1)
  return y
