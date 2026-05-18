import tensorflow as tf


def focal_loss(logits, labels, alpha=0.25, gamma=2):
  """
  Computer focal loss for binary classification
  Args:
    labels: A int32 tensor of shape [batch_size].
    logits: A float32 tensor of shape [batch_size].
    alpha: A scalar for focal loss alpha hyper-parameter. If positive samples number
    > negtive samples number, alpha < 0.5 and vice versa.
    gamma: A scalar for focal loss gamma hyper-parameter.
  Returns:
    A tensor of the same shape as `lables`
  """
  y_pred = tf.nn.sigmoid(logits)
  labels = tf.to_float(labels)
  L = -labels * (1 - alpha) * ((1 - y_pred) ** gamma) * tf.log(y_pred) - \
      (1 - labels) * alpha * (y_pred ** gamma) * tf.log(1 - y_pred)
  return L
