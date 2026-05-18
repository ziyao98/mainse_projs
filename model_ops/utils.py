import tensorflow as tf
import tensorflow.contrib.layers as layers
from tensorflow.contrib.layers.python.layers import initializers
from tensorflow.python.ops import array_ops

from model_ops.tflog import tflogger as logging


def reset_variables(collection_key=tf.GraphKeys.LOCAL_VARIABLES, matchname='auc/'):
  localv = tf.get_collection(collection_key)
  localv = [x for x in localv if matchname in x.name]
  retvops = [tf.assign(x, array_ops.zeros(shape=x.get_shape(), dtype=x.dtype)) for x in localv]
  if len(retvops) == 0:
    return None, None
  retvops = tf.tuple(retvops)
  return retvops, localv


def getActivationFunctionOp(act_name="relu"):
  if type(act_name) != str and type(act_name) != unicode:
    logging.warn("type(act_name) != str")
    logging.warn(type(act_name))
    return act_name
  if act_name.lower() == 'relu':
    return tf.nn.relu
  elif act_name.lower() == 'tanh':
    return tf.nn.tanh
  elif act_name.lower() == 'lrelu':
    return lambda x: tf.nn.leaky_relu(x, alpha=0.01)
  elif act_name.lower() == 'llrelu':
    return lambda x: tf.nn.leaky_relu(x, alpha=0.1)
  elif act_name.lower() == 'gelu':
    return lambda x: gelu(x)
  elif act_name.lower() == 'elu':
    return lambda x: tf.nn.elu(x)
  elif act_name.lower() == 'prelu':
    return lambda x: parametric_relu(x)
  elif act_name.lower() == 'dice':
    return lambda x: dice(x)
  elif act_name.lower() == 'swish':
    return lambda x: swish(x)
  else:
    return None


def swish(_x):
  # pylint: disable=g-doc-args
  """Computes the Swish activation function: `x * sigmoid(x)`.

  Source: "Searching for Activation Functions" (Ramachandran et al. 2017)
  https://arxiv.org/abs/1710.05941

  Args:
    features: A `Tensor` representing preactivation values.
    name: A name for the operation (optional).

  Returns:
    The activation value.
  """
  # pylint: enable=g-doc-args
  return _x * tf.sigmoid(_x)


def dice(_x, axis=-1, epsilon=0.000000001, name=''):
  with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
    alphas = tf.get_variable('alpha' + name, [_x.get_shape()[-1]],
                             initializer=tf.constant_initializer(0.0),
                             dtype=tf.float32)
    input_shape = list(_x.get_shape())

    reduction_axes = list(range(len(input_shape)))
    del reduction_axes[axis]
    broadcast_shape = [1] * len(input_shape)
    broadcast_shape[axis] = input_shape[axis]

  # case: train mode (uses stats of the current batch)
  mean = tf.reduce_mean(_x, axis=reduction_axes)
  brodcast_mean = tf.reshape(mean, broadcast_shape)
  std = tf.reduce_mean(tf.square(_x - brodcast_mean) +
                       epsilon, axis=reduction_axes)
  std = tf.sqrt(std)
  brodcast_std = tf.reshape(std, broadcast_shape)
  x_normed = (_x - brodcast_mean) / (brodcast_std + epsilon)
  # x_normed = tf.layers.batch_normalization(_x, center=False, scale=False)
  x_p = tf.sigmoid(x_normed)

  return alphas * (1.0 - x_p) * _x + x_p * _x


def parametric_relu(_x):
  alphas = tf.get_variable('alpha', [_x.get_shape()[-1]],
                           initializer=tf.constant_initializer(0.0),
                           dtype=tf.float32)
  pos = tf.nn.relu(_x)
  neg = alphas * (_x - abs(_x)) * 0.5

  return pos + neg


def gelu(input_tensor):
  """Gaussian Error Linear Unit.
  This is a smoother version of the RELU.
  Original paper: https://arxiv.org/abs/1606.08415
  Args:
    input_tensor: float Tensor to perform activation.
  Returns:
    `input_tensor` with the GELU activation applied.
  """
  cdf = 0.5 * (1.0 + tf.erf(input_tensor / tf.sqrt(2.0)))
  return input_tensor * cdf


def getInitOp(init_para, init_name="zero"):
  if type(init_name) != str and type(init_name) != unicode:
    logging.warn("type(act_name) != str")
    logging.warn(type(init_name))
    return init_name
  if init_name.lower() == 'zero':
    return tf.zeros_initializer
  elif init_name.lower() == 'constant':
    return tf.constant_initializer(init_para)
  elif init_name.lower() == 'xavier':
    return initializers.xavier_initializer()
  else:
    return tf.zeros_initializer


def getOptimizer(training_config, global_step=None, learning_rate=None, learning_rate_decay_fn=None,
                 gs_for_ev_optimizer=None):
  opt = None
  if training_config.optimizer == "AdagradDecay":
    if learning_rate == None:
      learning_rate = 0.01
    if learning_rate_decay_fn is not None:
      if global_step is None:
        raise ValueError("global_step is required for learning_rate_decay_fn.")
      learning_rate = learning_rate_decay_fn(learning_rate, global_step)
      tf.summary.scalar("learning_rate", learning_rate)
    opt = tf.train.AdagradDecayOptimizer(learning_rate, global_step,
                                         accumulator_decay_step=training_config.decay_step,
                                         accumulator_decay_rate=training_config.decay_rate)
  elif training_config.optimizer == "AdagradDecayV2":
    if learning_rate == None:
      learning_rate = 0.01
    if learning_rate_decay_fn is not None:
      if global_step is None:
        raise ValueError("global_step is required for learning_rate_decay_fn.")
      learning_rate = learning_rate_decay_fn(learning_rate, global_step)
      tf.summary.scalar("learning_rate", learning_rate)
    if gs_for_ev_optimizer is None:
      raise ValueError("gs_for_ev_optimizer is required for AdagradDecayOptimizerV2.")
    opt = tf.train.AdagradDecayOptimizerV2(learning_rate, gs_for_ev_optimizer,
                                           accumulator_decay_step=training_config.decay_step,
                                           accumulator_decay_rate=training_config.decay_rate)
  elif training_config.optimizer == "Adagrad":
    if learning_rate == None:
      learning_rate = 0.01
    if learning_rate_decay_fn is not None:
      if global_step is None:
        raise ValueError("global_step is required for learning_rate_decay_fn.")
      learning_rate = learning_rate_decay_fn(learning_rate, global_step)
      tf.summary.scalar("learning_rate", learning_rate)
    opt = tf.train.AdagradOptimizer(learning_rate=learning_rate,
                                    initial_accumulator_value=training_config.initial_accumulator_value,
                                    use_locking=training_config.optimizer_use_lock)

  elif training_config.optimizer in layers.OPTIMIZER_CLS_NAMES:
    opt = lambda lr: layers.OPTIMIZER_CLS_NAMES[training_config.optimizer](lr,
                                                                           use_locking=training_config.optimizer_use_lock)
  else:
    logging.warn("Optimizer [%s] not implemented" % training_config.optimizer)
    return training_config.optimizer

  if training_config.sending_all_variables:
    opt.open_auto_record(True)
  return opt
