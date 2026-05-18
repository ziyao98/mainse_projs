from __future__ import absolute_import
from __future__ import absolute_import
from __future__ import division
from __future__ import division
from __future__ import print_function
from __future__ import print_function

import six
from tensorflow.contrib.framework.python.ops import add_arg_scope

from tensorflow.contrib.framework.python.ops import variables
from tensorflow.contrib.layers.python.layers import initializers
from tensorflow.contrib.layers.python.layers import utils
from tensorflow.python.framework import ops
from tensorflow.python.layers import core as core_layers
from tensorflow.python.ops import init_ops
from tensorflow.python.ops import nn
from tensorflow.python.ops import variable_scope
from tensorflow.python.ops import variables as tf_variables
import math


@add_arg_scope
def fully_connected(inputs_list,
                    num_outputs,
                    activation_fn=nn.relu,
                    normalizer_fn=None,
                    normalizer_params=None,
                    weights_initializer=initializers.xavier_initializer(),
                    weights_regularizer=None,
                    biases_initializer=init_ops.zeros_initializer(),
                    biases_regularizer=None,
                    reuse=None,
                    variables_collections=None,
                    outputs_collections=None,
                    trainable=True,
                    scope=None, variance=None):
  """Adds a fully connected layer.

  `fully_connected` creates a variable called `weights`, representing a fully
  connected weight matrix, which is multiplied by the `inputs` to produce a
  `Tensor` of hidden units. If a `normalizer_fn` is provided (such as
  `batch_norm`), it is then applied. Otherwise, if `normalizer_fn` is
  None and a `biases_initializer` is provided then a `biases` variable would be
  created and added the hidden units. Finally, if `activation_fn` is not `None`,
  it is applied to the hidden units as well.

  Note: that if `inputs` have a rank greater than 2, then `inputs` is flattened
  prior to the initial matrix multiply by `weights`.

  Args:
    inputs: A tensor of at least rank 2 and static value for the last dimension;
      i.e. `[batch_size, depth]`, `[None, None, None, channels]`.
    num_outputs: Integer or long, the number of output units in the layer.
    activation_fn: Activation function. The default value is a ReLU function.
      Explicitly set it to None to skip it and maintain a linear activation.
    normalizer_fn: Normalization function to use instead of `biases`. If
      `normalizer_fn` is provided then `biases_initializer` and
      `biases_regularizer` are ignored and `biases` are not created nor added.
      default set to None for no normalizer function
    normalizer_params: Normalization function parameters.
    weights_initializer: An initializer for the weights.
    weights_regularizer: Optional regularizer for the weights.
    biases_initializer: An initializer for the biases. If None skip biases.
    biases_regularizer: Optional regularizer for the biases.
    reuse: Whether or not the layer and its variables should be reused. To be
      able to reuse the layer scope must be given.
    variables_collections: Optional list of collections for all the variables or
      a dictionary containing a different list of collections per variable.
    outputs_collections: Collection to add the outputs.
    trainable: If `True` also add variables to the graph collection
      `GraphKeys.TRAINABLE_VARIABLES` (see tf.Variable).
    scope: Optional scope for variable_scope.

  Returns:
     The tensor variable representing the result of the series of operations.

  Raises:
    ValueError: If x has rank less than 2 or if its last dimension is not set.
  """
  if not isinstance(num_outputs, six.integer_types):
    raise ValueError(
      'num_outputs should be int or long, got %s.' % (num_outputs,))

  adfeat_outputs_list=[]
  if isinstance(inputs_list, list) and len(inputs_list) > 1:
    for index, inputs in enumerate(inputs_list[1:]):
      adfeat_layer_variable_getter = _build_variable_getter({'bias': 'biases_adfeat_{}'.format(index),
                                                             'kernel': 'weights_adfeat_{}'.format(index)})
      with variable_scope.variable_scope(
          scope,
          'fully_connected_adfeat_{}'.format(index), [inputs],
          reuse=reuse,
          custom_getter=adfeat_layer_variable_getter) as sc_adfeat:

        if variance is not None and variance > 0.0:
          initializer = init_ops.truncated_normal_initializer(mean=0., stddev=math.sqrt(variance))
        else:
          initializer = weights_initializer

        inputs = ops.convert_to_tensor(inputs)
        layer = core_layers.Dense(
          units=num_outputs,
          activation=None,
          use_bias=not normalizer_fn and biases_initializer,
          kernel_initializer=initializer,
          bias_initializer=biases_initializer,
          kernel_regularizer=weights_regularizer,
          bias_regularizer=biases_regularizer,
          activity_regularizer=None,
          trainable=trainable,
          name=sc_adfeat.name,
          dtype=inputs.dtype.base_dtype,
          _scope=sc_adfeat,
          _reuse=reuse)
        adfeat_outputs = layer.apply(inputs)
        # Add variables to collections.
        _add_variable_to_collections(layer.kernel, variables_collections, 'weights')
        if layer.bias is not None:
          _add_variable_to_collections(layer.bias, variables_collections, 'biases')
        adfeat_outputs_list.append(adfeat_outputs)

  layer_variable_getter=_build_variable_getter({'bias': 'biases',
                                                'kernel': 'weights'})
  if isinstance(inputs_list, list):
    inputs=inputs_list[0]
  else:
    inputs=inputs_list

  with variable_scope.variable_scope(
          scope, 'fully_connected', [inputs],
          reuse = reuse, custom_getter = layer_variable_getter) as sc:
    inputs=ops.convert_to_tensor(inputs)
    layer=core_layers.Dense(
      units = num_outputs,
      activation = None,
      use_bias = not normalizer_fn and biases_initializer,
      kernel_initializer = weights_initializer,
      bias_initializer = biases_initializer,
      kernel_regularizer = weights_regularizer,
      bias_regularizer = biases_regularizer,
      activity_regularizer = None,
      trainable = trainable,
      name = sc.name,
      dtype = inputs.dtype.base_dtype,
      _scope = sc,
      _reuse = reuse)
    outputs=layer.apply(inputs)

    # Add variables to collections.
    _add_variable_to_collections(layer.kernel, variables_collections, 'weights')
    if layer.bias is not None:
      _add_variable_to_collections(layer.bias, variables_collections, 'biases')

    for temp_outputs in adfeat_outputs_list:
      outputs = outputs + temp_outputs

    # Apply normalizer function / layer.
    if normalizer_fn is not None:
      if not normalizer_params:
        normalizer_params = {}
      outputs = normalizer_fn(outputs, **normalizer_params)

    if activation_fn is not None:
      outputs = activation_fn(outputs)

  return utils.collect_named_outputs(outputs_collections, sc.name, outputs)


def _build_variable_getter(rename=None):
  """Build a model variable getter that respects scope getter and renames."""

  # VariableScope will nest the getters
  def layer_variable_getter(getter, *args, **kwargs):
    kwargs['rename'] = rename
    return _model_variable_getter(getter, *args, **kwargs)

  return layer_variable_getter


def _add_variable_to_collections(variable, collections_set, collections_name):
  """Adds variable (or all its parts) to all collections with that name."""
  collections = utils.get_variable_collections(
    collections_set, collections_name) or []
  variables_list = [variable]
  if isinstance(variable, tf_variables.PartitionedVariable):
    variables_list = [v for v in variable]
  for collection in collections:
    for var in variables_list:
      if var not in ops.get_collection(collection):
        ops.add_to_collection(collection, var)


def _model_variable_getter(getter, name, shape=None, dtype=None,
                           initializer=None, regularizer=None, trainable=True,
                           collections=None, caching_device=None,
                           partitioner=None, rename=None, use_resource=None,
                           **_):
  """Getter that uses model_variable for compatibility with core layers."""
  short_name = name.split('/')[-1]
  if rename and short_name in rename:
    name_components = name.split('/')
    name_components[-1] = rename[short_name]
    name = '/'.join(name_components)
  return variables.model_variable(
    name, shape=shape, dtype=dtype, initializer=initializer,
    regularizer=regularizer, collections=collections, trainable=trainable,
    caching_device=caching_device, partitioner=partitioner,
    custom_getter=getter, use_resource=use_resource)
