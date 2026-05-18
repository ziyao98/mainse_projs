import tensorflow as tf

from tensorflow.contrib import layers as contrib_layers


def resnet_fn(net,
              hidden_units, shortcut, aggregation,
              activation_fn, is_training, variables_collections,
              outputs_collections):
  """Deep Neural Network logit_fn.
  (This is general DNN called ResDNN, which support residual connections.)
  Args:
      hidden_units: Iterable of integer number of hidden units per layer.
      shortcut: String or list, support several patterns.
          `normal`: use normal DNN with no residual connections
          `first_dense`: add addition connections from first hidden layer to all hidden layers.
          `last_dense`: add addition connections from all previous hidden layers to last layer.
          `dense`: add addition connections between all hidden layers, similar to DenseNet.
          `resnet`: add addition connections between adjacent hidden layers, similar to ResNet.
          arbitrary connections string: add addition connections between layer0 to layer1 like '01', separated by comma
              eg: '01,03,12'  index start from zero (input_layer), max index is len(hidden_units), smaller index first.
      aggregation: `sum` or `concat`, `sum` can only used for same hidden size architecture.
      activation_fn: Activation function applied to each layer.
      dropout: When not `None`, the probability we will drop out a given coordinate.
      batch_norm: Bool, Whether to use BN in dnn.
      input_layer_partitioner: Partitioner for input layer.
  Returns:
      A `Tensor` representing the logits, or a list of `Tensor`'s representing
    multiple logits in the MultiHead case.
  Raises:
      AssertError: If aggregation is not one of `sum` or `concat`;
      ValueError: If aggregation is `sum` and hidden_units is different;
      AssertError: If shortcut is string, but not one of `first_dense`, `last_dense`, `dense` or `resnet`;
  """
  aggregation = aggregation or "concat"  # default use concat
  assert aggregation in {"sum", "concat"}, "Invalid aggregation: {}".format(aggregation)
  if len(set(hidden_units)) != 1 and aggregation == "sum":
    raise ValueError("Can not set `sum` aggregation for different hidden units.")
  if shortcut[0].isalpha():
    assert shortcut in {'normal', 'first_dense', 'last_dense', 'dense', 'resnet'}, (
      'Invalid connect mode: {}'.format(shortcut))

  def residual_fn(nets, mode):
    if mode == "sum":
      return tf.add_n(nets)
      # return tf.reduce_prod(nets, axis=0)
    elif mode == "concat":
      return tf.concat(nets, axis=1)

  # Input layer to first hidden layer.
  with tf.variable_scope(
      'hiddenlayer_{}'.format(1), values=(net,)) as hidden_layer_scope:

    net = contrib_layers.fully_connected(
      net,
      hidden_units[0],
      activation_fn=activation_fn,
      scope=hidden_layer_scope,
      variables_collections=variables_collections,
      outputs_collections=outputs_collections,
      normalizer_fn=contrib_layers.batch_norm,
      normalizer_params={"scale": True, "is_training": is_training})
    # if batch_norm:
    #   net = contrib_layers.batch_norm(net, is_training=is_training, scale=True)
  layers = [net]  # 1st hidden layer

  for layer_id, num_hidden_units in enumerate(hidden_units[1:]):
    with tf.variable_scope(
        'hiddenlayer_{}'.format(layer_id + 2), values=(net,)) as hidden_layer_scope:
      net = contrib_layers.fully_connected(
        net,
        num_hidden_units,
        activation_fn=activation_fn,
        scope=hidden_layer_scope,
        variables_collections=variables_collections,
        outputs_collections=outputs_collections,
        normalizer_fn=contrib_layers.batch_norm,
        normalizer_params={"scale": True, "is_training": is_training})

      # This is ResDNN architecture.
      if shortcut != 'normal':
        if shortcut == 'first_dense':
          # This connect input features to each DNN layers
          net = residual_fn([net, layers[0]], aggregation)
        elif shortcut == 'last_dense':
          if layer_id == len(hidden_units) - 1:
            # This concat each DNN layers to final feature layer.
            net = residual_fn([net] + layers, aggregation)
        elif shortcut == 'dense':
          # This concat all layers between each other.
          net = residual_fn([net] + layers, aggregation)
        elif shortcut == 'resnet':
          # This concat previous layers in turn. eg: 0-1, 1-2, 2-3, ...
          net = residual_fn([net, layers[-1]], aggregation)
        else:
          # This is arbitrary connections, '01,03,13', small index layer first
          # map each layer index to its previous connect layer index: {1: [0], 3: [0, 1]}
          connect_pair = shortcut.split(",")
          connect_map = {}
          for i, j in connect_pair:  # ['01','03','13']
            if int(j) not in connect_map:
              connect_map[int(j)] = [int(i)]
            else:
              connect_map[j].append(int(i))
          if layer_id + 1 in connect_map:
            previous_layers = [net for idx, net in enumerate(layers) if idx in connect_map[layer_id + 1]]
          else:
            previous_layers = []
          net = residual_fn([net] + previous_layers, aggregation)

        layers.append(net)

      # # Add dropout and BN.
      # if batch_norm:
      #   net = contrib_layers.batch_norm(net, is_training=is_training,
      #                                   scale=True)  # add bn layer, it has been added in high version tf

  return net