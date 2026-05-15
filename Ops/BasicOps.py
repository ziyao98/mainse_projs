#-*- coding: utf-8 -*-

import tensorflow as tf
from tensorflow.python.ops import array_ops
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.contrib.layers.python.layers import initializers
from tensorflow.contrib.layers.python.layers import layers
from tensorflow.contrib.layers.python.layers import regularizers
from tensorflow.python.ops import init_ops


def print_tensor_shape_op(tensor):
    """
    Return the shape of a TensorFlow tensor for debugging purposes.

    Parameters:
        tensor: A TensorFlow tensor (of any rank) whose shape needs to be inspected.

    Returns:
        A TensorFlow tensor that represents the shape of the input tensor.
    """

    tensor_shape = tf.shape(tensor)
    tensor_shape_print = tf.Print(tensor_shape, [tensor_shape], message="")
    return tensor_shape_print


def print_tensor_op(tensor):
    """
    Return the value of a TensorFlow tensor for debugging purposes.

    Parameters:
        tensor: A TensorFlow tensor (of any rank) whose value needs to be inspected.

    Returns:
        A TensorFlow tensor that can be used to print the value of the input tensor.
    """

    tensor_print = tf.Print(tensor, [tensor], message="")
    return tensor_print


def int_to_bin_op(input_tensor, num_bits=4):
    """
    Convert an integer tensor to a binary tensor.

    Args:
        input_tensor: A TensorFlow tensor of integers.
        num_bits:   The number of bits to use for the binary representation.

    Returns: A TensorFlow tensor of binary values.
    """

    input_flat = tf.reshape(input_tensor, [-1])
    bit_positions = tf.range(num_bits - 1, -1, -1, dtype=tf.int32)

    input_expanded = tf.expand_dims(input_flat, 1)  # [batch_size, 1]
    positions_expanded = tf.expand_dims(bit_positions, 0)  # [1, num_bits]

    shifted = tf.bitwise.right_shift(input_expanded, positions_expanded)
    binary_tensor = tf.bitwise.bitwise_and(shifted, 1)

    return binary_tensor


def bin_to_int_op(binary_tensor):
    """
    Convert a binary tensor to an integer tensor.

    Args:
        binary_tensor: A TensorFlow tensor of binary values.

    Returns: A TensorFlow tensor of integers.

    """

    num_bits = tf.shape(binary_tensor)[1]

    powers = tf.range(num_bits-1, -1, -1, dtype=tf.int32)
    weights = tf.pow(2, powers)
    weights = tf.cast(weights, tf.float32)

    binary_float = tf.cast(binary_tensor, tf.float32)
    weighted_sum = tf.reduce_sum(binary_float * weights, axis=1)
    return tf.cast(weighted_sum, tf.int32)


def get_activation_func_op(name="relu"):
    """
    Get the activation function.

    Args:
        name: The name of the activation function.

    Returns: The activation function.
    """

    if name.lower() == 'relu':
        return tf.nn.relu
    elif name.lower() == 'tanh':
        return tf.nn.tanh
    elif name.lower() == 'lrelu':
        return lambda x: tf.nn.leaky_relu(x, alpha=0.01)
    elif name.lower() == 'gelu':
        return lambda x: x * 0.5 * (1.0 + tf.erf(x / tf.sqrt(2.0)))
    elif name.lower() == 'elu':
        return lambda x: tf.nn.elu(x)
    elif name.lower() == 'swish':
        return lambda x: x * tf.sigmoid(x)
    else:
        raise RuntimeError(".get_activation_func_op, invalid activation function name.")


def get_initializer(init_para, init_name="zero"):
    if init_name.lower() == 'zero':
        return tf.zeros_initializer
    elif init_name.lower() == 'constant':
        return tf.constant_initializer(init_para)
    elif init_name.lower() == 'xavier':
        return initializers.xavier_initializer()
    else:
        raise RuntimeError(".get_initializer, invalid initializer name.")


def get_arg_scope(weight_decay=0.0005,
                  weights_initializer=initializers.xavier_initializer()):
    with arg_scope([layers.fully_connected, layers.conv2d],
                   weights_initializer=weights_initializer,
                   weights_regularizer=regularizers.l2_regularizer(weight_decay),
                   biases_initializer=init_ops.zeros_initializer()) as arg_sc:
        return arg_sc


def get_pos_emb_op(max_len, emb_dim, seq_len, name="position_embedding_matrix"):
    pos_emb_matrix = tf.Variable(initial_value=tf.random.uniform([max_len, emb_dim], -0.1, 0.1),
                                 trainable=True,
                                 name=name)
    pos_emb = tf.nn.embedding_lookup(pos_emb_matrix,
                                     tf.range(start=0, limit=seq_len, delta=1))
    return pos_emb


def inverse_sigmoid(x, epsilon=1e-7):
    """
    Compute the inverse sigmoid (logit) function.

    Args:
        x: Input tensor with values in (0, 1)
        epsilon: Small value to prevent log(0) errors

    Returns:
        Logit values: log(x / (1 - x))
    """

    x_clipped = tf.clip_by_value(x, epsilon, 1 - epsilon)
    return tf.log(x_clipped / (1 - x_clipped))


def pertoken_swiglu(inputs,
                    hidden_expansion_factor=4,
                    scope="pertoken_swiglu",
                    small_init=False,
                    down_init_std=0.01,
                    reuse=None,
                    variables_collections=None,
                    outputs_collections=None):
    with tf.variable_scope(scope, reuse=reuse):
        # Get input shape
        input_shape = inputs.get_shape().as_list()
        if len(input_shape) == 3:
            batch_size, num_tokens, dim = input_shape
            inputs_2d = tf.reshape(inputs, [-1, dim])  # [batch_size * num_tokens, dim]
        elif len(input_shape) == 2:
            num_tokens, dim = input_shape
            inputs_2d = inputs
            batch_size = None
        else:
            raise ValueError("pertoken_swiglu: inputs must be 2D or 3D tensor")

        hidden_dim = int(dim * hidden_expansion_factor)

        # Per-token parameters for each transformation
        # For num_tokens tokens, we need num_tokens sets of parameters

        # FC_gate: [dim] -> [hidden_dim] for each token
        W_gate = tf.get_variable(name="W_gate",
                                 shape=[num_tokens, dim, hidden_dim],
                                 initializer=initializers.xavier_initializer(),
                                 collections=variables_collections)
        b_gate = tf.get_variable(name="b_gate",
                                 shape=[num_tokens, hidden_dim],
                                 initializer=init_ops.zeros_initializer(),
                                 collections=variables_collections)

        # FC_up: [dim] -> [hidden_dim] for each token
        W_up = tf.get_variable(name="W_up",
                               shape=[num_tokens, dim, hidden_dim],
                               initializer=initializers.xavier_initializer(),
                               collections=variables_collections)
        b_up = tf.get_variable(name="b_up",
                               shape=[num_tokens, hidden_dim],
                               initializer=init_ops.zeros_initializer(),
                               collections=variables_collections)

        # FC_down: [hidden_dim] -> [dim] for each token
        if small_init:
            # Small initialization for deep models (Down-Matrix Small Init from paper)
            down_initializer = tf.truncated_normal_initializer(stddev=down_init_std)
        else:
            down_initializer = initializers.xavier_initializer()

        W_down = tf.get_variable(
            name="W_down",
            shape=[num_tokens, hidden_dim, dim],
            initializer=down_initializer,
            collections=variables_collections
        )
        b_down = tf.get_variable(
            name="b_down",
            shape=[num_tokens, dim],
            initializer=init_ops.zeros_initializer(),
            collections=variables_collections
        )

        # Reshape inputs for per-token computation
        if batch_size is not None:
            # inputs_2d: [batch_size * num_tokens, dim]
            # Reshape to [batch_size, num_tokens, dim]
            inputs_reshaped = tf.reshape(inputs_2d, [-1, num_tokens, dim])
        else:
            # inputs_2d: [num_tokens, dim]
            inputs_reshaped = tf.expand_dims(inputs_2d, 0)  # [1, num_tokens, dim]

        # FC_gate: gate = Swish(W_gate @ x_t + b_gate)
        # inputs_reshaped: [batch_size, num_tokens, dim]
        # W_gate: [num_tokens, dim, hidden_dim]
        # Compute per-token matrix multiplication
        gate_output = tf.einsum('bti,tij->btj', inputs_reshaped, W_gate) + b_gate  # [batch_size, num_tokens, hidden_dim]
        gate_activated = gate_output * tf.sigmoid(gate_output)  # Swish activation

        # FC_up: up = W_up @ x_t + b_up
        up_output = tf.einsum('bti,tij->btj', inputs_reshaped, W_up) + b_up  # [batch_size, num_tokens, hidden_dim]

        # Element-wise multiplication (Hadamard product)
        gated = gate_activated * up_output  # [batch_size, num_tokens, hidden_dim]

        # FC_down: output = W_down @ gated + b_down
        output = tf.einsum('bti,tij->btj', gated, W_down) + b_down  # [batch_size, num_tokens, dim]

        # Reshape back to original input shape
        if batch_size is not None:
            if len(input_shape) == 3:
                final_output = output  # Already in correct shape
            else:
                final_output = tf.reshape(output, [-1, dim])
        else:
            final_output = tf.squeeze(output, axis=0)  # [num_tokens, dim]

        # Add to output collections
        if outputs_collections is not None:
            tf.add_to_collections(outputs_collections, final_output)

        return final_output