#-*- coding: utf-8 -*-
from collections import OrderedDict

import tensorflow as tf
from tensorflow.contrib import layers

from Ops import BasicOps
from Ops.SummaryOps import file_logger


def get_sin_pos_encoding(seq_len, emb_dim):
    """
    Generate sinusoidal positional encoding matrix.

    Args:
        seq_len (int): Length of the sequence
        emb_dim (int): Embedding dimension

    Returns:
        tf.Tensor: Positional encoding matrix with shape (seq_len, emb_dim)
    """

    pos = tf.cast(tf.range(seq_len), tf.float32)
    pos = tf.expand_dims(pos, 1)

    div_term = tf.cast(tf.range(0, emb_dim, 2), tf.float32)
    div_term = tf.exp(div_term * -(tf.log(10000.0) / emb_dim))
    div_term = tf.expand_dims(div_term, 0)

    angles = pos * div_term
    sin_vals = tf.sin(angles)
    cos_vals = tf.cos(angles)

    pos_encoding_list = []
    for i in range(emb_dim // 2):
        pos_encoding_list.append(sin_vals[:, i:i + 1])
        if 2 * i + 1 < emb_dim:
            pos_encoding_list.append(cos_vals[:, i:i + 1])
    if emb_dim % 2 == 1:
        pos_encoding_list.append(sin_vals[:, -1:])

    pos_encoding = tf.concat(pos_encoding_list, axis=1)
    return pos_encoding


def multihead_attention(queries,
                        keys,
                        query_masks=None,
                        key_masks=None,
                        atten_scope="MHA",
                        atten_num_units=None,
                        atten_num_output_units=None,
                        atten_activation_fn=None,
                        atten_num_heads=8,
                        atten_mode="base",
                        reuse=None,
                        variables_collections=None,
                        outputs_collections=None,
                        tensor_to_print=None):
    with tf.variable_scope(atten_scope, reuse=reuse):
        if atten_num_units is None or atten_num_output_units is None:
            raise ValueError("Attention.multihead_attention, please specify num_units.")
        if atten_num_units % atten_num_heads != 0:
            raise ValueError("Attention.multihead_attention, num_units must be divisible by num_heads.")

        if atten_mode == 'cos' or atten_mode == 'ln':
            atten_activation_fn = None

        # -------------------------------------- Calculate the linear projection --------------------------------------#
        Q = layers.fully_connected(queries,
                                   atten_num_units,
                                   activation_fn=atten_activation_fn,
                                   variables_collections=variables_collections,
                                   outputs_collections=outputs_collections,
                                   scope="Q")  # (B, T_q, D_h)
        K = layers.fully_connected(keys,
                                   atten_num_units,
                                   activation_fn=atten_activation_fn,
                                   variables_collections=variables_collections,
                                   outputs_collections=outputs_collections,
                                   scope="K")  # (B, T_k, D_h)
        V = layers.fully_connected(keys,
                                   atten_num_units,
                                   activation_fn=atten_activation_fn,
                                   variables_collections=variables_collections,
                                   outputs_collections=outputs_collections,
                                   scope="V")  # (B, T_k, D_h)

        # --------------------------------------- Calculate the attention matrix ---------------------------------------#
        def split_last_dimension_then_transpose(tensor, num_heads):
            t_shape = tensor.get_shape().as_list()
            tensor = tf.reshape(tensor, [-1] + t_shape[1:-1] + [num_heads, t_shape[-1] // num_heads])
            return tf.transpose(tensor, [0, 2, 1, 3])

        Q_ = split_last_dimension_then_transpose(Q, atten_num_heads) # [B, num_heads, T_q, D_h/num_heads]
        K_ = split_last_dimension_then_transpose(K, atten_num_heads) # [B, num_heads, T_k, D_h/num_heads]
        V_ = split_last_dimension_then_transpose(V, atten_num_heads) # [B, num_heads, T_k, D_h/num_heads]

        if atten_mode == 'cos':
            Q_cos = tf.nn.l2_normalize(Q_, dim=-1)
            K_cos = tf.nn.l2_normalize(K_, dim=-1)

            # Shape of outputs: [B, num_heads, T_q, T_k]
            outputs = tf.matmul(Q_cos, K_cos, transpose_b=True)
            outputs = outputs * 20
        elif atten_mode == 'ln':
            Q_ = layers.layer_norm(Q_, begin_norm_axis=-1, begin_params_axis=-1)
            K_ = layers.layer_norm(K_, begin_norm_axis=-1, begin_params_axis=-1)

            # Shape of outputs: [B, num_heads, T_q, T_k]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)
        else:
            # Shape of outputs: [B, num_heads, T_q, T_k]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

        query_len = queries.get_shape().as_list()[1]
        key_len = keys.get_shape().as_list()[1]

        # Key mask operation
        if key_masks is not None:
            key_masks = tf.tile(tf.reshape(key_masks, [-1, 1, 1, key_len]), [1, atten_num_heads, query_len, 1])
            paddings = tf.fill(tf.shape(outputs), tf.constant(-2 ** 32 + 1, dtype=tf.float32))
            outputs = tf.where(key_masks, outputs, paddings)

        # Softmax operation
        outputs = tf.nn.softmax(outputs)

        # Query mask operation
        if query_masks is not None:
            query_masks = tf.tile(tf.reshape(query_masks, [-1, 1, query_len, 1]), [1, atten_num_heads, 1, key_len])
            paddings = tf.fill(tf.shape(outputs), tf.constant(0, dtype=tf.float32))
            outputs = tf.where(query_masks, outputs, paddings)

        # Shape of att_vec / outputs: [B, num_heads, T_q, T_k]
        att_vec = outputs

        # ---------------------------------------- Calculate the final output ---------------------------------------- #
        # Shape of outputs: [B, num_heads, T_q, D_h/num_heads]
        outputs = tf.matmul(outputs, V_)

        # Restore shape
        def transpose_then_concat_last_two_dimenstion(tensor):
            tensor = tf.transpose(tensor, [0, 2, 1, 3]) # [B, T_q, num_heads, D_h/num_heads]
            t_shape = tensor.get_shape().as_list()
            num_heads, dim = t_shape[-2:]
            return tf.reshape(tensor, [-1] + t_shape[1:-2] + [num_heads * dim])

        # Shape of outputs: [B, T_q, D_h]
        outputs = transpose_then_concat_last_two_dimenstion(outputs)

        # shape of outputs: [B, T_q, D_o]
        outputs = layers.fully_connected(outputs,
                                         atten_num_output_units,
                                         activation_fn=atten_activation_fn,
                                         variables_collections=variables_collections,
                                         outputs_collections=outputs_collections,
                                         scope="MHA_Outputs")
    return outputs, att_vec


def feedforward(inputs,
                ffn_num_hidden_units=None,
                ffn_activation_fn=None,
                ffn_scope="FFN",
                ffn_use_layer_norm=False,
                reuse=None,
                variables_collections=None,
                outputs_collections=None):
    with tf.variable_scope(ffn_scope, reuse=reuse):
        outputs = layers.fully_connected(inputs,
                                         ffn_num_hidden_units,
                                         activation_fn=ffn_activation_fn,
                                         variables_collections=variables_collections,
                                         outputs_collections=outputs_collections)
        outputs = layers.fully_connected(outputs,
                                         inputs.get_shape().as_list()[-1],
                                         activation_fn=None,
                                         variables_collections=variables_collections,
                                         outputs_collections=outputs_collections)
        outputs += inputs
        if ffn_use_layer_norm:
            outputs = layers.layer_norm(outputs, begin_norm_axis=-1, begin_params_axis=-1)
    return outputs


def heter_MHSA(input_emb_dict,
               atten_scope="Heter_MHSA",
               atten_num_units=None,
               atten_num_output_units=None,
               atten_activation_fn=None,
               atten_num_heads=8,
               atten_mode="base",
               reuse=None,
               variables_collections=None,
               outputs_collections=None,
               tensor_to_print=None):
    with tf.variable_scope(atten_scope, reuse=reuse):
        if atten_num_units is None or atten_num_output_units is None:
            raise ValueError("Attention.multihead_attention, please specify num_units.")
        if atten_num_units % atten_num_heads != 0:
            raise ValueError("Attention.multihead_attention, num_units must be divisible by num_heads.")

        if atten_mode == 'cos' or atten_mode == 'ln':
            atten_activation_fn = None

        # -------------------------------------- Calculate the linear projection --------------------------------------#
        input_emb_name_list = input_emb_dict.keys()
        specific_Q_dict = OrderedDict()
        specific_K_dict = OrderedDict()
        specific_V_dict = OrderedDict()
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            input_emb = input_emb_dict[input_emb_name]
            specfic_Q = layers.fully_connected(input_emb,
                                               atten_num_units,
                                               activation_fn=atten_activation_fn,
                                               variables_collections=variables_collections,
                                               outputs_collections=outputs_collections,
                                               scope="Q_" + input_emb_name)
            specfic_K = layers.fully_connected(input_emb,
                                               atten_num_units,
                                               activation_fn=atten_activation_fn,
                                               variables_collections=variables_collections,
                                               outputs_collections=outputs_collections,
                                               scope="K_" + input_emb_name)
            specfic_V = layers.fully_connected(input_emb,
                                               atten_num_units,
                                               activation_fn=atten_activation_fn,
                                               variables_collections=variables_collections,
                                               outputs_collections=outputs_collections,
                                               scope="V_" + input_emb_name)
            specific_Q_dict[input_emb_name] = tf.expand_dims(specfic_Q, axis=1)
            specific_K_dict[input_emb_name] = tf.expand_dims(specfic_K, axis=1)
            specific_V_dict[input_emb_name] = tf.expand_dims(specfic_V, axis=1)

        specific_Q_list = []
        specific_K_list = []
        specific_V_list = []
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            specific_Q_list.append(specific_Q_dict[input_emb_name])
            specific_K_list.append(specific_K_dict[input_emb_name])
            specific_V_list.append(specific_V_dict[input_emb_name])
        Q = tf.concat(specific_Q_list, axis=1)
        K = tf.concat(specific_K_list, axis=1)
        V = tf.concat(specific_V_list, axis=1)

        # --------------------------------------- Calculate the attention matrix ---------------------------------------#
        def split_last_dimension_then_transpose(tensor, num_heads):
            t_shape = tensor.get_shape().as_list()
            tensor = tf.reshape(tensor, [-1] + t_shape[1:-1] + [num_heads, t_shape[-1] // num_heads])
            return tf.transpose(tensor, [0, 2, 1, 3])

        Q_ = split_last_dimension_then_transpose(Q, atten_num_heads) # [B, num_heads, T, D_h/num_heads]
        K_ = split_last_dimension_then_transpose(K, atten_num_heads) # [B, num_heads, T, D_h/num_heads]
        V_ = split_last_dimension_then_transpose(V, atten_num_heads) # [B, num_heads, T, D_h/num_heads]

        if atten_mode == 'cos':
            Q_cos = tf.nn.l2_normalize(Q_, dim=-1)
            K_cos = tf.nn.l2_normalize(K_, dim=-1)

            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_cos, K_cos, transpose_b=True)
            outputs = outputs * 20
        elif atten_mode == 'ln':
            Q_ = layers.layer_norm(Q_, begin_norm_axis=-1, begin_params_axis=-1)
            K_ = layers.layer_norm(K_, begin_norm_axis=-1, begin_params_axis=-1)

            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)
        else:
            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

        # Softmax operation
        outputs = tf.nn.softmax(outputs)

        # ---------------------------------------- Calculate the final output ---------------------------------------- #
        # Shape of outputs: [B, num_heads, T, D_h/num_heads]
        outputs = tf.matmul(outputs, V_)

        # Restore shape
        def transpose_then_concat_last_two_dimenstion(tensor):
            tensor = tf.transpose(tensor, [0, 2, 1, 3]) # [B, T, num_heads, D_h/num_heads]
            t_shape = tensor.get_shape().as_list()
            num_heads, dim = t_shape[-2:]
            return tf.reshape(tensor, [-1] + t_shape[1:-2] + [num_heads * dim])

        # Shape of outputs: [B, T, D_h]
        outputs = transpose_then_concat_last_two_dimenstion(outputs)

        # ------------------------------------- Specific V_out linear projection ------------------------------------- #
        output_emb_dict = OrderedDict()
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]

            # Shape of: [B, D_o]
            output_emb_dict[input_emb_name] = layers.fully_connected(outputs[:, idx, :],
                                                                     atten_num_output_units,
                                                                     activation_fn=atten_activation_fn,
                                                                     variables_collections=variables_collections,
                                                                     outputs_collections=outputs_collections,
                                                                     scope="Heter_MHSA_Out_Layer_{}".format(input_emb_name))
    return output_emb_dict


def gate_nu(inputs,
            num_units_list=None,
            activation_fn=None,
            output_unit=None,
            scope="Gate_NU",
            variables_collections=None,
            outputs_collections=None):
    """
    Gate_NU implementation. https://arxiv.org/abs/2302.01115
    """

    if num_units_list is None:
        num_units_list = [256, 128]
    if output_unit is None:
        output_unit = 1

    gate_net = inputs
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE) as gate_vs:
        for layer_id, num_units in enumerate(num_units_list):
            gate_net = layers.fully_connected(gate_net,
                                              num_units,
                                              activation_fn=activation_fn,
                                              scope="Hidden_Layer_{}".format(layer_id),
                                              variables_collections=variables_collections,
                                              outputs_collections=outputs_collections)

        gate_net = layers.fully_connected(gate_net,
                                          output_unit,
                                          activation_fn=tf.nn.sigmoid,
                                          scope="Output_Layer",
                                          variables_collections=variables_collections,
                                          outputs_collections=outputs_collections)
        gate_net = gate_net * 2
        return gate_net


def hiformer_gated_MHSA(input_emb_dict,
                        atten_scope="Hiformer_Gated_MHSA",
                        atten_num_units=None,
                        atten_num_output_units=None,
                        atten_low_rank_units_list=None,  # [Q_low_rank_units, K_low_rank_units, V_low_rank_units]
                        atten_activation_fn=None,
                        atten_num_heads=8,
                        atten_mode="base",
                        gate_nu_num_units_list=None,
                        reuse=None,
                        variables_collections=None,
                        outputs_collections=None,
                        tensor_to_print=None):
    with tf.variable_scope(atten_scope, reuse=reuse):
        if atten_num_units is None or atten_num_output_units is None:
            raise ValueError("Attention.multihead_attention, please specify num_units.")
        if atten_num_units % atten_num_heads != 0:
            raise ValueError("Attention.multihead_attention, num_units must be divisible by num_heads.")

        if atten_mode == 'cos' or atten_mode == 'ln':
            atten_activation_fn = None

        # -------------------------------------- Compute the composite projection --------------------------------------#
        input_emb_name_list = input_emb_dict.keys()
        input_emb_list = []
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            input_emb_list.append(input_emb_dict[input_emb_name])
        all_input_emb = tf.concat(input_emb_list, axis=-1) # [B, T*D_in]

        if atten_low_rank_units_list is None:
            Q = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="Q")  # (B, T*D_h)
            Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]

            K = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="K")  # (B, T*D_h)
            K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]

            V = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="V")  # (B, T*D_h)
            V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
        else:
            if len(atten_low_rank_units_list) != 3:
                raise ValueError("Attention.hiformer_MHSA, atten_low_rank_units_list must be a list of 3 elements.")

            Q_low_rank_units, K_low_rank_units, V_low_rank_units = atten_low_rank_units_list

            if Q_low_rank_units != -1:
                Q = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * Q_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q_Lowrank_1")  # (B, D_low)
                Q = layers.fully_connected(Q,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q_Lowrank_2")  # (B, T*D_h)
                Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                Q = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q")  # (B, T*D_h)
                Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

            if K_low_rank_units != -1:
                K = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * K_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K_Lowrank_1")  # (B, D_low)
                K = layers.fully_connected(K,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K_Lowrank_2")  # (B, T*D_h)
                K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                K = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K")  # (B, T*D_h)
                K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

            if V_low_rank_units != -1:
                V = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * V_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V_Lowrank_1")  # (B, D_low)
                V = layers.fully_connected(V,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V_Lowrank_2")  # (B, T*D_h)
                V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                V = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V")  # (B, T*D_h)
                V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

        # --------------------------------------- Calculate the attention matrix ---------------------------------------#
        def split_last_dimension_then_transpose(tensor, num_heads):
            t_shape = tensor.get_shape().as_list()
            tensor = tf.reshape(tensor, [-1] + t_shape[1:-1] + [num_heads, t_shape[-1] // num_heads])
            return tf.transpose(tensor, [0, 2, 1, 3])

        Q_ = split_last_dimension_then_transpose(Q, atten_num_heads) # [B, num_heads, T, D_h/num_heads]
        K_ = split_last_dimension_then_transpose(K, atten_num_heads) # [B, num_heads, T, D_h/num_heads]
        V_ = split_last_dimension_then_transpose(V, atten_num_heads) # [B, num_heads, T, D_h/num_heads]

        if atten_mode == 'cos':
            Q_cos = tf.nn.l2_normalize(Q_, dim=-1)
            K_cos = tf.nn.l2_normalize(K_, dim=-1)

            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_cos, K_cos, transpose_b=True)
            outputs = outputs * 20
        elif atten_mode == 'ln':
            Q_ = layers.layer_norm(Q_, begin_norm_axis=-1, begin_params_axis=-1)
            K_ = layers.layer_norm(K_, begin_norm_axis=-1, begin_params_axis=-1)

            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)
        else:
            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

        # Softmax operation
        outputs = tf.nn.softmax(outputs)

        # logging
        att = outputs  # [B, num_heads, T, T]
        att_mean_all = tf.reduce_mean(att, axis=[0, 1])  # [T, T]
        att_img = tf.reshape(att_mean_all, [1, tf.shape(att)[2], tf.shape(att)[3], 1])  # [1,T,T,1]
        tf.summary.image("atten/hiformer_atten_mat", att_img, max_outputs=1)

        # ---------------------------------------- Calculate the final output ---------------------------------------- #
        # Shape of outputs: [B, num_heads, T, D_h/num_heads]
        outputs = tf.matmul(outputs, V_)

        # Restore shape
        def transpose_then_concat_last_two_dimenstion(tensor):
            tensor = tf.transpose(tensor, [0, 2, 1, 3]) # [B, T, num_heads, D_h/num_heads]
            t_shape = tensor.get_shape().as_list()
            num_heads, dim = t_shape[-2:]
            return tf.reshape(tensor, [-1] + t_shape[1:-2] + [num_heads * dim])

        # Shape of outputs: [B, T, D_h]
        outputs = transpose_then_concat_last_two_dimenstion(outputs)

        # ------------------------------------ Compute V_out composite projection ------------------------------------ #
        outputs = tf.reshape(outputs, [-1, len(input_emb_name_list) * atten_num_units]) # [B, T*D_h]
        # Gated V_out
        gate_net = gate_nu(inputs=all_input_emb,
                           num_units_list=gate_nu_num_units_list,
                           activation_fn=atten_activation_fn,
                           output_unit=len(input_emb_name_list) * atten_num_units,
                           variables_collections=variables_collections,
                           outputs_collections=outputs_collections)
        outputs = outputs * gate_net

        # logging
        with tf.name_scope("Metrics_Scalar"):
            tf.summary.scalar(name='scalar/hiformer_gate_score', tensor=tf.reduce_mean(gate_net))

        outputs = layers.fully_connected(outputs,
                                         len(input_emb_name_list) * atten_num_output_units,
                                         activation_fn=atten_activation_fn,
                                         variables_collections=variables_collections,
                                         outputs_collections=outputs_collections,
                                         scope="V_Out_Layer") # (B, T*D_o)
        outputs = tf.reshape(outputs, [-1, len(input_emb_name_list), atten_num_output_units]) # [B, T, D_o]

        output_emb_dict = OrderedDict()
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            output_emb_dict[input_emb_name] = outputs[:, idx, :]
    return output_emb_dict


def hiformer_MHSA(input_emb_dict,
                  atten_scope="Hiformer_MHSA",
                  atten_num_units=None,
                  atten_num_output_units=None,
                  atten_low_rank_units_list=None, # [Q_low_rank_units, K_low_rank_units, V_low_rank_units]
                  atten_activation_fn=None,
                  atten_num_heads=8,
                  atten_mode="base",
                  reuse=None,
                  variables_collections=None,
                  outputs_collections=None,
                  tensor_to_print=None):
    with tf.variable_scope(atten_scope, reuse=reuse):
        if atten_num_units is None or atten_num_output_units is None:
            raise ValueError("Attention.hiformer_MHSA, please specify num_units.")
        if atten_num_units % atten_num_heads != 0:
            raise ValueError("Attention.hiformer_MHSA, num_units must be divisible by num_heads.")

        if atten_mode == 'cos' or atten_mode == 'ln':
            atten_activation_fn = None

        # -------------------------------------- Compute the composite projection --------------------------------------#
        input_emb_name_list = input_emb_dict.keys()
        input_emb_list = []
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            input_emb_list.append(input_emb_dict[input_emb_name])
        all_input_emb = tf.concat(input_emb_list, axis=-1) # [B, T*D_in]

        if atten_low_rank_units_list is None:
            Q = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="Q")  # (B, T*D_h)
            Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]

            K = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="K")  # (B, T*D_h)
            K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]

            V = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="V")  # (B, T*D_h)
            V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
        else:
            if len(atten_low_rank_units_list) != 3:
                raise ValueError("Attention.hiformer_MHSA, atten_low_rank_units_list must be a list of 3 elements.")

            Q_low_rank_units, K_low_rank_units, V_low_rank_units = atten_low_rank_units_list

            if Q_low_rank_units != -1:
                Q = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * Q_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q_Lowrank_1")  # (B, D_low)
                Q = layers.fully_connected(Q,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q_Lowrank_2")  # (B, T*D_h)
                Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                Q = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q")  # (B, T*D_h)
                Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

            if K_low_rank_units != -1:
                K = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * K_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K_Lowrank_1")  # (B, D_low)
                K = layers.fully_connected(K,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K_Lowrank_2")  # (B, T*D_h)
                K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                K = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K")  # (B, T*D_h)
                K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

            if V_low_rank_units != -1:
                V = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * V_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V_Lowrank_1")  # (B, D_low)
                V = layers.fully_connected(V,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V_Lowrank_2")  # (B, T*D_h)
                V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                V = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V")  # (B, T*D_h)
                V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

        # --------------------------------------- Calculate the attention matrix ---------------------------------------#
        def split_last_dimension_then_transpose(tensor, num_heads):
            t_shape = tensor.get_shape().as_list()
            tensor = tf.reshape(tensor, [-1] + t_shape[1:-1] + [num_heads, t_shape[-1] // num_heads])
            return tf.transpose(tensor, [0, 2, 1, 3])

        Q_ = split_last_dimension_then_transpose(Q, atten_num_heads) # [B, num_heads, T, D_h/num_heads]
        K_ = split_last_dimension_then_transpose(K, atten_num_heads) # [B, num_heads, T, D_h/num_heads]
        V_ = split_last_dimension_then_transpose(V, atten_num_heads) # [B, num_heads, T, D_h/num_heads]

        if atten_mode == 'cos':
            Q_cos = tf.nn.l2_normalize(Q_, dim=-1)
            K_cos = tf.nn.l2_normalize(K_, dim=-1)

            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_cos, K_cos, transpose_b=True)
            outputs = outputs * 20
        elif atten_mode == 'ln':
            Q_ = layers.layer_norm(Q_, begin_norm_axis=-1, begin_params_axis=-1)
            K_ = layers.layer_norm(K_, begin_norm_axis=-1, begin_params_axis=-1)

            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)
        else:
            # Shape of outputs: [B, num_heads, T, T]
            outputs = tf.matmul(Q_, K_, transpose_b=True)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

        # Softmax operation
        outputs = tf.nn.softmax(outputs)

        # logging
        att = outputs  # [B, num_heads, T, T]
        att_mean_all = tf.reduce_mean(att, axis=[0, 1])  # [T, T]
        att_img = tf.reshape(att_mean_all, [1, tf.shape(att)[2], tf.shape(att)[3], 1])  # [1,T,T,1]
        tf.summary.image("atten/hiformer_atten_mat", att_img, max_outputs=1)

        # ---------------------------------------- Calculate the final output ---------------------------------------- #
        # Shape of outputs: [B, num_heads, T, D_h/num_heads]
        outputs = tf.matmul(outputs, V_)

        # Restore shape
        def transpose_then_concat_last_two_dimenstion(tensor):
            tensor = tf.transpose(tensor, [0, 2, 1, 3]) # [B, T, num_heads, D_h/num_heads]
            t_shape = tensor.get_shape().as_list()
            num_heads, dim = t_shape[-2:]
            return tf.reshape(tensor, [-1] + t_shape[1:-2] + [num_heads * dim])

        # Shape of outputs: [B, T, D_h]
        outputs = transpose_then_concat_last_two_dimenstion(outputs)

        # ------------------------------------ Compute V_out composite projection ------------------------------------ #
        outputs = tf.reshape(outputs, [-1, len(input_emb_name_list) * atten_num_units]) # [B, T*D_h]
        outputs = layers.fully_connected(outputs,
                                         len(input_emb_name_list) * atten_num_output_units,
                                         activation_fn=atten_activation_fn,
                                         variables_collections=variables_collections,
                                         outputs_collections=outputs_collections,
                                         scope="V_Out_Layer") # (B, T*D_o)
        outputs = tf.reshape(outputs, [-1, len(input_emb_name_list), atten_num_output_units]) # [B, T, D_o]

        output_emb_dict = OrderedDict()
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            output_emb_dict[input_emb_name] = outputs[:, idx, :]
    return output_emb_dict


def fully_head_hiformer_MHSA(input_emb_dict,
                             atten_scope="Fully_Head_Hiformer_MHSA",
                             atten_num_output_units=None,
                             atten_low_rank_units_list=None,  # [Q_low_rank_units, K_low_rank_units, V_low_rank_units]
                             atten_activation_fn=None,
                             atten_mode='sigmoid',
                             reuse=None,
                             variables_collections=None,
                             outputs_collections=None,
                             tensor_to_print=None):
    with tf.variable_scope(atten_scope, reuse=reuse):
        atten_num_units = input_emb_dict.values()[0].get_shape().as_list()[-1]
        if atten_num_output_units is None:
            raise ValueError("Attention.fully_head_hiformer, please specify atten_num_output_units.")

        # -------------------------------------- Compute the composite projection --------------------------------------#
        input_emb_name_list = input_emb_dict.keys()
        input_emb_list = []
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            input_emb_list.append(input_emb_dict[input_emb_name])
        all_input_emb = tf.concat(input_emb_list, axis=-1) # [B, T*D_in]

        if atten_low_rank_units_list is None:
            Q = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="Q")  # (B, T*D_h)
            Q = Q + all_input_emb
            Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]

            K = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="K")  # (B, T*D_h)
            K = K + all_input_emb
            K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]

            V = layers.fully_connected(all_input_emb,
                                       len(input_emb_name_list) * atten_num_units,
                                       activation_fn=atten_activation_fn,
                                       variables_collections=variables_collections,
                                       outputs_collections=outputs_collections,
                                       scope="V")  # (B, T*D_h)
            V = V + all_input_emb
            V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
        else:
            if len(atten_low_rank_units_list) != 3:
                raise ValueError("Attention.fully_head_hiformer_MHSA, atten_low_rank_units_list must be a list of 3 elements.")

            Q_low_rank_units, K_low_rank_units, V_low_rank_units = atten_low_rank_units_list

            if Q_low_rank_units != -1:
                Q = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * Q_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q_Lowrank_1")  # (B, D_low)
                Q = layers.fully_connected(Q,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q_Lowrank_2")  # (B, T*D_h)
                Q = Q + all_input_emb
                Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                Q = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="Q")  # (B, T*D_h)
                Q = Q + all_input_emb
                Q = tf.reshape(Q, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

            if K_low_rank_units != -1:
                K = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * K_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K_Lowrank_1")  # (B, D_low)
                K = layers.fully_connected(K,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K_Lowrank_2")  # (B, T*D_h)
                K = K + all_input_emb
                K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                K = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="K")  # (B, T*D_h)
                K = K + all_input_emb
                K = tf.reshape(K, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

            if V_low_rank_units != -1:
                V = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * V_low_rank_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V_Lowrank_1")  # (B, D_low)
                V = layers.fully_connected(V,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V_Lowrank_2")  # (B, T*D_h)
                V = V + all_input_emb
                V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units]) # [B, T, D_h]
            else:
                V = layers.fully_connected(all_input_emb,
                                           len(input_emb_name_list) * atten_num_units,
                                           activation_fn=atten_activation_fn,
                                           variables_collections=variables_collections,
                                           outputs_collections=outputs_collections,
                                           scope="V")  # (B, T*D_h)
                V = V + all_input_emb
                V = tf.reshape(V, [-1, len(input_emb_name_list), atten_num_units])  # [B, T, D_h]

        # --------------------------------------- Calculate the attention score ---------------------------------------#
        if atten_mode == 'swiGLU':
            Q = tf.nn.sigmoid(Q) * Q

        scores = tf.einsum('btd,bsd->btsd', Q, K)

        if atten_mode == 'sigmoid':
            scores = tf.nn.sigmoid(scores)

        # logging
        file_logger.info("scores.shape = {}".format(scores.get_shape().as_list()))

        # ---------------------------------------- Calculate the final output ---------------------------------------- #
        outputs = tf.einsum('btsd,bsd->btd', scores, V)

        # ------------------------------------ Compute V_out composite projection ------------------------------------ #
        outputs = tf.reshape(outputs, [-1, len(input_emb_name_list) * atten_num_units]) # [B, T*D_h]
        outputs = layers.fully_connected(outputs,
                                         len(input_emb_name_list) * atten_num_output_units,
                                         activation_fn=atten_activation_fn,
                                         variables_collections=variables_collections,
                                         outputs_collections=outputs_collections,
                                         scope="V_Out_Layer") # (B, T*D_o)
        outputs = tf.reshape(outputs, [-1, len(input_emb_name_list), atten_num_output_units]) # [B, T, D_o]

        output_emb_dict = OrderedDict()
        for idx in range(len(input_emb_name_list)):
            input_emb_name = input_emb_name_list[idx]
            output_emb_dict[input_emb_name] = outputs[:, idx, :]
    return output_emb_dict