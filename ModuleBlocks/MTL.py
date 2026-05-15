#-*- coding: utf-8 -*-

import tensorflow as tf
from tensorflow.contrib import layers


def mmoe_mlp(inputs,
             num_tasks=2,
             num_experts=2,
             expert_num_units_list=None,
             expert_activation_fn=None,
             expert_scope="MMOE_MLP_Expert",
             gate_num_units_list=None,
             gate_activation_fn=None,
             gate_scope="MMOE_MLP_Gate",
             variables_collections=None,
             outputs_collections=None,
             is_training=False,
             tensor_to_print=None):
    """
    MMOE (Multi-gate Mixture-of-Experts) MLP implementation.
    """

    if expert_num_units_list is None:
        expert_num_units_list = [128, 64]
    if gate_num_units_list is None:
        gate_num_units_list = []

    mmoe_outputs = []
    gate_weights_list = []

    # ---------------------------------------------- Build the Experts ---------------------------------------------- #
    experts_outputs = []
    with tf.variable_scope(expert_scope, reuse=tf.AUTO_REUSE) as expert_vs:
        for i in range(num_experts):
            expert_net = inputs
            for layer_id, num_units in enumerate(expert_num_units_list):
                expert_net = layers.fully_connected(expert_net,
                                                    num_units,
                                                    activation_fn=expert_activation_fn,
                                                    scope="Expert_{}_Hidden_Layer_{}".format(i, layer_id),
                                                    variables_collections=variables_collections,
                                                    outputs_collections=outputs_collections)
                expert_net = tf.layers.dropout(expert_net,
                                               rate=0.2,
                                               training=is_training,
                                               name="Expert_{}_Dropout_{}".format(i, layer_id))
            experts_outputs.append(expert_net)

    # Shape of [B, num_experts, D_o]
    experts_concat = tf.stack(experts_outputs, axis=1)

    # ------------------------------------------ Build the Gates & Outputs ------------------------------------------ #
    with tf.variable_scope(gate_scope, reuse=tf.AUTO_REUSE) as gate_vs:
        for task_id in range(num_tasks):
            gate_net = inputs
            for layer_id, num_units in enumerate(gate_num_units_list):
                gate_net = layers.fully_connected(gate_net,
                                                  num_units,
                                                  activation_fn=gate_activation_fn,
                                                  scope="Gate_{}_Hidden_Layer_{}".format(task_id, layer_id),
                                                  variables_collections=variables_collections,
                                                  outputs_collections=outputs_collections)
                gate_net = tf.layers.dropout(gate_net,
                                             rate=0.2,
                                             training=is_training,
                                             name="Gate_{}_Dropout_{}".format(task_id, layer_id))

            # Shape of [B, num_experts]
            gate_logits = layers.fully_connected(gate_net,
                                                 num_experts,
                                                 activation_fn=None,
                                                 scope="Gate_{}_Logits_Layer".format(task_id),
                                                 variables_collections=variables_collections,
                                                 outputs_collections=outputs_collections)

            # Softmax over experts
            gate_weights = tf.nn.softmax(gate_logits, axis=1)  # shape of [B, num_experts]

            # logging
            gate_weights_list.append(gate_weights)

            gate_weights = tf.expand_dims(gate_weights, axis=-1)  # shape of [B, num_experts, 1]

            # Shape of [B, D_o]
            weighted_output = tf.reduce_sum(experts_concat * gate_weights, axis=1)
            mmoe_outputs.append(weighted_output)

    return mmoe_outputs, gate_weights_list