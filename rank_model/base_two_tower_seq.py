from collections import OrderedDict

import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns
import utils.checkpoint_utils_v2 as checkpoint_utils
from model_ops import ops as base_ops
from model_ops.tflog import tflogger as logging
from rank_model.base_two_tower_adfeat import BaseTwoTowerAdfeat


class BaseTwoTowerSeq(BaseTwoTowerAdfeat):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(BaseTwoTowerSeq, self).__init__(model_config,
                                              training_config,
                                              fg,
                                              mc,
                                              name)
        # add seqs
        self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns', 'opt_seq_length']
        self.seq_column_blocks = ['opt_seq']

        self.main_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'opt_seq']
        self.bias_column_blocks = ['user_columns', 'query_columns', 'ui_columns']

        self.sequence_layer_dict = OrderedDict()
        self.sequence_context_layer_dict = OrderedDict()

        self.sequence_length_dict = {}
        self.sequence_context_length_dict = {}

    def embedding_layer(self):
        super(BaseTwoTowerSeq, self).embedding_layer()
        with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.embedding_partitino_size),
                               reuse=tf.AUTO_REUSE) as scope:
            for block_name in self.seq_column_blocks:
                if (not self.mc.seq_has_block(block_name) or
                        len(self.mc.get_seq_column_names_by_block_name(block_name)) == 0):
                    logging.warn('[Fetch embedding, seq mc conf] does not has block : {}'.format(block_name))
                    continue

                seq_len = self.fg.get_seq_len_by_block_name(block_name)
                column_names = self.mc.get_seq_column_names_by_block_name(block_name)
                max_len = self.fg.get_seq_len_by_block_name(block_name)
                if self.training_config.orc_reader:
                    seq_features = {}
                    for key, value in self.features.items():
                        for column in column_names:
                            if key == block_name + "_" + column:
                                seq_features[key[len(block_name) + 1:]] = value
                                logging.info("============={} value shape {}=============".format(key, value.get_shape().as_list()))
                    print "=============fg_seq_features==========", seq_features
                    fg_seq_columns = self.fg.seq_feature_columns_from_column_names_by_block_name(column_names,
                                                                                                 block_name)
                    print "=============fg_seq_columns_origin==========", fg_seq_columns
                    sequence_layer = _input_from_feature_columns(
                        seq_features,
                        fg_seq_columns,
                        weight_collections=None,
                        trainable=True,
                        scope=scope,
                        output_rank=3,
                        default_name='seq_input_from_feature_columns')
                    seq_real_length_name = '{}_length'.format(block_name)
                    seq_real_length = self.layer_dict[seq_real_length_name]
                    seq_real_length = tf.minimum(seq_real_length, max_len)
                    sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)
                    sequence_stack = tf.reshape(sequence_layer, [-1, max_len, sequence_layer.get_shape()[-1].value])

                else:
                    sequence_layer = layers.input_from_feature_columns(
                        self.fg.sequence_features(self.features, column_names, max_len, block_name),
                        self.fg.seq_feature_columns_from_column_names_by_block_name(column_names, block_name),
                        scope=scope)
                    seq_real_length_name = '{}_length'.format(block_name)
                    seq_real_length = self.layer_dict[seq_real_length_name]
                    seq_real_length = tf.minimum(seq_real_length, max_len)
                    sequence_mask = tf.sequence_mask(tf.reshape(seq_real_length, [-1]), max_len)
                    sequence = tf.split(sequence_layer, max_len, axis=0)
                    sequence_stack = tf.stack(values=sequence, axis=1)

                item_feat_name = '_item_id'
                seller_feat_name = '_seller_id'
                if block_name in ('opt_seq', 'client_seq', 'pvexpose_seq', 'longtermclick_seq', 'longpay_seq',
                                  'longterm_userclick_hy_part1_seq', 'longterm_userclick_hy_part2_seq'):
                    item_feat_name = '_item_id_d'
                    seller_feat_name = '_item_seller_id_d'
                if block_name == 'vst_shop_seq':
                    item_feat_name = '_seller_id'
                    seller_feat_name = '_seller_id'
                if block_name != 'pay_uid_seq':
                    if self.training_config.orc_reader:
                        logging.info('using not equal 0 mask in seq')
                        self.item_ids_dense = tf.sparse_tensor_to_dense(self.features[block_name + item_feat_name],
                                                                        default_value="0")
                        self.seller_ids_dense = tf.sparse_tensor_to_dense(
                            self.features[block_name + seller_feat_name],
                            default_value="0")
                    else:
                        logging.info('using not equal 0 mask in seq')
                        self.item_ids_dense = self.fg.item_id_features(self.features, block_name, item_feat_name[1:],
                                                                       length=max_len)
                        self.seller_ids_dense = self.fg.item_id_features(self.features, block_name,
                                                                         seller_feat_name[1:],
                                                                         length=max_len)
                    sequence_mask = tf.logical_not(
                        tf.logical_or(tf.equal(self.item_ids_dense, "0"), tf.equal(self.seller_ids_dense, "0")))

                sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
                sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                     sequence_2d, tf.zeros_like(sequence_2d)),
                                            tf.shape(sequence_stack))
                self.sequence_layer_dict[block_name] = sequence_stack
                self.sequence_length_dict[block_name] = seq_real_length
                seq_context_block_name = '{}__context'.format(block_name)
                if (not self.mc.seq_context_has_block(seq_context_block_name) or
                        len(self.mc.get_seq_context_column_names_by_block_name(seq_context_block_name)) == 0):
                    logging.warn(
                        '[Fetch embedding, seq mc conf] does not has block : {}'.format(seq_context_block_name))
                    continue
                context_column_names = self.mc.get_seq_context_column_names_by_block_name(seq_context_block_name)
                if self.training_config.orc_reader:
                    seq_features = {}
                    for key, value in self.features.items():
                        for column in context_column_names:
                            if key == block_name + "_" + column:
                                seq_features[key[len(block_name) + 1:]] = value
                    fg_seq_columns = self.fg.seq_feature_columns_from_column_names_by_block_name(context_column_names,
                                                                                                 block_name)

                    sequence_context_layer = _input_from_feature_columns(
                        seq_features,
                        fg_seq_columns,
                        weight_collections=None,
                        trainable=True,
                        scope=scope,
                        output_rank=3,
                        default_name='seq_input_from_feature_columns')
                    sequence_context_stack = tf.reshape(sequence_context_layer,
                                                        [-1, max_len, sequence_context_layer.get_shape()[-1].value])
                else:
                    sequence_context_layer = layers.input_from_feature_columns(
                        self.fg.sequence_features(self.features, context_column_names, max_len, block_name),
                        self.fg.seq_feature_columns_from_column_names_by_block_name(context_column_names, block_name),
                        scope=scope)
                    sequence_context = tf.split(sequence_context_layer, max_len, axis=0)
                    sequence_context_stack = tf.stack(values=sequence_context, axis=1)

                sequence_context_2d = tf.reshape(sequence_context_stack, [-1, tf.shape(sequence_context_stack)[2]])
                sequence_context_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                             sequence_context_2d, tf.zeros_like(sequence_context_2d)),
                                                    tf.shape(sequence_context_stack))
                self.sequence_context_layer_dict[seq_context_block_name] = sequence_context_stack
                self.sequence_context_length_dict[seq_context_block_name] = seq_real_length

        if self.config.embedding_checkpoint_dir is not None:
            with tf.name_scope(name="Partially_recovery"):
                logging.info('Init ckpt from seq_input_from_feature_columns/ to seq_input_from_feature_columns/')
                checkpoint_utils.init_from_checkpoint(self.config.embedding_checkpoint_dir,
                                                      {
                                                          "seq_input_from_feature_columns/": "seq_input_from_feature_columns/"},
                                                      restore_versions=self.training_config.restore_versions)

    def summary_op(self):
        super(BaseTwoTowerSeq, self).summary_op()
        with tf.name_scope('{}_Sequence_Embedding_Summary'.format(self.name)):
            for block_name, layer in self.sequence_layer_dict.items():
                if not self.mc.seq_has_block(block_name):
                    continue
                base_ops.add_seq_embed_layer_norm(tf.reshape(layer, [-1, tf.shape(layer)[2]]),
                                                  self.fg.seq_feature_columns_from_column_names_by_block_name(
                                                      self.mc.get_seq_column_names_by_block_name(block_name),
                                                      block_name),
                                                  self.sequence_length_dict[block_name])
                logging.info('seq embedding block_name: {} and columns: {}'.format(block_name,
                                                                                   self.mc.get_seq_column_names_by_block_name(
                                                                                       block_name)))
        with tf.name_scope('{}_Sequence_Context_Embedding_Summary'.format(self.name)):
            for block_name, layer in self.sequence_context_layer_dict.items():
                if not self.mc.seq_context_has_block(block_name):
                    continue
                base_ops.add_seq_embed_layer_norm(tf.reshape(layer, [-1, tf.shape(layer)[2]]),
                                                  self.fg.seq_feature_columns_from_column_names_by_block_name(
                                                      self.mc.get_seq_context_column_names_by_block_name(block_name),
                                                      block_name.replace('__context', '')),
                                                  self.sequence_context_length_dict[block_name])
                logging.info('seq ctx embedding block_name: {} and columns: {}'.format(block_name,
                                                                                       self.mc.get_seq_context_column_names_by_block_name(
                                                                                           block_name)))

    def sequence_layer(self):
        for block_name in self.seq_column_blocks:
            if not self.sequence_layer_dict.has_key(block_name):
                logging.warn('[Sequence layer] does not has block : {}'.format(block_name))
                continue
            sequence_layer = self.sequence_layer_dict[block_name]
            if self.config.seq_pooling == "mean":
                self.layer_dict[block_name] = tf.reduce_mean(sequence_layer, axis=1)  # (B, d)
            elif self.config.seq_pooling == "max":
                self.layer_dict[block_name] = tf.reduce_max(sequence_layer, axis=1)  # (B, d)
            elif self.config.seq_pooling == "sum":
                self.layer_dict[block_name] = tf.reduce_sum(sequence_layer, axis=1)  # (B, d)
            elif self.config.seq_pooling == "mix":
                seq_mean = tf.reduce_mean(sequence_layer, axis=1)
                seq_max = tf.reduce_max(sequence_layer, axis=1)
                self.layer_dict[block_name] = tf.concat(values=[seq_mean, seq_max], axis=1)
            else:
                self.layer_dict[block_name] = tf.reduce_mean(sequence_layer, axis=1)  # (B, d)

    def build_model(self):
        self.embedding_layer()
        self.sequence_layer()
        self.dnn_layer()
        self.logits_layer()
