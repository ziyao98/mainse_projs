import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.contrib.framework.python.ops import variables as contrib_variables
from tensorflow.python.ops import nn_ops
from tensorflow.python.ops import variable_scope
from tensorflow.contrib.layers.python.layers.feature_column_ops import _input_from_feature_columns


from model_ops import ops as base_ops, metrics, ngram_ops
from model_ops import utils
from model_ops.tflog import tflogger as logging
from rank_model.base_stacking_yyz import BaseStackingY
from model_ops import fc
from tensorflow.contrib.layers.python.layers import initializers

class BaseStackingVbSeq(BaseStackingY):
    def __init__(self,
                 model_config,
                 training_config,
                 fg,
                 mc,
                 name="CTR"):
        super(BaseStackingVbSeq, self).__init__(model_config,
                                           training_config,
                                           fg,
                                           mc,
                                           name)
        self.column_blocks = ['user_id_columns', 'user_stat_columns', 'user_qc_columns', 'query_id_columns',
                              'query_stat_columns', 'item_id_columns', 'item_stat_columns',
                              'item_ppl_columns', 'score_columns', 'offline_page_seq', 'offline_page_seq_length']
        self.main_column_blocks = ['user_id_columns', 'user_stat_columns', 'user_qc_columns', 'query_id_columns',
                                   'query_stat_columns', 'item_id_columns', 'item_stat_columns', 'item_ppl_columns',
                                   'score_columns', 'offline_page_seq']
        self.bias_column_blocks = ['user_id_columns', 'user_stat_columns', 'user_qc_columns', 'query_id_columns',
                                   'query_stat_columns', 'offline_page_seq']

        self.seq_column_blocks = ['offline_page_seq']
        self.sequence_layer_dict = {}
        self.sequence_length_dict = {}

    def embedding_layer(self):
        super(BaseStackingVbSeq, self).embedding_layer()
        with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                               partitioner=base_ops.partitioner(self.config.ps_num,
                                                                self.training_config.embedding_partitino_size),
                               reuse=tf.AUTO_REUSE) as scope:
            for block_name in self.seq_column_blocks:
                if (not self.mc.seq_has_block(block_name) or
                        len(self.mc.get_seq_column_names_by_block_name(block_name)) == 0):
                    logging.warn('[Fetch embedding, seq mc conf] does not has block : {}'.format(block_name))
                    continue

                column_names = self.mc.get_seq_column_names_by_block_name(block_name)
                max_len = self.fg.get_seq_len_by_block_name(block_name)
                if self.training_config.orc_reader:
                    seq_features = {}
                    for key, value in self.features.items():
                        for column in column_names:
                            if key == block_name + "_" + column:
                                seq_features[key[len(block_name) + 1:]] = value
                                logging.info("============={} value shape {}=============".format(key,
                                                                                                  value.get_shape().as_list()))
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
                    # if block_name == 'cate_level1_seq':
                    #     rates = self.features['cate_level1_seq_rates']
                    #     logging.info("rates:{}".format(str(rates)))
                    #     rates_tile = tf.tile(rates, [1, 1, sequence_layer.get_shape()[-1].value])
                    #     sequence_stack = tf.multiply(sequence_stack, rates_tile)

                sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
                sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                                     sequence_2d, tf.zeros_like(sequence_2d)),
                                            tf.shape(sequence_stack))
                self.sequence_layer_dict[block_name] = sequence_stack
                self.sequence_length_dict[block_name] = seq_real_length

    def sequence_layer(self):
        for block_name in self.seq_column_blocks:
            if not self.sequence_layer_dict.has_key(block_name):
                logging.warn('[Sequence layer] does not has block : {}'.format(block_name))
                continue
            if block_name == 'cate_level1_seq':
                self.layer_dict[block_name] = tf.reduce_sum(self.sequence_layer_dict[block_name], axis=1)  # (N, d)
            else:
                self.layer_dict[block_name] = tf.reduce_mean(self.sequence_layer_dict[block_name], axis=1)  # (N, d)

    def summary_op(self):
        super(BaseStackingVbSeq, self).summary_op()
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


    def build_model(self):
        self.embedding_layer()
        self.sequence_layer()
        self.dnn_layer()
        self.logits_layer()

