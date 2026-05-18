import tensorflow as tf
from tensorflow.contrib import layers

from model_ops import ops as base_ops, ngram_ops
from model_ops.tflog import tflogger as logging
from rank_model.base_model import BaseModel


class BaseSeq(BaseModel):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    super(BaseSeq, self).__init__(model_config,
                                  training_config,
                                  fg,
                                  mc,
                                  name)
    # Feature Column of BaseModel.
    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'opt_seq_length']
    self.seq_column_blocks = ['opt_seq']
    self.sequence_layer_dict = {}

    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'opt_seq']

  def embedding_layer(self):
    super(BaseSeq, self).embedding_layer()
    with tf.variable_scope(name_or_scope="seq_input_from_feature_columns",
                           partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.embedding_partitino_size),
                           reuse=tf.AUTO_REUSE) as scope:
      for block_name in self.seq_column_blocks:
        if not self.mc.seq_has_block(block_name):
          logging.warn('[Fetch embedding, seq mc conf] does not has block : {}'.format(block_name))
          continue

        # feature transform
        seq_len = self.fg.get_seq_len_by_block_name(block_name)
        for transform_name in self.config.ngram_transform:
          for i in range(seq_len):
            feature_name = "{}_{}_{}".format(block_name, i, transform_name)
            if self.features.has_key(feature_name):
              origin_feature = self.features[feature_name]
              transformed_feature = ngram_ops.ngrams(tokens=origin_feature,
                                                     ngram_range=tuple(self.config.ngram_transform_range),
                                                     separator=' ')
              self.features[feature_name] = transformed_feature
              logging.info("Ngram transform feature {}".format(feature_name))

        column_names = self.mc.get_seq_column_names_by_block_name(block_name)
        seq_len = self.fg.get_seq_len_by_block_name(block_name)
        sequence_layer = layers.input_from_feature_columns(
          self.fg.sequence_features(self.features, column_names, seq_len, block_name),
          self.fg.seq_feature_columns_from_column_names_by_block_name(column_names, block_name), scope=scope)
        sequence_length = self.layer_dict['{}_length'.format(block_name)]
        sequence_mask = tf.sequence_mask(tf.reshape(sequence_length, [-1]), seq_len)
        sequence = tf.split(sequence_layer, seq_len, axis=0)
        sequence_stack = tf.stack(values=sequence, axis=1)

        sequence_2d = tf.reshape(sequence_stack, [-1, tf.shape(sequence_stack)[2]])
        sequence_stack = tf.reshape(tf.where(tf.reshape(sequence_mask, [-1]),
                                             sequence_2d, tf.zeros_like(sequence_2d)),
                                    tf.shape(sequence_stack))
        # (B,N,d)
        self.sequence_layer_dict[block_name] = sequence_stack

  def sequence_layer(self):
    for block_name in self.seq_column_blocks:
      if not self.sequence_layer_dict.has_key(block_name):
        logging.warn('[Sequence layer] does not has block : {}'.format(block_name))
        continue
      self.layer_dict[block_name] = tf.reduce_mean(self.sequence_layer_dict[block_name], axis=1)  # (N, d)

  def build_model(self):
    self.embedding_layer()
    self.sequence_layer()
    self.dnn_layer()
    self.logits_layer()
