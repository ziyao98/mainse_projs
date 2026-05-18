import json
import traceback
from collections import OrderedDict

import tensorflow as tf
from tensorflow.contrib.layers.python.layers.feature_column import _EmbeddingColumn
from tensorflow.python.framework import dtypes
from tensorflow.python.ops import init_ops

from fg.feature_generator import FeatureGenerator
from model_ops.tflog import tflogger as logging

FEATURE_NAME_KEY = "feature_name"
SEQUENCE_NAME_KEY = "sequence_name"
FEATURE_KEY = "features"
SEQUENCE_LENGTH_KEY = "sequence_length"
feature_key = 'features'
value_type_key = 'value_type'
feature_type_key = 'feature_type'
feature_name_key = 'feature_name'


class FeatureGeneratorSeq(FeatureGenerator):
  def __init__(self, conf_file_path, model_config, mc, training_config):
    self._sequence_using = mc.seq_using_columns
    self._sequence_using_dict = mc.seq_using_columns_dict
    self._seq_len_dict = {}
    self._seq_feature_column_dict = {}
    FeatureGenerator.__init__(self, conf_file_path, model_config, mc, training_config)

  def _parse_feature_conf(self, conf_file_path):
    self._feature_conf_map = OrderedDict()
    with open(conf_file_path) as f:
      _config = json.load(f)
      feature_conf_list = _config[feature_key]
      feature_conf_list_filtered = []
      for feature_conf in feature_conf_list:
        if "_comment" in feature_conf:
          continue
        feature_name = feature_conf[feature_name_key]
        if feature_conf.has_key('sequence_name'):
          sequence_features_filtered = []
          features = feature_conf[FEATURE_KEY]
          # sequence features
          for feature in features:
            seq_feature_name = feature[feature_name_key]
            if self._sequence_using_dict and self._sequence_using_dict.has_key(
                feature_name) and seq_feature_name in set(self._sequence_using_dict[feature_name]):
              sequence_features_filtered.append(feature)
            # sequence_features_filtered.append(feature)
          feature_conf[FEATURE_KEY] = sequence_features_filtered
          self._feature_conf_map[feature_name] = feature_conf
          feature_conf_list_filtered.append(feature_conf)
        else:
          if self._mc_using and feature_name in self._mc_using:
            if "alias" in feature_conf:
              self._feature_conf_map[feature_conf['alias']] = feature_conf
            else:
              self._feature_conf_map[feature_name] = feature_conf
              feature_conf_list_filtered.append(feature_conf)
          # if "alias" in feature_conf:
          #   self._feature_conf_map[feature_conf['alias']] = feature_conf
          # else:
          #   self._feature_conf_map[feature_name] = feature_conf
          #   feature_conf_list_filtered.append(feature_conf)
      self._config = {feature_key: feature_conf_list_filtered}

  def _generate_feature_columns(self):
    self._feature_columns = dict()
    for feature_name, feature_conf in self._feature_conf_map.items():
      try:
        if feature_conf.has_key('sequence_name'):
          self._seq_len_dict[feature_name] = feature_conf[SEQUENCE_LENGTH_KEY]
          self._seq_feature_column_dict[feature_name] = self._genSeqFeatureColumn(feature_conf)
        else:
          feature_column = self._new_feature(feature_name, feature_conf)
          self._feature_columns[feature_name] = feature_column
      except Exception as e:
        logging.info(
          'Got exception run on feature:{}| error {} | trace{}'.format(feature_name, e, traceback.format_exc()))
    # generate client_seq_new with image server
    if self._model_config.use_image_server:
      self._seq_feature_column_dict["client_seq_new"] = self._genImageServerSeqFeatureColumn(
        self._feature_conf_map["client_seq"])

  def _genImageServerSeqFeatureColumn(self, feature_conf):
    # key in seq_feature_columns like 'sequence_item_id'.
    seq_feature_columns = OrderedDict()
    partition_num = self._model_config.ps_num
    image_item_id_feature = tf.contrib.layers.sparse_column_with_embedding(
      column_name="image_item_id_d",
      dtype=tf.int64,
      partition_num=partition_num,
      odps_table=self._model_config.image_table_name)

    image_feature_col = _EmbeddingColumn(
      image_item_id_feature,
      dimension=4096,
      max_norm=None,
      initializer=init_ops.zeros_initializer(dtypes.float32))
    seq_feature_columns["image_item_id_d"] = image_feature_col
    return seq_feature_columns

  def _genSeqFeatureColumn(self, feature_conf):
    # key in seq_feature_columns like 'sequence_item_id'.
    seq_feature_columns = OrderedDict()
    # Element in feature_name like item_id.
    features = feature_conf[FEATURE_KEY]
    for feature_conf in features:
      feature_name = feature_conf[FEATURE_NAME_KEY]
      feature_column = self._new_feature(feature_name, feature_conf)
      seq_feature_columns[feature_name] = feature_column
    return seq_feature_columns

  def get_seq_len_by_block_name(self, name):
    return self._seq_len_dict[name]

  def seq_feature_columns_from_column_names_by_block_name(self, feature_list, name):
    seq_feature_columns = self._seq_feature_column_dict[name]

    feature_columns = []
    for fname in feature_list:
      if isinstance(seq_feature_columns[fname], list):
        feature_columns += seq_feature_columns[fname]
      else:
        feature_columns.append(seq_feature_columns[fname])
    return feature_columns

  def sequence_features(self, original_features, feature_names, length, block_name):
    features_list_tensor = OrderedDict()
    sequence_features_tensor = OrderedDict()
    for feature_name in feature_names:
      feature_tensor_list = []
      for i in range(length):
        feature_name_in_tensor = "{}_{}_{}".format(block_name, i, feature_name)
        feature_tensor_list.append(original_features[feature_name_in_tensor])
      features_list_tensor[feature_name] = feature_tensor_list
    for feature_name, tensor_list in features_list_tensor.items():
      try:
        sequence_features_tensor[feature_name] = tf.sparse_concat(
          sp_inputs=tensor_list,
          axis=0,
          expand_nonconcat_dim=True)
      except:
        sequence_features_tensor[feature_name] = tf.concat(
          values=tensor_list,
          axis=0)
    return sequence_features_tensor

  def get_image_server_seq_layer(self, original_features, feature_names, length, block_name):
    features_list_tensor = OrderedDict()
    sequence_features_tensor = OrderedDict()
    for feature_name in feature_names:
      if feature_name == "item_id_d":
        feature_tensor_list = []
        for i in range(length):
          feature_name_in_tensor = "{}_{}_{}".format(block_name, i, feature_name)
          cast_feature = tf.SparseTensor(
            indices=tf.cast(original_features[feature_name_in_tensor].indices, dtype=tf.int64),
            values=tf.string_to_number(original_features[feature_name_in_tensor].values, out_type=tf.int64),
            dense_shape=original_features[feature_name_in_tensor].dense_shape)
          feature_tensor_list.append(cast_feature)
        features_list_tensor["image_" + feature_name] = feature_tensor_list
      else:
        continue
    print(features_list_tensor)
    for feature_name, tensor_list in features_list_tensor.items():
      try:
        sequence_features_tensor[feature_name] = tf.sparse_concat(
          sp_inputs=tensor_list,
          axis=0,
          expand_nonconcat_dim=True)
      except:
        sequence_features_tensor[feature_name] = tf.concat(
          values=tensor_list,
          axis=0)

    return tf.contrib.layers.input_from_feature_columns(
      sequence_features_tensor,
      self.seq_feature_columns_from_column_names_by_block_name(["image_item_id_d"], "client_seq_new"))

  def item_id_features(self, original_features, seq_name, key_name, length):
    """

    :param original_features: A dict which key is string and value is Tensor
    :return: A new tensor pack all element in sequence
    """
    feature_tensor_list = []
    for i in range(length):
      feature_name_in_tensor = seq_name + '_' + str(i) + '_' + key_name
      sparse_features = original_features[feature_name_in_tensor]
      dense_tensor = tf.sparse_tensor_to_dense(sparse_features, default_value="0")
      batch_size = tf.shape(dense_tensor)[0]
      def replace_zero_shape_tensor():
        #  if second shape is zero, repalce it with a new tensor to keep the consistency of the shapes of all tensors.
        return tf.reshape(tf.tile(['0'], [batch_size]), [batch_size, 1])
      def keep_identical_tensor():
        return dense_tensor

        #  To check whether the shpae[1] is zero when the whole batch's id in the sequence is null for this i index.
      dense_tensor = tf.cond(tf.equal(tf.shape(dense_tensor)[1], 0), replace_zero_shape_tensor, keep_identical_tensor)
      dense_tensor = tf.reshape(dense_tensor, [-1, 1])
      feature_tensor_list.append(dense_tensor)

    return tf.concat(values=feature_tensor_list, axis=1)

# config = ModelConfig()
# training_config = TrainingConfig(0)
# mc = ModelColumnSeq('/Users/leo.lx/Documents/PyProject/search_model/config/mc_conf/mc_conf_ctr.json')
# fg = FeatureGeneratorSeq('/Users/leo.lx/Documents/PyProject/search_model/config/fg_conf/fg_conf.json', config, mc,
#                          training_config)
# print fg.seq_feature_columns_from_column_names_by_block_name(['arrive_cnt'], 'opt_arrive_seq')
