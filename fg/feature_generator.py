# coding=utf-8
import json
import traceback
from collections import OrderedDict

import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.layers.python.layers.feature_column import _EmbeddingColumn

from fg import custom_feature_column
from model_ops import utils
from model_ops.tflog import tflogger as logging

feature_key = 'features'
feature_name_key = 'feature_name'


class FeatureGenerator:
  def __init__(self, conf_file_path, model_config, mc, training_config):
    self._model_config = model_config
    self._mc_using = set(list(mc.using_columns) + training_config.gauc)
    self._training_config = training_config
    self.initializer = utils.getInitOp(self._training_config.constant_init, self._training_config.init_op)
    self._parse_feature_conf(conf_file_path)
    self._generate_feature_columns()

    logging.info("_mc_using:{}".format(self._mc_using))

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
        if self._mc_using and feature_name in self._mc_using:
          if "alias" in feature_conf:
            self._feature_conf_map[feature_conf['alias']] = feature_conf
          else:
            self._feature_conf_map[feature_name] = feature_conf
            feature_conf_list_filtered.append(feature_conf)
      self._config = {feature_key: feature_conf_list_filtered}

  def _generate_feature_columns(self):
    self._feature_columns = dict()
    for feature_name, feature_conf in self._feature_conf_map.items():
      try:
        feature_column = self._new_feature(feature_name, feature_conf)
        self._feature_columns[feature_name] = feature_column
      except Exception as e:
        logging.info(
          'Got exception run on feature:{}| error {} | trace{}'.format(feature_name, e, traceback.format_exc()))

  def _new_feature(self, feature_name, feature_conf):
    if self._training_config.embedding_variable:
      return self._new_feature_ev(feature_name, feature_conf)

    feature_name = feature_conf[feature_name_key]
    # 1. share embedding column
    if feature_conf['column_type'] == 'share_emb' or feature_conf['column_type'] == 'share_emb_no_ev':
      id_feature = layers.sparse_column_with_hash_bucket(
        column_name=feature_name,
        hash_bucket_size=feature_conf['hash_bucket_size'])
      return _EmbeddingColumn(
        id_feature,
        dimension=feature_conf['embedding_dimension'],
        combiner=self._get_combiner(feature_conf),
        shared_embedding_name=feature_conf["shared_name"],
        max_norm=None,
        initializer=self.initializer)

    # 2. embedding column
    elif feature_conf['column_type'] == 'emb':
      id_feature = layers.sparse_column_with_hash_bucket(
        column_name=feature_name,
        hash_bucket_size=feature_conf['hash_bucket_size'])
      return layers.embedding_column(
        id_feature,
        dimension=feature_conf['embedding_dimension'],
        combiner=self._get_combiner(feature_conf),
        max_norm=None,
        initializer=self.initializer)

    # 3. bucketize embedding column
    elif feature_conf['column_type'] == 'share_bucketize_emb':
      return custom_feature_column.embedding_bucketized_column(layers.real_valued_column(
        column_name=feature_name,
        dimension=feature_conf.get('dimension', 1),
        default_value=[0.0 for _ in range(int(feature_conf.get('dimension', 1)))]),
        boundaries=[float(b) for b in feature_conf['boundaries'].split(',')],
        embedding_dimension=feature_conf["embedding_dimension"],
        max_norm=None,
        initializer=utils.getInitOp(self._training_config.constant_init, self._training_config.init_op),
        shared_name=feature_conf.get('shared_name', None),
        add_random=feature_conf.get('add_random', False))

    # 4. l2 norm on real_value column
    elif "l2_norm" in feature_conf and 'raw_feature' in feature_conf:
      return layers.real_valued_column(
        column_name=feature_name,
        dimension=feature_conf.get('value_dimension', 1),
        default_value=[0.0 for _ in range(int(feature_conf.get('value_dimension', 1)))]
        , normalizer=lambda x: tf.nn.l2_normalize(x, dim=-1))

    # 5. real_value column
    else:
      return layers.real_valued_column(
        column_name=feature_name,
        dimension=feature_conf.get('value_dimension', 1),
        default_value=[0.0 for _ in range(int(feature_conf.get('value_dimension', 1)))])

  @property
  def feature_conf(self):
    return self._config

  def feature_columns_from_column_names(self, feature_list):
    feature_columns = []
    for fname in feature_list:
      if isinstance(self._feature_columns[fname], list):
        feature_columns += self._feature_columns[fname]
      else:
        feature_columns.append(self._feature_columns[fname])
    return feature_columns

  @property
  def feature_conf_map(self):
    return self._feature_conf_map

  def _get_combiner(self, feature_conf):
    if "combiner" in feature_conf:
      return feature_conf["combiner"]
    else:
      return "mean"

  def _new_feature_ev(self, feature_name, feature_conf):
    """
    when stable, replace the _new_feature method
    :param feature_name:
    :param feature_conf:
    :return:
    """
    feature_name = feature_conf[feature_name_key]
    # 1. share embedding column
    if feature_conf['column_type'] == 'share_emb':
      predict_bucket = int(feature_conf['hash_bucket_size']) * int(
        feature_conf['embedding_dimension']) * 4 / self._training_config.embedding_partitino_size + 1
      partition_num = self._model_config.ps_num if predict_bucket > self._model_config.ps_num else predict_bucket
      print('use_embedding:', feature_name)
      if feature_name == 'item_id_d' or feature_name == 'queryseg_norm_d' or feature_name == 'pid_c2c' \
          or feature_name == 'item_id' or feature_name == 'nid':
        steps_to_live = self._training_config.steps_to_live
      elif feature_name == 'query_item_concat':
        steps_to_live = self._training_config.qi_steps_to_live
      elif feature_name in self._training_config.reset_step_one_features and self._training_config.reset_step_one:
        steps_to_live = 1
      else:
        steps_to_live = None
      # steps_to_live = None
      logging.info('{} step to live {}'.format(feature_name, steps_to_live))
      id_feature = tf.contrib.layers.sparse_column_with_embedding(
        column_name=feature_name,
        dtype=tf.string,
        partition_num=partition_num,
        steps_to_live=steps_to_live
        # steps_to_live=None,
        # initial_num_buckets=int(feature_conf['hash_bucket_size'] / (partition_num) + 100)
      )
      if self._training_config.emb_trainable:
        trainable = True
      elif feature_name in self._training_config.trainable_emb:
        logging.info('Feature {} is trainable'.format(feature_name))
        trainable = True
      else:
        trainable = False
      if self._training_config.fix_partital_embedding and feature_name in self._training_config.fix_embeddings:
        logging.info('Feature {} is fixed'.format(feature_name))
        trainable = False
      return _EmbeddingColumn(
        id_feature,
        dimension=feature_conf['embedding_dimension'],
        combiner=self._get_combiner(feature_conf),
        shared_embedding_name=feature_conf["shared_name"],
        max_norm=None,
        initializer=self.initializer,
        trainable=trainable)
      # 1. share embedding column
    elif feature_conf['column_type'] == 'share_emb_no_ev':
      id_feature = layers.sparse_column_with_hash_bucket(
        column_name=feature_name,
        hash_bucket_size=feature_conf['hash_bucket_size'])
      return _EmbeddingColumn(
        id_feature,
        dimension=feature_conf['embedding_dimension'],
        combiner=self._get_combiner(feature_conf),
        shared_embedding_name=feature_conf["shared_name"],
        max_norm=None,
        initializer=self.initializer,
        trainable=self._training_config.emb_trainable)

    # 2. embedding column
    elif feature_conf['column_type'] == 'emb':
      predict_bucket = int(feature_conf['hash_bucket_size']) * int(
        feature_conf['embedding_dimension']) * 4 / self._training_config.embedding_partitino_size + 1
      partition_num = self._model_config.ps_num if predict_bucket > self._model_config.ps_num else predict_bucket
      # print('use_embedding:', feature_name)
      if feature_name == 'item_id_d':
        steps_to_live = self._training_config.steps_to_live
        logging.info('item_id_d step to live {}'.format(steps_to_live))
      else:
        steps_to_live = None
      id_feature = tf.contrib.layers.sparse_column_with_embedding(
        column_name=feature_name,
        dtype=tf.string,
        partition_num=partition_num,
        steps_to_live=steps_to_live
        # steps_to_live=None
        # initial_num_buckets=int(feature_conf['hash_bucket_size'] / (partition_num) + 100)
      )

      return layers.embedding_column(
        id_feature,
        dimension=feature_conf['embedding_dimension'],
        combiner=self._get_combiner(feature_conf),
        max_norm=None,
        initializer=self.initializer,
        trainable=self._training_config.emb_trainable)
    # 3. bucketize embedding column
    elif feature_conf['column_type'] == 'share_bucketize_emb':
      if self._training_config.emb_trainable:
        trainable = True
      elif self._training_config.bucketize_emb_trainable and feature_name not in self._training_config.fix_emb:
        trainable = True
      elif feature_name in self._training_config.trainable_emb:
        logging.info('Feature {} is trainable'.format(feature_name))
        trainable = True
      else:
        trainable = False
      return custom_feature_column.embedding_bucketized_column(layers.real_valued_column(
        column_name=feature_name,
        dimension=feature_conf.get('dimension', 1),
        default_value=[0.0 for _ in range(int(feature_conf.get('dimension', 1)))]),
        boundaries=[float(b) for b in feature_conf['boundaries'].split(',')],
        embedding_dimension=feature_conf["embedding_dimension"],
        max_norm=None,
        initializer=utils.getInitOp(self._training_config.constant_init, self._training_config.init_op),
        shared_name=feature_conf.get('shared_name', None),
        add_random=feature_conf.get('add_random', False),
        trainable=trainable)
    else:
      return layers.real_valued_column(
        column_name=feature_name,
        dimension=feature_conf.get('value_dimension', 1),
        default_value=[0.0 for _ in range(int(feature_conf.get('value_dimension', 1)))])

# config = ModelConfig()
# training_config = TrainingConfig(0)
# mc = ModelColumn('/Users/leo.lx/Documents/PyProject/search_model/config/mc_conf/mc_conf_cvr.json')
# fg = FeatureGenerator('/Users/leo.lx/Documents/PyProject/search_model/config/fg_conf.json', config, mc, training_config)
