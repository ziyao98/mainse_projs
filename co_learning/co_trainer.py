import json
import numpy as np
import utils.run_util as myutil
from co_learning.co_learing_model import CoLearningModel
from model_ops.tflog import tflogger as logging

from tensorflow.contrib.layers.python.layers.feature_column import _EmbeddingColumn
from tensorflow.contrib.layers.python.layers.feature_column import _SparseColumnEmbedding
from tensorflow.contrib.layers.python.layers.feature_column import _SparseColumnHashed

SOURCES = "sources"
FG_CONF = "fg_conf"
MC_CONF = "mc_conf"
PROB = "prob"
CONF_PREFIX = "conf_prefix"


class CoTrainer(object):
  def __init__(self, task_id, project_path, porsche_confs, context):
    self.task_id = task_id
    self.project_path = project_path
    self.porsche_confs = porsche_confs
    self.context = context

    self.training_configs = []
    self.model_configs = []
    self.fgs = []
    self.mcs = []
    self.models = []
    self.probs = []
    self.fg_conf_path = None

    conf_prefix = self._get_conf_prefix_or_default(default="/config/cotrain_conf/")
    cotrain_conf_path = project_path + conf_prefix + porsche_confs["cotrain_conf"]
    self._parse_cl_conf(cotrain_conf_path)
    self.co_learning_model = CoLearningModel(models=self.models)

  def _get_conf_prefix_or_default(self, default=""):
    if not self.porsche_confs or CONF_PREFIX not in self.porsche_confs:
      return default
    return self.porsche_confs[CONF_PREFIX]

  def set_model_flat_feature_columns(self, model_name, non_seq_feature_columns, seq_feature_column):
    paiio_hash_exclusive_features = self.context.config.get_job_config('paiio_hash_exclusive_features', '{}')
    if model_name in paiio_hash_exclusive_features:
      paiio_hash_exclusive_feature = paiio_hash_exclusive_features[model_name]
    else:
      paiio_hash_exclusive_feature = []

    flat_feature_columns = {}
    import pdb
    # pdb.set_trace()
    for feature_name, feature_column in non_seq_feature_columns.items():
      if isinstance(feature_column, _EmbeddingColumn):
        id_feature = feature_column.sparse_id_column
        feature_name = id_feature.column_name
        if feature_name in paiio_hash_exclusive_feature:
          logging.info("paiio hash exclusive feature[%s]", feature_name)
          continue
        bucket_size = None
        if isinstance(id_feature, _SparseColumnEmbedding):
          bucket_size = 0
        elif isinstance(id_feature, _SparseColumnHashed):
          bucket_size = id_feature.bucket_size
        flat_feature_columns[feature_name] = bucket_size

    for block_name in seq_feature_column.keys():
      for feature_name, feature_column in seq_feature_column[block_name].items():
        if isinstance(feature_column, _EmbeddingColumn):
          id_feature = feature_column.sparse_id_column
          real_feature_name = ("%s_%s" % (block_name, feature_name)).lower()
          if real_feature_name in paiio_hash_exclusive_feature:
            logging.info("paiio hash exclusive feature[%s]", real_feature_name)
            continue
          bucket_size = None
          if isinstance(id_feature, _SparseColumnEmbedding):
            bucket_size = 0
          elif isinstance(id_feature, _SparseColumnHashed):
            bucket_size = id_feature.bucket_size
          flat_feature_columns[real_feature_name] = bucket_size
    self.context.set_model_paiio_hash_features(model_name, flat_feature_columns)

  def _parse_cl_conf(self, cl_conf_file_path):
    with open(cl_conf_file_path) as f:
      co_config = json.load(f)
    sources = co_config[SOURCES]
    fg_conf_prefix = self._get_conf_prefix_or_default(default="/config/fg_conf/")
    self.fg_conf_path = self.project_path + fg_conf_prefix + sources[0][FG_CONF]
    for task_id, source in enumerate(sources):
      initconfs = {}
      initconfs['fgconf'] = source[FG_CONF]
      initconfs['mcconf'] = source[MC_CONF]
      initconfs['fg_prefix'] = self._get_conf_prefix_or_default(default="/config/fg_conf/")
      initconfs['mc_prefix'] = self._get_conf_prefix_or_default(default="/config/mc_conf/")
      initconfs.update(source)
      initconfs.update(self.porsche_confs)
      training_config, model_config, fg, mc = myutil.getConfig(
        self.task_id, self.project_path, initconfs, self.context)

      import os
      if os.environ.get('ENABLE_PAIIO_HASH_V2', "false").lower() == 'true':
        logging.info("fgconf: %s, mcconf: %s" % (initconfs['fgconf'], initconfs['mcconf']))
        self.set_model_flat_feature_columns(source['model_name'], fg._feature_columns,
                                            fg._seq_feature_column_dict)

      if training_config.predict is True and training_config.cotrain_focus_one != training_config.model_name:
        logging.info("Predict ignore model {}".format(training_config.model_name))
        continue
      self.training_configs.append(training_config)
      self.model_configs.append(model_config)
      self.fgs.append(fg)
      self.mcs.append(mc)

      # models
      tmodel = myutil.getModel(training_config, model_config, fg, mc)
      self.models.append(tmodel)

      # probs
      self.probs.append(float(source[PROB]))
    self.probs = [x / np.sum(self.probs) for x in self.probs]
    assert (len(self.training_configs) > 0)

  def gen_features(self, batch_data):
    return self.co_learning_model.gen_features(batch_data)

  def build_col_model(self):
    self.co_learning_model.build_co_model()

  def random_choose_model(self):
    choice_idx = np.random.choice(len(self.probs), p=self.probs)
    train_op = self.co_learning_model.train_op_by_index(choice_idx)
    return self.models[choice_idx], \
           train_op, \
           choice_idx, \
           self.co_learning_model.reset_auc_ops[choice_idx], \
           self.co_learning_model.auc_local_vars[choice_idx]

  def choose_model(self, model_name=None):
    if model_name is None:
      choice_idx = np.random.choice(len(self.probs), p=self.probs)
    else:
      for idx, m in enumerate(self.models):
        if model_name == m.model_name:
          choice_idx = idx
          break
    train_op = self.co_learning_model.train_op_by_index(choice_idx)
    return self.models[choice_idx], train_op, choice_idx, self.co_learning_model.reset_auc_ops[choice_idx], \
           self.co_learning_model.auc_local_vars[choice_idx]

  def focus_one_model(self, one_model_name=None):
    if one_model_name is None or one_model_name == '':
      return -1

    for focusi, m in enumerate(self.models):
      if one_model_name == m.model_name:
        break
    else:
      logging.info("Can't find model_name==%s to focus" % one_model_name)
      return -1

    for i in range(len(self.probs)):
      if i == focusi:
        self.probs[i] = 1
      else:
        self.probs[i] = 0

    return focusi

  def release_model(self, index):
    self.probs[index] = 0
    if np.sum(self.probs) == 0:
      logging.info("sum(probs)==0")
      return False
    self.probs = [x / np.sum(self.probs) for x in self.probs]
    return True

  @property
  def global_step(self):
    return self.co_learning_model.global_step

  @property
  def global_step_add(self):
    return self.co_learning_model.global_step_add
  
  @property
  def global_step_reset(self):
    return self.co_learning_model.global_step_reset
