import json
import numpy as np
import utils.run_util as myutil
from co_learning.co_learing_model import CoLearningModel
from co_learning.mmoe_learning_model import MmoeLearningModel
from model_ops.tflog import tflogger as logging
from co_learning.co_trainer import CoTrainer

SOURCES = "sources"
FG_CONF = "fg_conf"
MC_CONF = "mc_conf"
PROB = "prob"


class MmoeTrainer(CoTrainer):
  def __init__(self, task_id, project_path, porsche_confs, context):
    super(MmoeTrainer, self).__init__(task_id, project_path, porsche_confs, context)
    self.co_learning_model = MmoeLearningModel(models=self.models)


  def merge_mc(self, mcs):
    # merge mc using
    merged_mcs = []
    using_columns = set()
    seq_using_columns = set()
    seq_using_columns_dict = {}
    for mc in mcs:
      using_columns |= mc.using_columns
      seq_using_columns |= mc.seq_using_columns
      for key in mc.seq_using_columns_dict:
        if key not in seq_using_columns_dict:
          seq_using_columns_dict[key] = mc.seq_using_columns_dict[key]
        else:
          seq_using_columns_dict[key] = list(set(seq_using_columns_dict[key]) \
                                             | set(mc.seq_using_columns_dict[key]))
    for mc in mcs:
      mc.using_columns = using_columns
      mc.seq_using_columns = seq_using_columns
      mc.seq_using_columns_dict = seq_using_columns_dict
      merged_mcs.append(mc)
    return merged_mcs

  def _parse_cl_conf(self, cl_conf_file_path):
    with open(cl_conf_file_path) as f:
      co_config = json.load(f)
    sources = co_config[SOURCES]
    self.fg_conf_path = "{}/config/fg_conf/{}".format(self.project_path, sources[0][FG_CONF])

    for task_id, source in enumerate(sources):
      initconfs = {}
      initconfs['fgconf'] = source[FG_CONF]
      initconfs['mcconf'] = source[MC_CONF]
      initconfs.update(source)
      initconfs.update(self.porsche_confs)
      mc = myutil.getMC(self.task_id,
                        self.project_path,
                        initconfs,
                        self.context)
      self.mcs.append(mc)

    self.mcs = self.merge_mc(self.mcs)

    for (task_id, source), mc in zip(enumerate(sources), self.mcs):
      initconfs = {}
      initconfs['fgconf'] = source[FG_CONF]
      initconfs['mcconf'] = source[MC_CONF]
      initconfs.update(source)
      initconfs.update(self.porsche_confs)
      training_config, model_config, fg, mc = myutil.getConfig(self.task_id,
                                                           self.project_path,
                                                           initconfs,
                                                           self.context,
                                                           mc)
      self.training_configs.append(training_config)
      self.model_configs.append(model_config)
      self.fgs.append(fg)
      # self.mcs.append(mc)

      # models
      tmodel = myutil.getModel(training_config, model_config, fg, mc)
      self.models.append(tmodel)

      # probs
      self.probs.append(float(source[PROB]))
      self.probs = [x / np.sum(self.probs) for x in self.probs]
      assert (len(self.training_configs) > 0)

  def choose_model_mmoe(self, model_name=None):
    if model_name is None:
      choice_idx = np.random.choice(len(self.probs), p=self.probs)
    else:
      for idx, m in enumerate(self.models):
        if model_name == m.model_name:
          choice_idx = idx
          break
    train_op = self.co_learning_model.train_op_by_index(choice_idx)
    return self.models[choice_idx], train_op, choice_idx, self.co_learning_model.reset_auc_ops[0], \
           self.co_learning_model.auc_local_vars[0]
