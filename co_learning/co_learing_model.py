from collections import OrderedDict

import pai
import tensorflow as tf

from model_ops import utils


class CoLearningModel(object):
  def __init__(self, models):
    self.models = models
    self.models_dict = OrderedDict()
    for model in models:
      self.models_dict[model.model_name] = model

  def gen_features(self, batch_data):
    features = {}
    feature_columns = {}
    labels = {}
    for model_name, model in self.models_dict.iteritems():
      batch_data_list = batch_data[model_name]
      f, fc, l = model.gen_features(batch_data_list)
      features[model_name] = f
      feature_columns[model_name] = fc
      labels[model_name] = l
    return features, feature_columns, labels

  def build_co_model(self):
    # setup one global_step of all tasks
    self.setup_global_step()
    for name, model in self.models_dict.items():
      model.build_main_part()
    # setup one saver of all tasks
    self.setup_saver()
    self.setup_reset_op()

  def setup_global_step(self):
    global_step = tf.Variable(
      initial_value=self.models[0].training_config.gs_init,
      name="col_global_step",
      trainable=False,
      dtype=tf.int64,
      collections=[tf.GraphKeys.GLOBAL_STEP, tf.GraphKeys.GLOBAL_VARIABLES])

    self.global_step = global_step
    self.global_step_reset = tf.assign(self.global_step, 0)
    self.global_step_add = tf.assign_add(self.global_step, 1, use_locking=True)
    tf.summary.scalar('global_step/' + self.global_step.name, self.global_step)

  def setup_saver(self):
    from tensorflow.python.framework import ops
    # Set up the Saver for saving and restoring model checkpoints.
    self.saver = tf.train.Saver(max_to_keep=self.models[0].training_config.max_checkpoints_to_keep,
                                sharded=True,
                                allow_empty=True,
                                builder=pai.utils.PartialRestoreSaverBuilder())
    ops.add_to_collection(ops.GraphKeys.SAVERS, self.saver)

  def setup_reset_op(self):
    self.reset_auc_ops = []
    self.auc_local_vars = []
    for model in self.models:
      rao, localvar = utils.reset_variables(tf.GraphKeys.LOCAL_VARIABLES, '{}_Metrics/auc'.format(model.model_name))
      self.reset_auc_ops.append(rao)
      self.auc_local_vars.append(localvar)

  def train_op_by_index(self, index):
    return self.models[index].train_op, self.global_step_add
