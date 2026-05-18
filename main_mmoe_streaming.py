import os
import traceback

import numpy as np
import tensorflow as tf
from prada_interface.base_algorithm import BaseAlgorithm
from requests.exceptions import ConnectionError
from tensorflow.python.framework.errors_impl import OutOfRangeError, ResourceExhaustedError
from tensorflow.python.lib.io import file_io

from co_learning.mmoe_trainer import MmoeTrainer
from model_ops.tflog import tflogger as logging
from search_hooks.trace_hook import buildSampleTraceHook
from utils import util
from utils.util import myprint

project_path = os.path.split(os.path.realpath(__file__))[0]


class Train(BaseAlgorithm):

  def init(self, context):
    self.context = context
    self.config = context.get_config()
    self.task_id = context.get_task_id()

    # init config
    porsche_confs = {"cotrain_conf": "cotrain_conf.json"}
    porsche_confs.update(
      util.string2kv(self.config.get_job_config("cotrain_conf"), ",", "=")
    )
    if self.config.get_job_config("conf_prefix"):
      porsche_confs["conf_prefix"] = self.config.get_job_config("conf_prefix")
    logging.info("[init_conf]:{}".format(str(porsche_confs)))

    self.mmoe_trainer = MmoeTrainer(self.task_id, project_path, porsche_confs, context)
    self.main_training_config = self.mmoe_trainer.training_configs[0]
    self.dump_fg_conf()

  def dump_fg_conf(self):
    logging.info("dump fg config")
    if self.task_id != 0:
      return

    local_fg_conf_path = self.mmoe_trainer.fg_conf_path
    logging.info("local fg conf:%s" % local_fg_conf_path)
    fg_conf_content = open(local_fg_conf_path, 'r').read()
    ckpt_dir = self.config.get_job_config("cluster")["ckpt_dir"]

    if not file_io.file_exists(ckpt_dir):
      logging.info("ckpt dir not exist, create it. ckpt_dir:%s" % ckpt_dir)
      file_io.recursive_create_dir(ckpt_dir)

    remote_fg_conf_path = os.path.join(ckpt_dir, 'fg.json')
    file_io.write_string_to_file(remote_fg_conf_path, fg_conf_content)

    logging.info("dump fg conf to ckpt dir, fg conf path:%s" % remote_fg_conf_path)

  def get_fg_confs(self):
    confs = {}
    for model in self.mmoe_trainer.models:
      if model.is_feature_model:
        confs[model.name] = model.fg.feature_conf
    return confs

  def gen_features(self, batch_data):
    return self.mmoe_trainer.gen_features(batch_data)

  def build_graph(self, context, features, feature_columns, label):
    self.mmoe_trainer.build_col_model()

    from tensorflow.python.framework import ops
    # variables = ops.get_collection(ops.GraphKeys.TRAINABLE_VARIABLES)
    # myprint('TRAINABLE_VARIABLES length:{}'.format(len(variables)))
    m_variables = ops.get_collection(ops.GraphKeys.MODEL_VARIABLES)
    logging.info('MODEL_VARIABLES length:{}'.format(len(m_variables)))
    # for var in variables:
    #   myprint('name->{},var->{}'.format(var.name, var))
    collect_new = []

    if self.mmoe_trainer.training_configs[0].bucketize_emb_trainable:
      for var in m_variables:
        collect_new.append(var)
        tf.add_to_collection('mlp_output_collection', var)
        logging.info('mlp_output_collection->{},var->{}'.format(var.name, var))
        # for ev
    from tensorflow.python.ops.kv_variable_ops import EmbeddingVariable
    for var in (tf.global_variables()):
      if isinstance(var, EmbeddingVariable):
        for var_name in self.mmoe_trainer.training_configs[0].trainable_emb:
          if var.name.startswith("Embedding_Layer/{}_shared_embedding".format(var_name)) or var.name.startswith(
              "seq_input_from_feature_columns/{}_shared_embedding".format(var_name)):
            collect_new.append(var)
            tf.add_to_collection('mlp_output_collection', var)
            myprint('mlp_output_collection->{},var->{}'.format(var.name, var))

    logging.info('collect_new length:{}'.format(len(collect_new)))
    # hack !! context global_auc for ctr current_auc for cvr
    self.context.get_model_ops().set_global_auc(self.mmoe_trainer.models[1].total_auc)
    self.context.get_model_ops().set_current_auc(self.mmoe_trainer.models[1].total_auc)

    # Focus one model of co-train, used to predict
    training_config = self.main_training_config
    self.hooks = []
    self.chief_only_hooks = []

    model = self.mmoe_trainer.models[0]

    if training_config.predict is True and len(model.sample_trace_dict) > 0:
      model = self.mmoe_trainer.models[-1]
      sample_trace_hook = buildSampleTraceHook(
        odps_table="search_model_sample_{}".format(training_config.predict_postfix),
        odps_project="search_offline_dev",
        snapshot_id=None,
        trace_ops=model.sample_trace_dict,
        join_flag=True,
        worker_index=self.task_id,
        trace_step=None,
        trace_time=1,
        model_name=model.name,
        step=model.global_step)
      self.hooks.append(sample_trace_hook)

      run_ops = [self.mmoe_trainer.global_step]
      model, train_op, choice_id, reset_auc_ops, auc_local_var = self.mmoe_trainer.choose_model_mmoe('CVR')
      run_ops.extend([train_op, model.global_step, model.loss, model.metrics, model.label])
      run_ops.append(reset_auc_ops)
      run_ops.append(auc_local_var)
      logging.info("run_ops {}".format(run_ops))
      return run_ops

  def run_train(self, context, mon_sess, task_id, thread_ind):
    print 'run train predict is ', self.main_training_config.predict
    if self.main_training_config.predict is True:
      self.runPredict(mon_sess, task_id, thread_ind)
    else:
      self.runTrain(mon_sess, task_id, thread_ind)

  def worker_finish_ratio(self, workernum):
    return len(set(self.finishedWorkers())) * 1.0 / workernum

  def runTrain(self, mon_sess, task_id, thread_ind):
    mmoe_trainer = self.mmoe_trainer
    localcnt = 0
    while not mon_sess.should_stop():
      localcnt += 1
      model, train_op, choice_id, reset_auc_ops, auc_local_var = mmoe_trainer.choose_model_mmoe('CVR')
      feed_dict = {'training:0': False}
      try:
        run_ops = [mmoe_trainer.global_step, model.global_step, model.loss, model.metrics, model.label, auc_local_var]
        if task_id == 0:  # training, chief worker
          feed_dict.update({'training:0': False})
          co_global_step, global_step, loss, metrics, labels, flocalv = mon_sess.run(
            run_ops,
            feed_dict=feed_dict)
        else:  # training, slave worker
          feed_dict.update({'training:0': True})
          run_ops.append(train_op)
          co_global_step, global_step, loss, metrics, labels, flocalv, _ = mon_sess.run(
            run_ops,
            feed_dict=feed_dict)

        if len(auc_local_var) > 0:
          index = np.array([0, -1])
          myprint(('localcnt:%s\t' % str(localcnt)) + '//'.join([x.name for x in auc_local_var]))
          myprint(('localcnt:%s\t' % str(localcnt)) + '//'.join([str(x[index]) for x in flocalv]))
        auc, totalauc = metrics['scalar/auc'], metrics['scalar/total_auc']
        myprint('{}_Col_Global_Step:{}, Global_Step:{}, poslabel:{}, loss={}, auc={}, totalauc={} thread={}'.format(
          model.model_name,
          str(co_global_step),
          str(global_step),
          str(labels.sum()),
          str(loss),
          str(auc),
          str(totalauc),
          str(thread_ind)))

        newmark = np.max(flocalv[0][np.array([0, -1])])
        if newmark > mmoe_trainer.training_configs[choice_id].auc_reset_step:
          myprint("positive_num now:{}".format(str(newmark)))
          myprint("auc_reset_step:{}".format(str(mmoe_trainer.training_configs[choice_id].auc_reset_step)))
          myprint('reset auc ops run')
          index = np.array([0, -1])
          flocalv = mon_sess.run(reset_auc_ops, feed_dict=feed_dict)
          myprint(('localcnt:{}\t'.format(str(localcnt))) + '//'.join([x.name for x in auc_local_var]))
          myprint(('localcnt:{}\t'.format(str(localcnt))) + '//'.join([str(x[index]) for x in flocalv]))

      except (ResourceExhaustedError, OutOfRangeError) as e:
        logging.info('Got exception run : %s | %s' % (e, traceback.format_exc()))
        break  # release all
      except ConnectionError as e:
        logging.info('Got exception run : %s | %s' % (e, traceback.format_exc()))
      except Exception as e:
        logging.info('Got exception run : %s | %s' % (e, traceback.format_exc()))

  def runPredict(self, mon_sess, task_id, thread_ind):
    mmoe_trainer = self.mmoe_trainer
    localcnt = 0
    while not mon_sess.should_stop():
      localcnt += 1
      model, train_op, choice_id, reset_auc_ops, auc_local_var = mmoe_trainer.choose_model_mmoe('CVR')
      feed_dict = {'training:0': False}
      try:
        run_ops = [mmoe_trainer.global_step, model.global_step]
        feed_dict.update({'training:0': False})
        co_global_step, global_step = mon_sess.run(
          run_ops,
          feed_dict=feed_dict)
        myprint('local count: {} thread_ind: {}'.format(localcnt, thread_ind))

      except (ResourceExhaustedError, OutOfRangeError) as e:
        logging.info('Got exception run : %s | %s' % (e, traceback.format_exc()))
        break  # release all
      except ConnectionError as e:
        logging.info('Got exception run : %s | %s' % (e, traceback.format_exc()))
      except Exception as e:
        logging.info('Got exception run : %s | %s' % (e, traceback.format_exc()))


if __name__ == "__main__":
  Train().start()
