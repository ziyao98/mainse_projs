import os
import traceback

import numpy as np
from prada_interface.base_algorithm import BaseAlgorithm
from requests.exceptions import ConnectionError
from tensorflow.python.framework.errors_impl import OutOfRangeError, ResourceExhaustedError
from tensorflow.python.lib.io import file_io

from co_learning.co_trainer import CoTrainer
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

    self.co_trainer = CoTrainer(self.task_id, project_path, porsche_confs, context)
    self.main_training_config = self.co_trainer.training_configs[0]
    self.dump_fg_conf()

  def dump_fg_conf(self):
    logging.info("dump fg config")
    if self.task_id != 0:
      return

    local_fg_conf_path = self.co_trainer.fg_conf_path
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
    for model in self.co_trainer.models:
      confs[model.name] = model.fg.feature_conf
    return confs

  def gen_features(self, batch_data):
    return self.co_trainer.gen_features(batch_data)

  def build_graph(self, context, features, feature_columns, label):
    self.co_trainer.build_col_model()

    # Focus one model of co-train, used to predict
    training_config = self.main_training_config
    self.hooks = []
    self.chief_only_hooks = []

    # todo predict not support
    for index, model in enumerate(self.co_trainer.models):
      if training_config.predict is True and len(model.sample_trace_dict) > 0:
        sample_trace_hook = buildSampleTraceHook(
          odps_table="search_model_sample_{}".format(training_config.predict_postfix),
          odps_project="search_offline_dev",
          snapshot_id=None,
          trace_ops=model.sample_trace_dict,
          join_flag=True,
          worker_index=context.get_task_id(),
          trace_step=None,
          trace_time=1,
          model_name=model.name,
          step=model.global_step)
        context.add_hook(sample_trace_hook)

      run_ops = [self.co_trainer.global_step]
      for choice_idx in range(len(self.co_trainer.probs)):
        train_op = self.co_trainer.co_learning_model.train_op_by_index(choice_idx)
        model = self.co_trainer.models[choice_idx]
        run_ops.extend([train_op, model.global_step, model.loss, model.metrics, model.label])
        run_ops.append(self.co_trainer.co_learning_model.reset_auc_ops[choice_idx])
        run_ops.append(self.co_trainer.co_learning_model.auc_local_vars[choice_idx])
      return run_ops

  def run_train(self, context, mon_sess, task_id, thread_ind):
    print 'run train'
    self.runTrain(mon_sess, task_id, thread_ind)

  def run_predict(self, context, mon_sess, task_id, thread_ind):
    print 'run predict'
    self.runPredict(mon_sess, task_id, thread_ind)

  def runTrain(self, mon_sess, task_id, thread_ind):
    co_trainer = self.co_trainer
    localcnt = 0
    while not mon_sess.should_stop():
      localcnt += 1
      model, train_op, choice_id, reset_auc_ops, auc_local_var = co_trainer.random_choose_model()
      feed_dict = {'training:0': False}
      try:
        run_ops = [co_trainer.global_step, model.global_step, model.loss, model.metrics, model.label, auc_local_var]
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
        if newmark > co_trainer.training_configs[choice_id].auc_reset_step:
          myprint("positive_num now:{}".format(str(newmark)))
          myprint("auc_reset_step:{}".format(str(co_trainer.training_configs[choice_id].auc_reset_step)))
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
    co_trainer = self.co_trainer
    localcnt = 0
    while not mon_sess.should_stop():
      localcnt += 1
      model, train_op, choice_id, reset_auc_ops, auc_local_var = co_trainer.random_choose_model()
      feed_dict = {'training:0': False}
      try:
        run_ops = [co_trainer.global_step, model.global_step]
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
