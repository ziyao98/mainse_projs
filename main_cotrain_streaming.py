# -*- coding: utf-8 -*-

import os
import traceback
import numpy as np

import tensorflow as tf
from prada_interface.base_algorithm import BaseAlgorithm
from requests.exceptions import ConnectionError
from tensorflow.python.framework.errors_impl import OutOfRangeError, ResourceExhaustedError
from tensorflow.python.lib.io import file_io

from Models.CoLearning.CoTrainer import CoTrainer
from Utils.HookUtil.trace_hook import buildSampleTraceHook
from Utils.HookUtil.gs_reset_hook import GlobalStepRestHook

from Utils.LogUtil import FileLogger, StdErrLogger
file_logger = FileLogger.get("main_cotrain_streaming", "./main_cotrain_streaming.log")
stderr_logger = StdErrLogger.get()

# E.g., .../search_model
project_path = os.path.split(os.path.realpath(__file__))[0]


class Train(BaseAlgorithm):
    def init(self, context):
        self.context = context
        self.submit_config = context.get_config()
        self.task_id = context.get_task_id()

        # logging
        file_logger.info("Train.__init__, submit model name: {}".format(self.submit_config.get_job_config("model_name")))
        if "debug" in self.submit_config.get_job_config("model_name"):
            file_logger.info("Train.__init__, debugging info will be printed!")
        else:
            file_logger.info("Train.__init__, debugging info will NOT be printed!")

        # --------------------------------- Generate the co-train config --------------------------------- #
        porsche_confs = {"cotrain_conf": "conf_task.json"}

        # An example of cotrain_conf
        #
        # {
        #   "file_shuffle":"true",
        #   "optimizer":"AdagradDecayV2",
        #   "steps_to_live":"7000000",
        #   "decay_step":"14971244880",
        #   "use_lr_cs":"false",
        #   "bias_dnn_hidden_units":"256|64",
        #   "atten_mode":"ln",
        #   "decay_rate":"0.99999999",
        #   "orc_reader":"true",
        #   "restore_versions":"true",
        #   "dnn_hidden_units":"512|512|256|256|128|128",
        #   "model_type":"mixrank_v1t_ppm",
        #   "embedding_variable":"true",
        #   "cotrain_conf":"conf_task.json",
        #   "use_staged":"false",
        #   "npu_cal_data":"false"
        # }
        cotrain_conf = self.submit_config.get_job_config("cotrain_conf") # Type: dict

        porsche_confs.update(cotrain_conf)
        if self.submit_config.get_job_config("conf_prefix"):
            porsche_confs["conf_prefix"] = self.submit_config.get_job_config("conf_prefix") # E.g., /entry/mixrank_v1t_ppm/

        self.co_trainer = CoTrainer(self.task_id, project_path, porsche_confs, context)
        self.main_training_config = self.co_trainer.training_configs[0]

        # -------------------------- Save conf_fg to ckpt_dir -------------------------- #
        if self.task_id == 0:
            fg_conf_content = open(self.co_trainer.fg_conf_path, 'r').read()

            ckpt_dir = self.submit_config.get_job_config("cluster")["ckpt_dir"]
            if not file_io.file_exists(ckpt_dir):
                file_io.recursive_create_dir(ckpt_dir)

            file_io.write_string_to_file(os.path.join(ckpt_dir, 'fg.json'), fg_conf_content)


    def get_fg_confs(self):
        """
        To tell prada which fg confs to use.
        """
        confs = {}
        for model in self.co_trainer.models:
            confs[model.name] = model.fg.return_prada_feat_conf
        return confs

    def gen_features(self, batch_data):
        return self.co_trainer.cotrainer_gen_features(batch_data)

    def build_graph(self, context, features, feature_columns, label):
        self.co_trainer.build_col_model()
        from tensorflow.python.framework import ops

        self.context.get_model_ops().set_global_auc(self.co_trainer.models[0].total_auc)
        self.context.get_model_ops().set_current_auc(self.co_trainer.models[0].total_auc)

        # Focus one model of co-train, used to predict
        training_config = self.main_training_config
        self.hooks = []
        self.chief_only_hooks = []

        for index, model in enumerate(self.co_trainer.models):
            if training_config.predict is True and len(model.sample_trace_dict) > 0:
                sample_trace_hook = buildSampleTraceHook(odps_table="{}".format(training_config.predict_postfix),
                                                         odps_project="search_offline_dev",
                                                         snapshot_id=None if training_config.snapshot_id == "" else training_config.snapshot_id,
                                                         trace_ops=model.sample_trace_dict,
                                                         join_flag=True,
                                                         worker_index=context.get_task_id(),
                                                         trace_step=None,
                                                         trace_time=1,
                                                         model_name=model.name,
                                                         step=model.global_step)
                self.hooks.append(sample_trace_hook)
                context.add_hook(sample_trace_hook)

            if training_config.predict:
                gs_reset_hook = GlobalStepRestHook(global_step_reset=self.co_trainer.global_step_reset,
                                                   ckpt_dir=context.get_ckp_dir(),
                                                   workflow_id=context.get_properties().get("workflow_id"))
                self.chief_only_hooks.append(gs_reset_hook)
                context.add_chief_hook(gs_reset_hook)

            run_ops = [self.co_trainer.global_step]
            for choice_idx in range(len(self.co_trainer.probs)):
                train_op = self.co_trainer.co_learning_model.train_op_by_index(choice_idx)
                model = self.co_trainer.models[choice_idx]
                run_ops.extend([train_op, model.global_step, model.loss, model.metrics, model.label, model.tensor_to_print])

            # logging
            file_logger.info("Train.build_graph, run successfully!")

            return run_ops

    def run_train(self, context, mon_sess, task_id, thread_ind):
        if not self.main_training_config.predict:
            self.runTrain(mon_sess, task_id, thread_ind)
        else:
            self.runPredict(mon_sess, task_id, thread_ind)

    def run_predict(self, context, mon_sess, task_id, thread_ind):
        if self.main_training_config.predict:
            self.runPredict(mon_sess, task_id, thread_ind)

    def worker_finish_ratio(self, workernum):
        return len(set(self.finishedWorkers())) * 1.0 / workernum


    def runTrain(self, mon_sess, task_id, thread_ind):
        localcnt = 0
        while not mon_sess.should_stop():
            localcnt += 1
            model, train_op, choice_id = self.co_trainer.random_choose_model()
            feed_dict = {'training:0': False}

            try:
                run_ops = [self.co_trainer.global_step,
                           model.global_step,
                           model.loss,
                           model.metrics,
                           model.label,
                           model.tensor_to_print]

                # -------------- training, chief worker -------------- #
                if task_id == 0:
                    feed_dict.update({'training:0': False})
                    co_global_step, global_step, loss, metrics, labels, tensor_to_print = mon_sess.run(run_ops, feed_dict=feed_dict)

                    # logging
                    if len(tensor_to_print) > 0:
                    # if "debug" in self.submit_config.get_job_config("model_name") and len(tensor_to_print) > 0:
                        file_logger.info("############## Train.runTrain, global_step:{}, tensor_to_print ##############".format(co_global_step))
                        for tensor_name, value in tensor_to_print.items():
                            file_logger.info("Train.runTrain, tensor_name: {} & tensor_value: {}".format(tensor_name, value))

                # -------------- training, slave worker -------------- #
                else:
                    feed_dict.update({'training:0': True})
                    run_ops.append(train_op)
                    co_global_step, global_step, loss, metrics, labels, tensor_to_print, _ = mon_sess.run(run_ops, feed_dict=feed_dict)

                    # logging
                    if len(tensor_to_print) > 0:
                    # if "debug" in self.submit_config.get_job_config("model_name") and len(tensor_to_print) > 0:
                        file_logger.info("############## Train.runTrain, global_step:{}, tensor_to_print ##############".format(co_global_step))
                        for tensor_name, value in tensor_to_print.items():
                            file_logger.info("Train.runTrain, tensor_name: {} & tensor_value: {}".format(tensor_name, value))

                # logging
                auc, totalauc = metrics['scalar/auc'], metrics['scalar/total_auc']
                if "debug" in self.submit_config.get_job_config("model_name"):
                    file_logger.info("Train.runTrain, local_cnt:{}, {}_Col_Global_Step:{}, Global_Step:{}, loss={}, auc={}, totalauc={}"
                                     .format(localcnt, model.model_name, str(co_global_step), str(global_step), str(loss), str(auc), str(totalauc)))

            except (ResourceExhaustedError, OutOfRangeError) as e:
                file_logger.info('Train.runTrain, got exception run : %s | %s' % (e, traceback.format_exc()))
                break
            except ConnectionError as e:
                file_logger.info('Train.runTrain, got exception run : %s | %s' % (e, traceback.format_exc()))
                break
            except Exception as e:
                file_logger.info('Train.runTrain, got exception run : %s | %s' % (e, traceback.format_exc()))
                break


    def runPredict(self, mon_sess, task_id, thread_ind):
        localcnt = 0

        while not mon_sess.should_stop():
            localcnt += 1
            model, train_op, choice_id = self.co_trainer.random_choose_model()

            try:
                run_ops = [self.co_trainer.global_step, model.global_step, self.co_trainer.global_step_add]
                co_global_step, global_step, _ = mon_sess.run(run_ops, feed_dict={'training:0': False})

            except (ResourceExhaustedError, OutOfRangeError) as e:
                file_logger.info('Train.runTrain, got exception run : %s | %s' % (e, traceback.format_exc()))
                break
            except ConnectionError as e:
                file_logger.info('Train.runTrain, got exception run : %s | %s' % (e, traceback.format_exc()))
                break
            except Exception as e:
                file_logger.info('Train.runTrain, got exception run : %s | %s' % (e, traceback.format_exc()))
                break


if __name__ == "__main__":
    Train().start()
