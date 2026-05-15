#-*- coding: utf-8 -*-
import json
import numpy as np
from Ops import InitConfOps
from Models.CoLearning.CoLearningModel import CoLearningModel

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("CoTrainer", "./CoTrainer.log")


class CoTrainer(object):
    def __init__(self, task_id, project_path, porsche_confs, context):
        self.task_id = task_id
        self.project_path = project_path
        self.porsche_confs = porsche_confs
        self.context = context

        self.fg_conf_path = ""
        self.training_configs = []
        self.model_configs = []
        self.fgs = []
        self.mcs = []
        self.models = []
        self.probs = []
        self.co_learning_model = None

        # --------------------------------- Generate the configurations --------------------------------- #
        # E.g. of path, ....../search_model/entry/mixrank_v1t_ppm/conf_task.json
        with open(project_path + self.__get_conf_prefix() + porsche_confs["cotrain_conf"]) as f:
            # An example of conf_task
            #
            # {
            #   "comment":"main search mix rank value ctr model",
            #   "sources":[
            #     {
            #       "mc_conf":"conf_mc.json",
            #       "auc_reset_step":"50000",
            #       "model_name":"CTR",
            #       "initial_learning_rate":0.01,
            #       "fg_conf":"conf_fg.json",
            #       "prob":"1"
            #     }
            #   ]
            # }
            conf_task = json.load(f)
        conf_task_sources = conf_task["sources"]

        # E.g., ....../search_model/entry/mixrank_v1t_ppm/conf_fg.json
        self.fg_conf_path = self.project_path + self.__get_conf_prefix() + conf_task_sources[0]["fg_conf"]

        for task_id, source in enumerate(conf_task_sources):
            initial_conf = dict()
            initial_conf['mc_conf_path'] = self.project_path + self.__get_conf_prefix() + source["mc_conf"]
            initial_conf['fg_conf_path'] = self.project_path + self.__get_conf_prefix() + source["fg_conf"]
            initial_conf.update(source)
            initial_conf.update(self.porsche_confs)

            training_config, model_config, fg, mc = InitConfOps.generate_configs(self.task_id,
                                                                                 initial_conf,
                                                                                 self.context)
            if training_config.predict is True and training_config.cotrain_focus_one != training_config.model_name:
                continue
            self.training_configs.append(training_config)
            self.model_configs.append(model_config)
            self.fgs.append(fg)
            self.mcs.append(mc)
            self.probs.append(float(source["prob"]))

            cur_model = InitConfOps.get_model(training_config, model_config, fg, mc)
            self.models.append(cur_model)

        # logging
        if len(self.training_configs) == 0:
            raise RuntimeError("CoTrainer.__init__, no models are found.")

        # --------------------------------- Construct the models --------------------------------- #
        self.co_learning_model = CoLearningModel(models=self.models)
        self.probs = [x / np.sum(self.probs) for x in self.probs]


    def __get_conf_prefix(self):
        if not self.porsche_confs or "conf_prefix" not in self.porsche_confs:
            raise RuntimeError("conf_prefix is not found.")
        return self.porsche_confs["conf_prefix"]


    def cotrainer_gen_features(self, batch_data):
        return self.co_learning_model.col_model_gen_features(batch_data)


    def build_col_model(self):
        self.co_learning_model.build_col_model()


    def random_choose_model(self):
        choice_idx = np.random.choice(len(self.probs), p=self.probs)
        train_op = self.co_learning_model.train_op_by_index(choice_idx)
        return self.models[choice_idx], train_op, choice_idx


    @property
    def global_step(self):
        return self.co_learning_model.global_step


    @property
    def global_step_add(self):
        return self.co_learning_model.global_step_add


    @property
    def global_step_reset(self):
        return self.co_learning_model.global_step_reset
