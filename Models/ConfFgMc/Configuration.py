#-*- coding: utf-8 -*-
import tensorflow as tf

from Utils import BasicUtils


class ModelConfig(object):
    def __init__(self, **kwargs):
        self.ps_num = 1
        self.activation_op = "lrelu"

        try:
            self.is_training = tf.get_default_graph().get_tensor_by_name("training:0")
        except KeyError:
            self.is_training = tf.placeholder(tf.bool, name="training")

        # Load the configs
        self.__dict__.update(kwargs)
        self.type_convert_funcs = dict([(k, BasicUtils.gen_type_convert_funcs(v)) for k, v in self.__dict__.items() if k != 'type_convert_funcs'])

    def __str__(self):
        return str(self.__dict__)

    def update_conf(self, conf_dict):
        for k, v in conf_dict.items():
            if k in self.type_convert_funcs:
                new_v = self.type_convert_funcs[k](v)
                self.__dict__.update({k: new_v})


class SeqModelConfig(ModelConfig):
    def __init__(self, **kwargs):
        super(SeqModelConfig, self).__init__(**kwargs)

        self.atten_mode = "ln"

        # Update other configuration parameters.
        self.__dict__.update(kwargs)
        self.cvt_func_map = dict([(k, BasicUtils.gen_type_convert_funcs(v)) for k, v in self.__dict__.items() if k != 'type_convert_funcs'])


class TrainingConfig(object):
    def __init__(self, task_id, **kwargs):
        self.task_id = task_id
        self.save_dir = ''
        self.worker_num = 10

        # Model Type Used
        self.model_type = 'baseline_seqatt'
        self.model_name = "CTR"
        self.share_name = None

        # Optimizer for training the model.
        self.optimizer = "AdagradDecayV2"

        # Learning rate for the initial phase of training.
        self.initial_learning_rate = 0.01

        # Params for AdagradDecayOptimizer
        self.decay_step = 5000000
        self.decay_rate = 0.99999999

        # Init
        self.init_op = "zero"  # [constant zero xavier]
        self.constant_init = 0.0001

        # dnn learning reg
        self.dnn_l2_reg = 1e-6  # 0.0005 0.0001 0.00001

        # If not None, clip gradients to this value.
        self.clip_gradients = 5.0

        # How many model checkpoints to keep.
        self.need_save_ckpt = True
        self.save_checkpoint_secs = 3600
        self.gs_init = 0

        # model partition size in bytes
        self.embedding_partitino_size = 4 * 1024 * 1024
        self.dnn_partition_size = 64 * 1024

        # Model Evaluation
        self.predict = False
        self.predict_postfix = 'predict'
        self.snapshot_id = ""
        self.cotrain_focus_one = 'CTR'

        # embedding variable
        self.embedding_variable = True
        self.steps_to_live = 20000000

        self.gauc = []

        # Load the configs
        self.__dict__.update(kwargs)
        self.type_convert_funcs = dict([(k, BasicUtils.gen_type_convert_funcs(v)) for k, v in self.__dict__.items()])

    def __str__(self):
        return str(self.__dict__)

    def update_conf(self, conf_dict):
        for k, v in conf_dict.items():
            if k in self.type_convert_funcs:
                new_v = self.type_convert_funcs[k](v)
                self.__dict__.update({k: new_v})
