import tensorflow as tf

from utils import util


class ModelConfig(object):
    """Wrapper class for model hyperparameters."""

    def __init__(self, **kwargs):
        """Sets the default model hyperparameters."""
        self.use_mm_residual = False
        self.multimodal_emb_share = True
        self.use_seq_dot = False
        self.multimodal_projection_share = False
        self.use_multimodal = False
        self.use_multimodal_deepset = False
        self.use_origin_mm = False

        # Number of hidden units after user/query/item & user/query/ui.
        self.dnn_hidden_units = [1648, 1336, 976, 664, 88]
        self.bias_dnn_hidden_units = [528, 336, 176, 40]
        self.update_dnn_hidden_units = [32, 1]
        self.multimodal_dnn_hidden_units = [256,256]

        self.task_hidden_units = [64]
        self.representation_hidden_units = [512, 256]

        self.image_table_name = "odps://search_offline/tables/pict_vgg_4096_feature_table/ds=20190723"
        self.use_image_server = False

        self.ui_pos = -1

        # options as: [relu|tanh|lrelu], use relu if not supported. Used in model_ops/utils.py:getActivationFunctionOp
        self.activation_op = "lrelu"

        self.ps_num = 1

        try:
            self.is_training = tf.get_default_graph().get_tensor_by_name("training:0")
        except KeyError:
            self.is_training = tf.placeholder(tf.bool, name="training")

        # restore embedding
        self.embedding_checkpoint_dir = None
        self.mmoe_checkpoint_dir = None
        self.dnn_checkpoint_dir = None
        self.atten_checkpoint_dir = None

        # restore embedding
        self.warmstart = False
        self.warmstart_seq = True
        self.warmstart_main_net = True
        self.warmstart_bias_net = True
        self.warmstart_main_logits_layer = True
        self.warmstart_bias_logits_layer = True
        self.warmstart_seq_logits_layer = True
        self.warmstart_bias_weight = True
        self.warmstart_optimize_layer = True
        self.warmstart_pvexpose_seq = True
        self.not_warmstart_seq_list = []
        self.exclude_emb = []

        self.warmstart_additional_main_net = True
        self.warmstart_additional_bias_net = True
        self.warmstart_additional_main_logits_layer = True
        self.warmstart_additional_bias_logits_layer = True
        self.warmstart_additional_bias_weight = True
        self.warmstart_additional_optimize_layer = True

        self.gate_hidden_units = []



        self.__dict__.update(kwargs)
        self.cvt_func_map = dict([(k, util.str2typefunc(v)) for k, v in self.__dict__.items() if k != 'cvt_func_map'])

    def __str__(self):
        return str(self.__dict__)

    def updateFromStrMap(self, str2strmap):
        for k, v in str2strmap.items():
            if k in self.cvt_func_map:
                newv = self.cvt_func_map[k](v)
                print 'ModelConfig update %s from %s to %s' % (str(k), str(self.__dict__[k]), str(newv))
                self.__dict__.update({k: newv})


class TrainingConfig(object):
    """Wrapper class for training hyperparameters."""

    def __init__(self, task_id, **kwargs):
        """Sets the default training hyperparameters."""
        # add new
        self.do_diff = False
        self.seq_process_type = 'mean'
        self.atten_columns = 'item_columns'
        self.use_deepset = False
        self.deepset_lb=0.2
        self.deepset_nbins=64

        #ltr
        self.ltr_price_t = 1.0
        self.price_model = 1.0
        self.qzt_weight = 0.05
        self.gmv_weight = 2.0
        self.qzt_loss_w = 0.0
        self.pay_weight = 1.0
        self.bid_w = 0.0
        self.qzt_pay_w = 1.0
        self.qzt_gmv_w = 1.0
        self.change_bid = False
        self.monotonicity_w = 1.0

        # runtime env var
        self.task_id = task_id
        self.worker_num = 1

        self.single_loss = False
        self.is_hit_eval = False

        # Model Type Used
        self.model_type = 'baseline_seqatt'
        self.model_name = "CTR"
        self.share_name = None
        self.cart_init = False
        self.keep_prob = 1.0
        self.drop_out = False

        self.emb_trainable = True
        self.bucketize_emb_trainable = False
        self.trainable_emb = []
        self.fix_emb = []

        # Read Data Table
        self.table_project = 'search_offline'
        self.table_name = 'lsc_log_wide_wdlfg_ctr'
        self.eval_table_name = None

        self.orc_reader = True
        self.reader = 'odps'

        # Optimizer for training the model.
        self.optimizer = "AdagradDecayV2"
        self.initial_accumulator_value = 0.1
        self.optimizer_use_lock = False

        # Learning rate for the initial phase of training.
        self.initial_learning_rate = 0.01

        # learning rate cold start -- start after create new model
        self.lrcs_init_lr = 0.001
        self.lrcs_init_step = 1000000
        self.use_lr_cs = False
        self.lr_decay_rate = 0.2
        self.lr_decay_periods = 1e7

        # Params for AdagradDecayOptimizer
        self.decay_step = 5000000
        self.decay_rate = 0.99999999

        # Init
        self.init_op = "zero"  # [constant zero xavier]
        self.constant_init = 0.0001

        self.main_var = 0.
        self.bias_var = 0.

        self.rest_empty_feat = ['week', 'clock', 'ui_pos', 'rec_type']

        self.reset_features_user = ['user_seller_avg_st_90', 'user_seller_avg_st_180', 'user_seller_collect_90',
                                    'user_seller_collect_180', "cate_item_pv_30", "cate_item_ipv_30",
                                    "cate_item_pay_30",
                                    "cate_item_cart_30", "cate_item_fav_30", "cate_item_st_30", "cate_item_avg_st_30"]
        self.reset_features_item = []

        self.reset_seq_features = []

        self.mmoe_streaming_cvr = False

        # dnn learning reg
        self.dnn_l2_reg = 1e-6  # 0.0005 0.0001 0.00001

        # If not None, clip gradients to this value.
        self.clip_gradients = 5.0

        # How many model checkpoints to keep.
        self.need_save_ckpt = True
        self.max_checkpoints_to_keep = 10
        self.save_checkpoint_secs = 3600
        self.save_summaries_steps = 5000

        self.train_parts = ["20180120", "20180121", "20180122"]
        self.eval_parts = ["20180123"]

        # Metrics related
        self.auc_reset_step = 500000  # positive numbers related

        # save_dir
        self.save_dir = ''
        self.restore_versions = False
        self.gs_init = 0

        self.share_seq = True

        # model partition size in bytes
        self.embedding_partitino_size = 4 * 1024 * 1024
        self.dnn_partition_size = 64 * 1024

        # Model Evaluation
        self.predict = False
        self.gs_predict = True
        self.predict_postfix = 'predict'
        self.odps_user = 'lingyun'
        self.cotrain_focus_one = 'CTR'
        self.max_predict_steps = 1000
        self.max_predict_global_steps = 1000000

        # staged
        self.use_staged = False

        # embedding variable
        self.embedding_variable = True
        self.steps_to_live = 10000000
        self.qi_steps_to_live = 1000000

        # self.gauc = ['queryseg_norm_d', 'usernick_d']
        self.gauc = []

        # for MMOE
        self.expert_num = 2
        self.moe_top_k = 1
        self.expert_atten = False
        self.gate_columns = []
        self.gate_loss_w = 0.1
        self.gate_columns = ['gate_columns']
        self.aspect_amplifier = 2
        self.class_list = ["qac", "non_qac"]

        ## delay cvr
        self.streaming_label = False
        self.sixhour_label = False
        self.loss_type = ""
        self.streaming_odl = False
        self.label_with_yushou = False
        self.act_label = False
        self.sending_all_variables = False

        self.npu_cal_data = True

        self.fix_partital_embedding = False
        self.fix_embeddings = []

        # rank loss exp
        self.ce_loss = False
        self.iw_loss = False
        self.cl_loss = False
        self.rank_pos_logit_tau = 1.0
        self.rank_neg_logit_tau = 1.0
        self.cart_rank_loss = False
        self.cart_rank_loss_new = False
        self.cart_rank_loss_w = 1.0
        self.rank_loss_mask = ""
        self.cvr_rank_loss_type = "v1"
        self.rank_loss_w = 1.0
        self.listwise_loss_w = 1.0
        self.price_rank_loss_w = 0.0
        self.ce_loss_w = 1.0
        self.mixing_ratio = 0.5

        # self training
        self.self_training = False
        self.pseudo_loss_w = 0.1

        # train var config
        self.train_var_config = 'all'

        # seq rank mask
        self.seq_rand_mask_prob = 0.0

        # l1
        self.l1_sample_weight = 1.0

        # stacking
        self.stacking_output = False

        # gtx cart
        self.gtx_cart = False

        # ipw
        self.ipw = False
        self.ipw_bound = 1e-6
        self.ipw_loss_w = 1.0

        # Squeeze-and-Excitation
        self.use_se_module = False

        # calibration for stacking
        self.use_calibration = False
        self.calib_name = ''
        self.stacking_odl = False
        self.calib_param = "7.00e-05&6.01e-05^7.64e-05&6.09e-05^8.33e-05&6.25e-05^9.09e-05&6.48e-05^9.92e-05&6.78e-05^1.08e-04&7.16e-05^1.18e-04&7.62e-05^1.29e-04&8.16e-05^1.41e-04&8.79e-05^1.53e-04&9.52e-05^1.67e-04&1.04e-04^1.82e-04&1.13e-04^1.99e-04&1.24e-04^2.17e-04&1.36e-04^2.37e-04&1.50e-04^2.59e-04&1.66e-04^2.82e-04&1.83e-04^3.08e-04&2.03e-04^3.36e-04&2.24e-04^3.66e-04&2.49e-04^4.00e-04&2.76e-04^4.36e-04&3.06e-04^4.76e-04&3.40e-04^5.19e-04&3.77e-04^5.66e-04&4.18e-04^6.18e-04&4.64e-04^6.74e-04&5.14e-04^7.35e-04&5.70e-04^8.02e-04&6.31e-04^8.75e-04&6.99e-04^9.55e-04&7.73e-04^1.04e-03&8.55e-04^1.14e-03&9.45e-04^1.24e-03&1.04e-03^1.35e-03&1.15e-03^1.48e-03&1.27e-03^1.61e-03&1.40e-03^1.76e-03&1.54e-03^1.92e-03&1.70e-03^2.09e-03&1.87e-03^2.28e-03&2.06e-03^2.49e-03&2.26e-03^2.72e-03&2.49e-03^2.96e-03&2.73e-03^3.23e-03&3.00e-03^3.53e-03&3.30e-03^3.85e-03&3.62e-03^4.20e-03&3.97e-03^4.58e-03&4.35e-03^5.00e-03&4.77e-03^5.45e-03&5.23e-03^5.95e-03&5.73e-03^6.49e-03&6.28e-03^7.08e-03&6.87e-03^7.72e-03&7.53e-03^8.42e-03&8.24e-03^9.19e-03&9.02e-03^1.00e-02&9.86e-03^1.09e-02&1.08e-02^1.19e-02&1.18e-02^1.30e-02&1.29e-02^1.42e-02&1.41e-02^1.55e-02&1.54e-02^1.69e-02&1.69e-02^1.84e-02&1.84e-02^2.01e-02&2.01e-02^2.20e-02&2.20e-02^2.40e-02&2.40e-02^2.61e-02&2.62e-02^2.85e-02&2.86e-02^3.11e-02&3.12e-02^3.39e-02&3.41e-02^3.70e-02&3.72e-02^4.04e-02&4.06e-02^4.41e-02&4.43e-02^4.81e-02&4.83e-02^5.25e-02&5.27e-02^5.72e-02&5.74e-02^6.24e-02&6.26e-02^6.81e-02&6.83e-02^7.43e-02&7.45e-02^8.11e-02&8.12e-02^8.85e-02&8.86e-02^9.65e-02&9.66e-02^1.05e-01&1.05e-01^1.15e-01&1.15e-01^1.25e-01&1.25e-01^1.37e-01&1.37e-01^1.49e-01&1.49e-01^1.63e-01&1.63e-01^1.78e-01&1.77e-01^1.94e-01&1.94e-01^2.11e-01&2.11e-01^2.31e-01&2.30e-01^2.52e-01&2.51e-01^2.75e-01&2.74e-01^2.99e-01&2.99e-01^3.27e-01&3.26e-01^3.56e-01&3.55e-01^3.89e-01&3.87e-01"

        self.price_level_scale_weight = 100
        self.ctr_param = 1.15
        self.cvr_param = 1.1
        self.use_ctr_param = False
        self.use_cvr_param = False
        self.price_level_blocks = ["price_match_score", "price_match_score_reweight", "price_level_diff"]
        # adam optimizer
        self.adam_beta1 = 0.9
        self.adam_beta2 = 0.999
        self.adam_sparse = False

        # aee parameters
        self.aspect_name = "is_cqac"
        self.use_masked_attention = True
        self.maee_stop_gradient = False
        self.maee_rank_loss = False

        self.use_formula_calib = False

        self.update_net_stop_gradient = True

        # custom para
        self.reset_step_one = False
        self.reset_step_one_features = []

        self.is_qc_stacking = False
        self.use_bias_weight = False

        # Update other configuration parameters.
        self.__dict__.update(kwargs)
        # Know How to Convert from String
        self.cvt_func_map = dict([(k, util.str2typefunc(v)) for k, v in self.__dict__.items()])

    def __str__(self):
        return str(self.__dict__)

    def updateFromStrMap(self, str2strmap):
        for k, v in str2strmap.items():
            if k in self.cvt_func_map:
                newv = self.cvt_func_map[k](v)
                print 'TraingConfig update %s from %s to %s' % (str(k), str(self.__dict__[k]), str(newv))
                self.__dict__.update({k: newv})

                if k == "multi_aspect_list":
                    self.multi_class_list = []
                    self.multi_class_value_list = []
                    self.default_multi_aspect_value_list = []
                    print 'TraingConfig update multi_aspect_list to %s' % (str(newv))

                    for aspect in newv:
                        self.multi_class_list.append(self.maee_config("class_list", aspect))
                        self.multi_class_value_list.append(self.maee_config("class_value_list", aspect))
                        self.default_multi_aspect_value_list.append(self.maee_config("default_value_list", aspect))
                    print 'TraingConfig update multi_class_list to %s' % (str(self.multi_class_list))
                    print 'TraingConfig update multi_class_value_list to %s' % (str(self.multi_class_value_list))
                    print 'TraingConfig update default_multi_aspect_value_list to %s' % (str(self.default_multi_aspect_value_list))
                    self.__dict__.update({"multi_aspect_list": newv})
                    self.__dict__.update({"multi_class_list": self.multi_class_list})
                    self.__dict__.update({"multi_class_value_list": self.multi_class_value_list})
                    self.__dict__.update({"default_multi_aspect_value_list": self.default_multi_aspect_value_list})

    def maee_config(self, name, key):
        if name == "class_list":
            config = {
                "id_gender": ["F", "M", "_"],
                "query_cluster": ["1", "2", "3", "4", "5", "6", "7", "8", "0"],
                "userage_d": ["1", "2", "3", "4", "5", "6", "7", "8", "0"],
                "pp_level": ["2", "3", "4", "5", "1"]
            }
            return config[key]
        elif name == "class_value_list":
            config = {
                "id_gender": [["F"], ["M"], ["_"]],
                "query_cluster": [["1"], ["2"], ["3"], ["4"], ["5"], ["6"], ["7"], ["8"], ["0"]],
                "userage_d": [["1"], ["2"], ["3"], ["4"], ["5"], ["6"], ["7"], ["8"], ["0"]],
                "pp_level": [["2"], ["3"], ["4"], ["5"], ["1.1", "1.2", "1.3", "1.4", "1.5"]]
            }
            return config[key]
        elif name == "default_value_list":
            config = {
                "id_gender": "_",
                "query_cluster": "0",
                "userage_d": "0",
                "pp_level": "1.1"
            }
            return config[key]
        else:
            return ""
