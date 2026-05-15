#-*- coding: utf-8 -*-

from Models.ConfFgMc.Configuration import ModelConfig, SeqModelConfig, TrainingConfig
from Models.ConfFgMc.FeatureGenerator import FeatureGenerator, SeqFeatureGenerator
from Models.ConfFgMc.ModelColumn import ModelColumn, SeqModelColumn

BASE_MODELS = []
SEQ_MODELS = ['mixrank_ctr_uvm_upgrade_ppv_mmoe_46m',
              'mixrank_ctr_uvm_upgrade_ipvpay_hiformer_132m',
              'mixrank_ctr_uvm_upgrade_ipvpay_fh_hiformer_132m',
              'mixrank_ctr_uvm_upgrade_ipvpay_fhv2_hiformer_132m',
              'mixrank_ctr_uvm_upgrade_ipvpay_gated_hiformer_152m',
              'mixrank_ctr_uvm_upgrade_debug',
              'mixrank_cvr_uvm_upgrade_hiformer_132m',
              'mixrank_cvr_uvm_upgrade_pay_hiformer_132m']

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("InitConfOps", "./InitConfOps.log")


def generate_configs(task_id, init_confs, context, mc=None):
    # --------------------------------- Get Training Config --------------------------------- #
    training_config = TrainingConfig(task_id=task_id,
                                     worker_num=int(context.get_worker_num()),
                                     save_dir=context.get_ckp_dir())
    training_config.update_conf(init_confs)

    if not training_config.need_save_ckpt:
        training_config.save_checkpoint_secs = None

    # --------------------------------- Get Model Config --------------------------------- #
    if training_config.model_type.lower() in BASE_MODELS:
        model_config = ModelConfig(ps_num=context.get_ps_num())
    elif training_config.model_type.lower() in SEQ_MODELS:
        model_config = SeqModelConfig(ps_num=context.get_ps_num())
    else:
        raise RuntimeError("Model config Unknown model_type: {}".format(str(training_config.model_type)))

    # Updates model_config
    model_config.update_conf(init_confs)

    # --------------------------------- Get Model Column --------------------------------- #
    if mc is None:
        mc_conf_path = init_confs['mc_conf_path']
        if training_config.model_type.lower() in BASE_MODELS:
            mc =  ModelColumn(mc_conf_path)
        elif training_config.model_type.lower() in SEQ_MODELS:
            mc =  SeqModelColumn(mc_conf_path)
        else:
            raise RuntimeError("Training Config Unknown model_type: {}".format(str(training_config.model_type)))

    # --------------------------------- Get Feature Generator --------------------------------- #
    fg_conf_path = init_confs['fg_conf_path']
    if training_config.model_type.lower() in BASE_MODELS:
        fg =  FeatureGenerator(fg_conf_path, model_config, mc, training_config)
    elif training_config.model_type.lower() in SEQ_MODELS:
        fg =  SeqFeatureGenerator(fg_conf_path, model_config, mc, training_config)
    else:
        raise RuntimeError("Fg Unknown model_type: {}".format(str(training_config.model_type)))

    return training_config, model_config, fg, mc


def get_model(training_config, model_config, fg, mc):
    if training_config.model_type.lower() == 'mixrank_ctr_uvm_upgrade_debug':
        from Models.UserDefinedModel.MixrankCtrUvmUpgradeDebug import MixrankCtrUvmUpgradeDebug as UsingModel
    elif training_config.model_type.lower() == 'mixrank_ctr_uvm_upgrade_ppv_mmoe_46m':
        from Models.UserDefinedModel.MixrankCtrUvmUpgradePpvMmoe46M import MixrankCtrUvmUpgradePpvMmoe46M as UsingModel
    elif training_config.model_type.lower() == 'mixrank_ctr_uvm_upgrade_ipvpay_hiformer_132m':
        from Models.UserDefinedModel.MixrankCtrUvmUpgradeIpvPayHiformer132M import MixrankCtrUvmUpgradeIpvPayHiformer132M as UsingModel
    elif training_config.model_type.lower() == 'mixrank_ctr_uvm_upgrade_ipvpay_fh_hiformer_132m':
        from Models.UserDefinedModel.MixrankCtrUvmUpgradeIpvPayFhHiformer132M import MixrankCtrUvmUpgradeIpvPayFhHiformer132M as UsingModel
    elif training_config.model_type.lower() == 'mixrank_ctr_uvm_upgrade_ipvpay_fhv2_hiformer_132m':
        from Models.UserDefinedModel.MixrankCtrUvmUpgradeIpvPayFhV2Hiformer132M import MixrankCtrUvmUpgradeIpvPayFhV2Hiformer132M as UsingModel
    elif training_config.model_type.lower() == 'mixrank_ctr_uvm_upgrade_ipvpay_gated_hiformer_152m':
        from Models.UserDefinedModel.MixrankCtrUvmUpgradeIpvPayGatedHiformer152M import MixrankCtrUvmUpgradeIpvPayGatedHiformer152M as UsingModel
    elif training_config.model_type.lower() == 'mixrank_cvr_uvm_upgrade_hiformer_132m':
        from Models.UserDefinedModel.MixrankCvrUvmUpgradeHiformer132M import MixrankCvrUvmUpgradeHiformer132M as UsingModel
    elif training_config.model_type.lower() == 'mixrank_cvr_uvm_upgrade_pay_hiformer_132m':
        from Models.UserDefinedModel.MixrankCvrUvmUpgradePayHiformer132M import MixrankCvrUvmUpgradePayHiformer132M as UsingModel
    else:
        raise RuntimeError("Unknown model type: {}".format(training_config.model_type.lower()))

    return UsingModel(model_config=model_config,
                      training_config=training_config,
                      fg=fg,
                      mc=mc,
                      name=training_config.model_name)