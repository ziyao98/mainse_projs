from config.configuration import ModelConfig, TrainingConfig
from config.configuration_seq import ModelConfigSeq
from fg.feature_generator import FeatureGenerator
from fg.feature_generator_seq import FeatureGeneratorSeq
from fg.model_column import ModelColumn
from fg.model_column_seq import ModelColumnSeq
from model_ops.tflog import tflogger as logging

BASE_MODELS = ['baseline', 'base_two_tower', 'base_stacking', 'base_stacking_yyz', 'base_mixrank_value_model_ctr', 'base_mixrank_value_model_cvr', 'base_mixrank_value_model_ctr_bias', 'base_mixrank_value_model_cvr_bias', 'base_mixrank_pairwise_ltr', 'base_mixrank_pairwise_ltr_batch_debug',
               'base_mixrank_pairwise_ltr_score', 'base_mixrank_pairwise_ltr_test3',
               'mixrank_pairwise_ltr_unified', 'base_mixrank_score_ltr', 'base_mixrank_score_ltr_test1', 'base_mixrank_score_ltr_test2','base_mixrank_score_ltr_base','base_mixrank_score_ltr_rn','base_mixrank_score_ltr_test1_pay', 'base_mixrank_score_ltr_vp', 'base_mixrank_score_ltr_test3','base_mixrank_value_model_cvr_presale']
SEQ_MODELS = [
  'base_two_tower_seq', 'base_stacking_vb_seq', 'base_mixrank_value_model_seq_ctr', 'base_mixrank_value_model_seq_cvr','base_mixrank_score_ltr_rn_seq',
  'base_mixrank_value_model_seq_ctr_fix', 'base_mixrank_value_model_seq_cvr_fix','base_mixrank_value_model_seq_cvr_fix2',
  'base_mixrank_value_model_seq_ctr_slot', 'base_mixrank_value_model_seq_cvr_slot',
  'base_mixrank_score_ltr_rn_seq_vb','mixrank_value_model_seq_cvr_mm','mixrank_value_model_seq_ctr_mm','mixrank_value_model_seq_deepset_ctr',
  'mixrank_value_model_seq_deepset_cvr','mixrank_value_model_seq_ctr_mm_weight','mixrank_value_model_seq_cvr_mm_weight'
]

def get_training_config(task_id, init_confs, context):
  training_config = TrainingConfig(
    task_id=task_id, worker_num=int(context.get_worker_num()), save_dir=context.get_ckp_dir())
  training_config.updateFromStrMap(init_confs)
  if not training_config.need_save_ckpt:
    training_config.save_checkpoint_secs = None
  return training_config

def get_mc_or_none(project_path, init_confs, training_config, mc=None):
  if mc is not None:
    return mc
  mc_conf_path = project_path + init_confs["mc_prefix"] + init_confs["mcconf"]
  if training_config.model_type.lower() in BASE_MODELS:
    return ModelColumn(mc_conf_path)
  if training_config.model_type.lower() in SEQ_MODELS:
    return ModelColumnSeq(mc_conf_path)
  return None

def get_fg_or_none(project_path, init_confs, training_config, model_config, mc):
  fg_conf_path = project_path + init_confs["fg_prefix"] + init_confs["fgconf"]
  if training_config.model_type.lower() in BASE_MODELS:
    return FeatureGenerator(fg_conf_path, model_config, mc, training_config)
  elif training_config.model_type.lower() in SEQ_MODELS:
    return FeatureGeneratorSeq(fg_conf_path, model_config, mc, training_config)
  return None

def get_model_config_or_none(training_config, context):
  if training_config.model_type.lower() in BASE_MODELS:
    return ModelConfig(ps_num=context.get_ps_num())
  if training_config.model_type.lower() in SEQ_MODELS:
    return ModelConfigSeq(ps_num=context.get_ps_num())
  return None

def getMC(task_id, project_path, init_confs, context):
  training_config = get_training_config(task_id, init_confs, context)
  mc = get_mc_or_none(project_path, init_confs, training_config)
  if mc is None:
    raise RuntimeError("Training Config Unknown model_type = {}".format(str(training_config.model_type)))
  return mc

def getConfig(task_id, project_path, init_confs, context, mc=None):
  training_config = get_training_config(task_id, init_confs, context)

  model_config = get_model_config_or_none(training_config, context)
  if model_config is None:
    raise RuntimeError("Model config Unknown model_type = {}".format(str(training_config.model_type)))
  # Updates model_config
  model_config.updateFromStrMap(init_confs)
  logging.info('[model_config]:{}'.format(str(model_config)))
  if model_config.dnn_checkpoint_dir is None:
    model_config.dnn_checkpoint_dir = model_config.embedding_checkpoint_dir

  mc = get_mc_or_none(project_path, init_confs, training_config, mc=mc)
  if mc is None:
    raise RuntimeError("Training Config Unknown model_type = {}".format(str(training_config.model_type)))

  fg = get_fg_or_none(project_path, init_confs, training_config, model_config, mc)
  if fg is None:
    raise RuntimeError("Fg Unknown model_type = {}".format(str(training_config.model_type)))
  return training_config, model_config, fg, mc

def getModel(training_config, model_config, fg, mc):
  if training_config.model_type.lower() == 'baseline':
    from rank_model.base_model import BaseModel as UsingModel
  elif training_config.model_type.lower() == 'base_two_tower':
    from rank_model.base_two_tower import BaseTwoTower as UsingModel
  elif training_config.model_type.lower() == 'base_two_tower_seq':
    from rank_model.base_two_tower_seq import BaseTwoTowerSeq as UsingModel
  elif training_config.model_type.lower() == 'base_stacking':
    from rank_model.base_stacking import BaseStacking as UsingModel
  elif training_config.model_type.lower() == 'base_stacking_yyz':
    from rank_model.base_stacking_yyz import BaseStackingY as UsingModel
  elif training_config.model_type.lower() == 'base_stacking_vb_seq':
    from rank_model.base_stacking_vb_seq import BaseStackingVbSeq as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_ctr':
    from rank_model.base_mixrank_value_model_ctr import MixRankValueModelCtr as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_cvr':
    from rank_model.base_mixrank_value_model_cvr import MixRankValueModelCvr as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_ctr_bias':
    from rank_model.base_mixrank_value_model_ctr_bias import MixRankValueModelCtrBias as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_cvr_bias':
    from rank_model.base_mixrank_value_model_cvr_bias import MixRankValueModelCvrBias as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_pairwise_ltr':
    from rank_model.base_mixrank_pairwise_ltr import MixRankLtrModel as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_pairwise_ltr_batch_debug':
    from rank_model.base_mixrank_pairwise_ltr_batch_debug import MixRankLtrDebug as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_pairwise_ltr_test3':
    from rank_model.base_mixrank_pairwise_ltr_test3 import MixRankLtrModelTest3 as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr':
    from rank_model.base_mixrank_score_ltr import MixrankScoreLtr as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_test1':
    from rank_model.base_mixrank_score_ltr_test1 import MixrankScoreLtrTest1 as UsingModel 
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_test2':
    from rank_model.base_mixrank_score_ltr_test2 import MixrankScoreLtrTest2 as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_base':
    from rank_model.base_mixrank_score_ltr_base import MixrankScoreLtrBase as UsingModel 
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_rn':
    from rank_model.base_mixrank_score_ltr_rn import MixrankScoreLtrRn as UsingModel 
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_test1_pay':
    from rank_model.base_mixrank_score_ltr_test1_pay import MixrankScoreLtrTest1P as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_vp':
    from rank_model.base_mixrank_score_ltr_vp import MixrankScoreLtrVp as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_test3':
    from rank_model.base_mixrank_score_ltr_test3 import MixrankScoreLtrTest3 as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_ctr':
    from rank_model.base_mixrank_value_model_seq_ctr import MixRankValueModelSeqCtr as UsingModel 
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_cvr':
    from rank_model.base_mixrank_value_model_seq_cvr import MixRankValueModelSeqCvr as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_cvr_presale':
    from rank_model.base_mixrank_value_model_cvr_presale import MixRankValueModelCvrP as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_rn_seq':
    from rank_model.base_mixrank_score_ltr_rn_seq import MixrankScoreLtrRnSeq as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_ctr_fix':
    from rank_model.base_mixrank_value_model_seq_ctr_fix import MixRankValueModelSeqCtrFix as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_cvr_fix':
    from rank_model.base_mixrank_value_model_seq_cvr_fix import MixRankValueModelSeqCvrFix as UsingModel 
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_cvr_fix2':
    from rank_model.base_mixrank_value_model_seq_cvr_fix2 import MixRankValueModelSeqCvrFix2 as UsingModel 
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_cvr_slot':
    from rank_model.base_mixrank_value_model_seq_cvr_slot import MixRankValueModelSeqCvrSlot as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_value_model_seq_ctr_slot':
    from rank_model.base_mixrank_value_model_seq_ctr_slot import MixRankValueModelCtrSeqSlot as UsingModel
  elif training_config.model_type.lower() == 'base_mixrank_score_ltr_rn_seq_vb':
    from rank_model.base_mixrank_score_ltr_rn_seq_vb import MixrankScoreLtrRnSeqVb as UsingModel
  elif training_config.model_type.lower() == 'mixrank_value_model_seq_ctr_mm':
    from rank_model.mixrank_value_model_seq_ctr_mm import MixRankValueModelSeqCtrMm as UsingModel
  elif training_config.model_type.lower() == 'mixrank_value_model_seq_cvr_mm':
    from rank_model.mixrank_value_model_seq_cvr_mm import MixRankValueModelSeqCvrMm as UsingModel
  elif training_config.model_type.lower() == 'mixrank_value_model_seq_deepset_ctr':
    from rank_model.mixrank_value_model_seq_deepset_ctr import MixRankValueModelSeqDeepsetCtr as UsingModel
  elif training_config.model_type.lower() == 'mixrank_value_model_seq_deepset_cvr':
    from rank_model.mixrank_value_model_seq_deepset_cvr import MixRankValueModelSeqDeepsetCvr as UsingModel
  elif training_config.model_type.lower() == 'mixrank_value_model_seq_ctr_mm_weight':
    from rank_model.mixrank_value_model_seq_ctr_mm_weight import MixRankValueModelSeqCtrMmWeight as UsingModel
  elif training_config.model_type.lower() == 'mixrank_value_model_seq_cvr_mm_weight':
    from rank_model.mixrank_value_model_seq_cvr_mm_weight import MixRankValueModelSeqCvrMmWeight as UsingModel

  else:
    raise RuntimeError("Model Unknown model_type = {}".format(training_config.model_type.lower()))

  return UsingModel(
    model_config=model_config,
    training_config=training_config,
    fg=fg,
    mc=mc,
    name=training_config.model_name
  )
