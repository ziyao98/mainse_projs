from collections import OrderedDict
from co_learning.co_learing_model import CoLearningModel



class MmoeLearningModel(CoLearningModel):
  def __init__(self, models):
    super(MmoeLearningModel, self).__init__(models)
    # set models_dict
    for model in models:
      model.models_dict = self.models_dict
      model.feature_model = self.models_dict['CTR']
      model.feature_model_name = 'CTR'

    self.models_dict['CVR'].is_loss_model = True
    self.models_dict['CTR'].is_feature_model = True

  def gen_features(self, batch_data):
    features = {}
    feature_columns = {}
    labels = {}

    for data_model_name in batch_data:
      for model_name, model in self.models_dict.iteritems():
        batch_data_list = batch_data[data_model_name]
        f, fc, l = model.gen_features(batch_data_list)
        features[model_name] = f
        feature_columns[model_name] = fc
        labels[model_name] = l
      return features, feature_columns, labels