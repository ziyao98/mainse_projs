from config.configuration import *


class ModelConfigSeq(ModelConfig):
  """Wrapper class for model hyperparameters."""

  def __init__(self, **kwargs):
    super(ModelConfigSeq, self).__init__(**kwargs)

    self.num_heads = 8
    self.seq_pooling = "atten"

    self.atten_mode = "ln"
    self.first_n_att_weight_report = 9

    self.time_aware = False

    self.adding_seq_cnn = False

    self.ffn = True
    self.add_pooling_layer = False

    # Update other configuration parameters.
    self.__dict__.update(kwargs)
    self.cvt_func_map = dict([(k, util.str2typefunc(v)) for k, v in self.__dict__.items() if k != 'cvt_func_map'])
