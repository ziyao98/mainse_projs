import copy
import logging
from collections import OrderedDict

from fg.model_column import ModelColumn

COLUMN_NAME = "column_name"


class ModelColumnSeq(ModelColumn):

  def __init__(self, conf_file_path):
    self.seq_column_block_dict = None
    self.seq_using_columns = None
    self.seq_using_columns_dict = None
    ModelColumn.__init__(self, conf_file_path)

  def get_seq_column_names_by_block_name(self, name):
    if name == 'query_cate_level1_seq' or name == 'query_leafcate_seq':
      d = self.seq_column_block_dict[name]
      r = []
      for k in d:
        if not k.endswith('rates'):
          r.append(k)
        else:
          logging.info('[ZY LOG] delete {}_rates'.format(name))
      logging.info('[ZY LOG] {}: '.format(name) + ','.join(r))
      return r
    else:
      return self.seq_column_block_dict[name]

  def seq_has_block(self, name):
    return self.seq_column_block_dict.has_key(name)

  def get_seq_context_column_names_by_block_name(self, name):
    return self.seq_context_column_block_dict[name]

  def get_seq_context_adfeat_column_names_by_block_name(self, name):
    return self.seq_context_adfeat_column_block_dict[name]

  def seq_context_has_block(self, name):
    return self.seq_context_column_block_dict.has_key(name)

  def seq_context_adfeat_has_block(self, name):
    return self.seq_context_adfeat_column_block_dict.has_key(name)

  def to_columns(self):
    self.column_block_dict = OrderedDict()
    self.seq_column_block_dict = OrderedDict()
    self.seq_context_column_block_dict = OrderedDict()
    self.seq_context_adfeat_column_block_dict = OrderedDict()
    using_columns = []
    seq_using_columns = []
    seq_using_columns_dict = {}
    for block_name, columns in self._config.items():
      column_list = []
      for column in columns:
        column_list.append(column[COLUMN_NAME])
      if (block_name.endswith('seq') or block_name.startswith(
          'longterm_seq') or "client_seq_max" in block_name or block_name.endswith('__context') or block_name.endswith(
        '__adfeat__context')) and ('length' not in block_name):
        if '__adfeat__context' in block_name:
          self.seq_context_adfeat_column_block_dict[block_name] = column_list
        elif '__context' in block_name:
          self.seq_context_column_block_dict[block_name] = column_list
        else:
          self.seq_column_block_dict[block_name] = column_list
        seq_using_columns += column_list
        block_name = block_name.split('__')[0]
        if seq_using_columns_dict.has_key(block_name):
          for column in column_list:
            if column in seq_using_columns_dict[block_name]:
              continue
            else:
              seq_using_columns_dict[block_name] += [column]
        else:
          seq_using_columns_dict[block_name] = copy.deepcopy(column_list)
      else:
        self.column_block_dict[block_name] = column_list
        using_columns += column_list
    self.using_columns = set(using_columns)
    self.seq_using_columns = set(seq_using_columns)
    self.seq_using_columns_dict = seq_using_columns_dict
