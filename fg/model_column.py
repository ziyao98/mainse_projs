import json
from collections import OrderedDict

COLUMN_NAME = "column_name"


class ModelColumn:
  def __init__(self, conf_file_path):
    self.conf_file_path = conf_file_path
    self._config = None
    self.using_columns = None
    self.column_block_dict = None
    self.load()
    self.parse()

  def parse(self):
    self.to_columns()

  def get_column_names_by_block_name(self, name):
    return self.column_block_dict[name]

  def has_block(self, name):
    return self.column_block_dict.has_key(name)

  def to_columns(self):
    self.column_block_dict = OrderedDict()
    using_columns = []
    for block_name, columns in self._config.items():
      column_list = []
      for column in columns:
        column_list.append(column[COLUMN_NAME])
      self.column_block_dict[block_name] = column_list
      using_columns += column_list
    self.using_columns = set(using_columns)

  def load(self):
    with open(self.conf_file_path) as f:
      self._config = json.load(f)
