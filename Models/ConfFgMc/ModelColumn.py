#-*- coding: utf-8 -*-
import json
import copy
from collections import OrderedDict

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("ModelColumn", "./ModelColumn.log")

class ModelColumn:
    def __init__(self, mc_conf_path):
        self.mc_conf_path = mc_conf_path
        self._conf_mc = None
        self.using_no_seq_col_names = set()
        self.no_seq_block_to_col_names_dict = OrderedDict()

        with open(self.mc_conf_path) as f:
            self._conf_mc = json.load(f)
        self._parse_conf_mc()

        # logging
        file_logger.info("ModelColumn.__init__, self.mc_conf_path: {}".format(self.mc_conf_path))
        for block_name, column_names in self.no_seq_block_to_col_names_dict.items():
            file_logger.info("ModelColumn.__init__, self.no_seq_block_to_col_names_dict: {}, {}".format(block_name, column_names))

    def get_column_names_by_block_name(self, block_name):
        return self.no_seq_block_to_col_names_dict[block_name]

    def has_block(self, block_name):
        return self.no_seq_block_to_col_names_dict.has_key(block_name)

    def _parse_conf_mc(self):
        """
        Parse the conf_mc.json.

        Results:
            self.using_no_seq_col_names: {column_name1, column_name2, ...}
            self.no_seq_block_to_col_names_dict: {block_name1: [column_name1, column_name2, ...], block_name2: [column_name3, column_name4, ...]}
        """

        using_no_seq_col_names = []
        no_seq_block_to_col_names_dict = OrderedDict()

        for block_name, column_confs in self._conf_mc.items():
            column_name_list = [c["column_name"] for c in column_confs]
            using_no_seq_col_names += column_name_list

            if no_seq_block_to_col_names_dict.has_key(block_name):
                raise RuntimeError(".parse_conf_mc, duplicate block name: " + block_name)
            else:
                no_seq_block_to_col_names_dict[block_name] = copy.deepcopy(column_name_list)

        self.using_no_seq_col_names = set(using_no_seq_col_names)
        self.no_seq_block_to_col_names_dict = no_seq_block_to_col_names_dict



class SeqModelColumn(ModelColumn):
    def __init__(self, mc_conf_path):
        self.using_seq_col_names = set()
        self.seq_block_to_col_names_dict = OrderedDict()
        ModelColumn.__init__(self, mc_conf_path)

        # logging
        for seq_block_name, seq_col_names in self.seq_block_to_col_names_dict.items():
            file_logger.info("SeqModelColumn.__init__, self.seq_block_to_col_names_dict: {}, {}".format(seq_block_name, seq_col_names))

    def get_seq_column_names_by_block_name(self, block_name):
        return self.seq_block_to_col_names_dict[block_name]

    def has_seq_block(self, name):
        return self.seq_block_to_col_names_dict.has_key(name)

    def _parse_conf_mc(self):
        """
        Parse the conf_mc.json.

        Results:
            self.using_no_seq_col_names:                non-sequence column names, {column_name1, column_name2, ...}
            self.using_seq_col_names:                   sequence column names, {column_name1, column_name2, ...}
            self.no_seq_block_to_col_names_dict:        non-seq block to column names map, {block_name1: [column_name1, column_name2, ...], block_name2: [column_name3, column_name4, ...]}
            self.seq_block_to_col_names_dict,           seq block to column names map, {block_name1: [column_name1, column_name2, ...], block_name2: [column_name3, column_name4, ...]}
        """
        using_no_seq_col_names = []
        using_seq_col_names = []
        no_seq_block_to_col_names_dict = OrderedDict()
        seq_block_to_col_names_dict = OrderedDict()

        for block_name, column_confs in self._conf_mc.items():
            column_name_list = [c["column_name"] for c in column_confs]

            # Parse using sequence column names
            if block_name.endswith('seq') and ('length' not in block_name):
                using_seq_col_names += column_name_list

                if seq_block_to_col_names_dict.has_key(block_name):
                    raise RuntimeError(".parse_conf_mc, duplicate seq block name: " + block_name)
                else:
                    seq_block_to_col_names_dict[block_name] = copy.deepcopy(column_name_list)
            else: # Parse using no-sequence column names
                using_no_seq_col_names += column_name_list

                if no_seq_block_to_col_names_dict.has_key(block_name):
                    raise RuntimeError(".parse_conf_mc, duplicate block name: " + block_name)
                else:
                    no_seq_block_to_col_names_dict[block_name] = copy.deepcopy(column_name_list)

        self.using_no_seq_col_names = set(using_no_seq_col_names)
        self.using_seq_col_names = set(using_seq_col_names)
        self.no_seq_block_to_col_names_dict = no_seq_block_to_col_names_dict
        self.seq_block_to_col_names_dict = seq_block_to_col_names_dict