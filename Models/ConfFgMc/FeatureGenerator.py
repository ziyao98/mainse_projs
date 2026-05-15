#-*- coding: utf-8 -*-
import json
import traceback
from collections import OrderedDict

import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.layers.python.layers.feature_column import _EmbeddingColumn

from ModuleBlocks.EmbeddingBucketizedColumn import get_emb_bucketized_column
from Ops import BasicOps

from Utils.LogUtil import FileLogger
file_logger = FileLogger.get("FeatureGenerator", "./FeatureGenerator.log")

class FeatureGenerator:
    def __init__(self, fg_conf_path, model_config, mc, training_config):
        self._model_config = model_config
        self._training_config = training_config

        self.using_no_seq_col_names = set(list(mc.using_no_seq_col_names) + training_config.gauc)
        self.initializer = BasicOps.get_initializer(self._training_config.constant_init, self._training_config.init_op)
        self.return_prada_feat_conf = dict()

        # The parsed feature configuration.
        # For the no-seq feature configuration, the key is the feature name.
        # For the seq feature configuration, the key is the seq name.
        # E.g., {"hour_all_pays":..., "mainse_seq": ..., ......}
        self.fg_name_to_fg_conf_map = OrderedDict()

        # The no-seq feature column kv map.
        # E.g., {"qsn_pay_amt14": feat_col, "pricerank": feat_col, ......}
        self.no_seq_col_name_to_feat_col_map = dict()

        self.parse_conf_fg_json(fg_conf_path)
        self.gen_col_name_to_feat_col_map()

        # logging
        file_logger.info("FeatureGenerator.__init__, self.no_seq_col_name_to_feat_col_map.keys(): {}".format(self.no_seq_col_name_to_feat_col_map.keys()))


    def parse_conf_fg_json(self, fg_conf_path):
        with open(fg_conf_path) as f:
            fg_config = json.load(f)

        return_prada_feat_conf_list = []
        for fg_conf in fg_config['features']:
            fg_name = fg_conf['feature_name']
            if self.using_no_seq_col_names and fg_name in self.using_no_seq_col_names:
                self.fg_name_to_fg_conf_map[fg_name] = fg_conf
                return_prada_feat_conf_list.append(fg_conf)

        self.return_prada_feat_conf["features"] = return_prada_feat_conf_list


    def gen_col_name_to_feat_col_map(self):
        for fg_name, fg_conf in self.fg_name_to_fg_conf_map.items():
            try:
                self.no_seq_col_name_to_feat_col_map[fg_name] = self.gen_no_seq_feat_col_by_fg_conf(fg_conf)
            except Exception as e:
                file_logger.info('FeatureGenerator._generate_feature_columns, Got exception run on feature:{}| error {} | trace{}'.format(fg_name, e, traceback.format_exc()))


    def get_no_seq_feat_cols_by_col_names(self, selected_col_name_list):
        res_columns = []
        for col_name in selected_col_name_list:
            if isinstance(self.no_seq_col_name_to_feat_col_map[col_name], list):
                res_columns += self.no_seq_col_name_to_feat_col_map[col_name]
            else:
                res_columns.append(self.no_seq_col_name_to_feat_col_map[col_name])
        return res_columns


    def gen_no_seq_feat_col_by_fg_conf(self, fg_conf):
        col_name = fg_conf['feature_name']

        # 1. share_emb
        if fg_conf['column_type'] == 'share_emb':
            predict_bucket = (int(fg_conf['hash_bucket_size']) * int(fg_conf['embedding_dimension']) * 4 / self._training_config.embedding_partitino_size + 1)
            partition_num = self._model_config.ps_num if predict_bucket > self._model_config.ps_num else predict_bucket

            id_feature = tf.contrib.layers.sparse_column_with_embedding(column_name=col_name,
                                                                        dtype=tf.string,
                                                                        partition_num=partition_num,
                                                                        steps_to_live=self._training_config.steps_to_live)
            return _EmbeddingColumn(id_feature,
                                    dimension=fg_conf['embedding_dimension'],
                                    combiner=fg_conf["combiner"] if "combiner" in fg_conf else "mean",
                                    shared_embedding_name=fg_conf["shared_name"],
                                    max_norm=None,
                                    initializer=self.initializer,
                                    trainable=True)
        # 1. share_emb_no_ev
        elif fg_conf['column_type'] == 'share_emb_no_ev':
            id_feature = layers.sparse_column_with_hash_bucket(column_name=col_name,
                                                               hash_bucket_size=fg_conf['hash_bucket_size'])
            return _EmbeddingColumn(id_feature,
                                    dimension=fg_conf['embedding_dimension'],
                                    combiner=fg_conf["combiner"] if "combiner" in fg_conf else "mean",
                                    shared_embedding_name=fg_conf["shared_name"],
                                    max_norm=None,
                                    initializer=self.initializer,
                                    trainable=True)

        # 3. share_bucketize_emb
        elif fg_conf['column_type'] == 'share_bucketize_emb':
            return get_emb_bucketized_column(layers.real_valued_column(column_name=col_name,
                                                                       dimension=fg_conf.get('dimension', 1),
                                                                       default_value=[0.0 for _ in range(int(fg_conf.get('dimension', 1)))]),
                                             boundaries=[float(b) for b in fg_conf['boundaries'].split(',')],
                                             embedding_dimension=fg_conf["embedding_dimension"],
                                             max_norm=None,
                                             initializer=BasicOps.get_initializer(self._training_config.constant_init,
                                                                                    self._training_config.init_op),
                                             shared_name=fg_conf.get('shared_name', None),
                                             add_random=fg_conf.get('add_random', False),
                                             trainable=True)
        # 4. real_value
        elif fg_conf['column_type'] == 'real_value':
            return layers.real_valued_column(column_name=col_name,
                                             dimension=fg_conf.get('value_dimension', 1),
                                             default_value=[0.0 for _ in range(int(fg_conf.get('value_dimension', 1)))])
        else:
            raise RuntimeError("Unsupported column type: {}".format(fg_conf['column_type']))


class SeqFeatureGenerator(FeatureGenerator):
    def __init__(self, fg_conf_path, model_config, mc, training_config):
        self.using_seq_col_names = mc.using_seq_col_names
        self.seq_block_to_col_names_dict = mc.seq_block_to_col_names_dict
        self.seq_len_dict = {}

        # The seq feature column kkv map.
        # E.g., {"mainse_seq":{"nid": feat_col, "vb": feat_col, ...},
        #        "offline_page_seq":{"item_id": feat_col, "cate_id": feat_col, ...},
        #        ......
        #       }
        self.seq_name_to_feat_col_map = {}

        FeatureGenerator.__init__(self, fg_conf_path, model_config, mc, training_config)

        # logging
        for seq_name in self.seq_block_to_col_names_dict.keys():
            if seq_name not in self.seq_name_to_feat_col_map.keys():
                raise RuntimeError("SeqFeatureGenerator.__init__, seq_name not in self.seq_name_to_feat_col_map: {}".format(seq_name))
            for col_name in self.seq_block_to_col_names_dict[seq_name]:
                if col_name not in self.seq_name_to_feat_col_map[seq_name].keys():
                    raise RuntimeError("SeqFeatureGenerator.__init__, seq: {}, col_name not in self.seq_name_to_feat_col_map: {}".format(seq_name, col_name))
            file_logger.info("SeqFeatureGenerator.__init__, self.seq_name_to_feat_col_map: {}, {}".format(seq_name,
                                                                                                          self.seq_name_to_feat_col_map[seq_name].keys()))

    # @Override
    def parse_conf_fg_json(self, fg_conf_path):
        with open(fg_conf_path) as f:
            fg_config = json.load(f)

        return_prada_feat_conf_list = []
        for fg_conf in fg_config['features']:
            fg_name = fg_conf['feature_name']

            # Parse the sequence feature configuration
            if fg_conf.has_key('sequence_name'):
                filtered_sub_fg_confs = []
                for sub_fg_conf in fg_conf['features']:
                    if self.seq_block_to_col_names_dict.has_key(fg_name) and sub_fg_conf['feature_name'] in set(self.seq_block_to_col_names_dict[fg_name]):
                        filtered_sub_fg_confs.append(sub_fg_conf)
                fg_conf['features'] = filtered_sub_fg_confs
                self.fg_name_to_fg_conf_map[fg_name] = fg_conf
                return_prada_feat_conf_list.append(fg_conf)
            else: # Parse the non-seq feature configuration
                if fg_name in self.using_no_seq_col_names:
                    self.fg_name_to_fg_conf_map[fg_name] = fg_conf
                    return_prada_feat_conf_list.append(fg_conf)

        self.return_prada_feat_conf["features"] = return_prada_feat_conf_list

    # @Override
    def gen_col_name_to_feat_col_map(self):
        for fg_name, fg_conf in self.fg_name_to_fg_conf_map.items():
            try:
                if fg_conf.has_key('sequence_name'):
                    self.seq_len_dict[fg_name] = fg_conf["sequence_length"]
                    self.seq_name_to_feat_col_map[fg_name] = self.gen_seq_feat_cols_by_seq_fg_conf(fg_conf)
                else:
                    feat_col = self.gen_no_seq_feat_col_by_fg_conf(fg_conf)
                    self.no_seq_col_name_to_feat_col_map[fg_name] = feat_col
            except Exception as e:
                file_logger.info('SeqFeatureGenerator.gen_col_name_to_feat_col_map, Got exception run on feature:{}| error {} | trace{}'.format(fg_name, e, traceback.format_exc()))


    def gen_seq_feat_cols_by_seq_fg_conf(self, seq_fg_conf):
        """ Generate the sequence feature columns based on a given sequence feature configuration.
        """

        seq_feat_cols = OrderedDict()

        for sub_fg_conf in seq_fg_conf['features']:
            col_name = sub_fg_conf['feature_name']
            feat_col = self.gen_no_seq_feat_col_by_fg_conf(sub_fg_conf)
            seq_feat_cols[col_name] = feat_col
        return seq_feat_cols


    def get_seq_len(self, seq_name):
        return self.seq_len_dict[seq_name]


    def get_seq_feat_cols_by_seq_name(self, selected_col_name_list, seq_name):
        """ Return the feature columns based on a given sequence name and selected column keys.
        """

        res_columns = []
        for col_name in selected_col_name_list:
            if isinstance(self.seq_name_to_feat_col_map[seq_name][col_name], list):
                res_columns += self.seq_name_to_feat_col_map[seq_name][col_name]
            else:
                res_columns.append(self.seq_name_to_feat_col_map[seq_name][col_name])
        return res_columns