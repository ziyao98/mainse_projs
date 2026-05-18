# -*- coding:utf8 -*-
import json
import sys
from collections import OrderedDict

def gen(conf_file_path, featname_file):
  fname = []
  feat_name = []
  feat_num = 0
  filter_feat = ["rec_type", "week", "ui_pos"]

  with open(featname_file) as f:
    lines = f.readlines()
    for line in lines:
      line = line.strip()
      if not line:
        continue
      fname.append(line)

  with open(conf_file_path) as f:
    lsc_conf = json.load(f, object_pairs_hook=OrderedDict)
    feature_conf_list = lsc_conf["features"]
    for feature_conf in feature_conf_list:
      if "_comment" in feature_conf:continue
      feature_name = feature_conf["feature_name"]
      if feature_conf.has_key("embedding_dimension") and feature_name in fname and feature_name not in filter_feat and feature_name not in feat_name:
        d = feature_conf["embedding_dimension"]
        if d % 8 == 0:
          # print  feature_name
          # print str(d) + " " + feature_name
          print '{"column_name": "' + feature_name +'"},'
          feat_name.append(feature_name)
          feat_num += (d/8)

      elif "sequence_name" in feature_conf:
        continue
  print feat_num

if __name__ == '__main__':
    gen("../../config/fg_conf/fg_conf_all.json", "feat")
