# -*- coding:utf8 -*-
import json
import sys
from collections import OrderedDict

def gen(conf_file_path, featname_file):
  fname = []
  feat_name = {}
  cnt = 0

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
      if feature_name in fname and (not feat_name.has_key(feature_name)) and feature_conf.has_key("expression"):
        onlinefeatname = feature_conf["expression"]
        onlinefeatname = onlinefeatname.split(":")
        if "user" in onlinefeatname[0]:
          cnt +=1
          continue
        print  onlinefeatname[1]
        feat_name[feature_name] = onlinefeatname[1]
      elif feature_name in fname and (not feat_name.has_key(feature_name)) and feature_conf.has_key("map"):
        onlinefeatname = feature_conf["map"]
        onlinefeatname = onlinefeatname.split(":")
        if "user" in onlinefeatname[0]:
          cnt +=1
          continue
        print  onlinefeatname[1]
        feat_name[feature_name] = onlinefeatname[1]
      elif "sequence_name" in feature_conf:
        cnt += 1
        continue
  print cnt

if __name__ == '__main__':
    gen("data/fg_conf.json", "data/all")
