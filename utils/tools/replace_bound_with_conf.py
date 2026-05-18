# -*- coding:utf8 -*-
import json
import sys
from collections import OrderedDict

def gen(conf_file_path, boundinfo_file, out_file):
  fname_boundinfo = {}
  fname_dim = {}
  with open(boundinfo_file) as f:
    old_conf = json.load(f, object_pairs_hook=OrderedDict)
    old_feat_conf_list = old_conf["features"]
    for feature_conf in old_feat_conf_list:
      if "_comment" in feature_conf:continue
      feature_name = feature_conf["feature_name"]
      if "sequence_name" in feature_conf:
        seq_features = feature_conf["features"]
        for seq_feature_conf in seq_features:
          if seq_feature_conf.has_key("boundaries"):
            fname_boundinfo[seq_feature_conf["feature_name"]] = seq_feature_conf["boundaries"]
          if seq_feature_conf.has_key("embedding_dimension") and feature_conf["sequence_name"] == "opt_seq":
            fname_dim[seq_feature_conf["feature_name"]] = seq_feature_conf["embedding_dimension"]
      else:
        if feature_conf.has_key("boundaries"):
          fname_boundinfo[feature_conf["feature_name"]] = feature_conf["boundaries"]
        if feature_conf.has_key("embedding_dimension"):
          fname_dim[feature_conf["feature_name"]] = feature_conf["embedding_dimension"]

  with open(conf_file_path) as f:
    lsc_conf = json.load(f, object_pairs_hook=OrderedDict)
    feature_conf_list = lsc_conf["features"]
    for feature_conf in feature_conf_list:
      if "_comment" in feature_conf:continue
      feature_name = feature_conf["feature_name"]
      if feature_name in fname_boundinfo:
        feature_conf["boundaries"] = fname_boundinfo[feature_name]
      # if feature_name in fname_dim:
      #   feature_conf["embedding_dimension"] = fname_dim[feature_name]
      elif "sequence_name" in feature_conf:
        seq_features = feature_conf["features"]
        for seq_feature_conf in seq_features:
          seq_feature_name = seq_feature_conf["feature_name"]
          if seq_feature_name in fname_boundinfo:
            seq_feature_conf["boundaries"] = fname_boundinfo[seq_feature_name]
          # if seq_feature_name in fname_dim:
          #   seq_feature_conf["embedding_dimension"] = fname_dim[seq_feature_name]

  with open(out_file, 'w') as f:
    f.write(json.dumps(lsc_conf, sort_keys=False, indent=2, separators=(',', ': '), encoding="utf8", ensure_ascii=True))

if __name__ == '__main__':
    gen(sys.argv[1], sys.argv[2], "fg_conf_modify.json")
