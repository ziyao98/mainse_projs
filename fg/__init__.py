# import json
#
# from utils.util import myprint
#
# with open('/Users/leo.lx/Documents/PyProject/search_model/config/fg_conf/fg_bound.json') as f:
#   _config = json.load(f)
#   features = _config['features']
#   features_new = []
#   columns = []
#   for feature in features:
#     if feature.has_key('feature_type') and (
#         feature['feature_type'] == 'raw_feature' or (feature['feature_type'] == 'lookup_feature')) and feature[
#       'value_type'] == 'Double':
#       if not feature.has_key('shared_name'):
#         myprint(feature)
#         continue
#       name = feature['shared_name'] + '_upper_bound'
#       feature['shared_name'] = name
#       feature['alias'] = name
#       features_new.append(feature)
#       columns.append({
#         "column_name": name
#       }, )
#
#   with open("/Users/leo.lx/Documents/PyProject/search_model/config/fg_conf/fg_bound_v1.json", "w") as f:
#     json.dump(features_new, f)
#   # with open("/Users/leo.lx/Documents/PyProject/search_model/config/fg_conf/fg_columns.json", "w") as f:
#   #   json.dump(columns, f)
#
#   with open('/Users/leo.lx/Documents/PyProject/search_model/config/mc_conf/mc_conf_cvr.json') as f:
#     mc = json.load(f)
#     user_column_set = set()
#     user_column = mc['item_columns']
#     for user in user_column:
#       user_column_set.add(user['column_name'])
#
#   user_colums_print = []
#   for column in columns:
#     if column['column_name'].split('_upper_bound')[0] in user_column_set:
#       user_colums_print.append(column)
#   with open("/Users/leo.lx/Documents/PyProject/search_model/config/fg_conf/fg_columns.json", "w") as f:
#     json.dump(user_colums_print, f)
