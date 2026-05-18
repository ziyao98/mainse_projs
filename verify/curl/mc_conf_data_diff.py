import json

mc_conf = json.load(open("../../config/mc_conf_v6_cvr.json"))

line = open("./1_1_1_1").readlines()

arr_feature = line[0].split('\t')[1].split('\002')


dict_f = {}
for f in arr_feature:
  arr_f = f.split('\003')
  if len(arr_f) != 2:continue
  dict_f[arr_f[0]] = arr_f[1]

print dict_f


user_columns = mc_conf['user_columns']
for uc in user_columns:
  f_name = uc['column_name']
  if f_name in dict_f:
    continue
  else:
    print ("not exit user_column:", f_name)

query_columns = mc_conf['query_columns']
for uc in query_columns:
  f_name = uc['column_name']
  if f_name in dict_f:
    continue
  else:
    print ("not exit query_column:", f_name)

item_columns = mc_conf['item_columns']
for uc in item_columns:
  f_name = uc['column_name']
  if f_name in dict_f:
    continue
  else:
    print ("not exit item_columns:", f_name)

sequence_columns = mc_conf['sequence_columns']
for sc in sequence_columns:
  f_name = sc['column_name']
  for i in range(0, 40):
    f_name_append = 'opt_seq_' + str(i) + '_' + f_name
    if f_name_append in dict_f:
      continue
    else:
      print ("not exit sequence_columns:", f_name_append)
      break

seq_length_columns = mc_conf['seq_length_columns']
for uc in seq_length_columns:
  f_name = uc['column_name']
  if f_name in dict_f:
    continue
  else:
    print ("not exit seq_length_columns:", f_name)

personal_columns = mc_conf['personal_columns']
for uc in personal_columns:
  f_name = uc['column_name']
  if f_name in dict_f:
    continue
  else:
    print ("not exit personal_columns:", f_name)