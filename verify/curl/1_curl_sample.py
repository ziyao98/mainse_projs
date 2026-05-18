# coding=utf8
# sh curl.sh >curl_out
model_name = 'search_rank_cotrain'

with open('./file/curl_out_sample', 'w+') as out:
  with open('./file/curl_out') as f:
    features = ''
    item_id = ''
    cvr_score = ''
    for line in f.readlines():
      line = line.strip()
      if 'debuginfo' in line: continue
      # cvr score
      if line.startswith('S_vb'):
        cvr_score = line.split(":")[1]
      if line.startswith(model_name):
        if len(line.split(':')) != 2: continue
        arr_l = line[len(model_name) + 1:].split(':')
        key = arr_l[0]
        value = arr_l[1]
        if key == 'item_id_d': item_id = value
        if value == '' or value == 'null': continue
        if key.startswith('opt_seq_0'):
          pos = key[key.rfind('_') + 1:]
          key = 'opt_seq_' + pos + '_' + key[10:key.rfind('_')]
        sub_f = ''
        for v in value.split(','):
          sub_f = sub_f + '\002' + key + '\003' + v
        features = features + '\002' + sub_f[1:]
      else:
        if len(features) > 0:
          out.write(item_id + "_" + cvr_score + '\t' + features[1:] + '\t0\t' + '' + '\n')
          features = ''
          item_id = ''
    if len(features) > 0:
      out.write(item_id + '\t' + features[1:] + '\t0\t' + '' + '\n')
      features = ''
      item_id = ''
