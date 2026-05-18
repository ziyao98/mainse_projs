# -- coding: utf-8 --

import json
import collections

# need original  query

if __name__ == '__main__':
  w = open('./file/curl_q_7', 'w')

  with open('./file/ori_q_7', 'r') as f:
    for q_str in f.readlines():
      q_str = q_str.decode('utf8')
      q = json.loads(q_str, object_pairs_hook=collections.OrderedDict)
      req = json.loads(q['request'], object_pairs_hook=collections.OrderedDict)

      req['debug'] = 'true'
      req['debug_show_mask'] = '3'
      req['outfmt'] = 'xml'

      # trace tensor
      req['run_options'] = json.load(open('./trace_tensor.json'))

      docs = req['item_list']['docs']
      docs = docs[:100]
      req['item_list']['docs'] = docs

      q['request'] = json.dumps(req, sort_keys=False, ensure_ascii=False)
      w.write(json.dumps(q, sort_keys=False, ensure_ascii=False).encode('utf8'))

      w.close()

