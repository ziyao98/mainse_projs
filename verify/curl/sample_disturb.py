with open('./sample_dis.txt', 'w') as f_out:
  with open('./sample_dis_0.txt') as f_in:
    lines = f_in.readlines()
    s1 = lines[0].strip()
    s2 = lines[1].strip()

    f_out.write('ori^^' + s1 + '\n')
    f_out.write('ori^^' + s2 + '\n')

    arr_s1 = s1.split('\t', -1)
    arr_s2 = s2.split('\t', -1)

    arr_f1 = arr_s1[1].split('\002', -1)
    arr_f2 = arr_s2[1].split('\002', -1)

    map_kv1 = {}
    for f in arr_f1:
      arr_kv = f.split('\003', -1)
      if arr_kv[0] in map_kv1:
        map_kv1[arr_kv[0]] = map_kv1[arr_kv[0]] + '\002' + arr_kv[0] + '\003' + arr_kv[1]
      else:
        map_kv1[arr_kv[0]] = arr_kv[1]

    map_kv2 = {}
    for f in arr_f2:
      arr_kv = f.split('\003', -1)
      if arr_kv[0] in map_kv2:
        map_kv2[arr_kv[0]] = map_kv2[arr_kv[0]] + '\002' + arr_kv[0] + '\003' + arr_kv[1]
      else:
        map_kv2[arr_kv[0]] = arr_kv[1]


    for k in map_kv1.keys():
      disturb = False
      str_f1 = ''
      for (f, v) in map_kv1.items():
        if f == k and f in map_kv2:
          str_f1 = str_f1 + '\002' + f + '\003' + map_kv2[k]
          disturb = True
        else:
          str_f1 = str_f1 + '\002' + f + '\003' + v
      if disturb:
        sample = k + '^^'+ arr_s1[0] + '\t' + str_f1[1:] + '\t' + arr_s1[2] + '\t' + arr_s1[3]
        f_out.write(sample + '\n')

    for c in range(0, 24):
      str_f1 = ''
      for (f, v) in map_kv1.items():
        if f=='clock':
          str_f1 = str_f1 + '\002' + f + '\003' + str(c)
        else:
          str_f1 = str_f1 + '\002' + f + '\003' + v
      sample = 'clock_' + str(c) + '^^' + arr_s1[0] + '\t' + str_f1[1:] + '\t' + arr_s1[2] + '\t' + arr_s1[3]
      f_out.write(sample + '\n')

    for c in range(0, 7):
      str_f1 = ''
      for (f, v) in map_kv1.items():
        if f=='week':
          str_f1 = str_f1 + '\002' + f + '\003' + str(c)
        else:
          str_f1 = str_f1 + '\002' + f + '\003' + v
      sample = 'week_' + str(c) + '^^' + arr_s1[0] + '\t' + str_f1[1:] + '\t' + arr_s1[2] + '\t' + arr_s1[3]
      f_out.write(sample + '\n')





