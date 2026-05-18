import time
import sys
def mybool(xstr):
  if type(xstr) == bool:
    return xstr
  else:
    if xstr is None or xstr.lower() == 'off' or xstr.lower() == 'false' or xstr.lower() == '0':
      return False
    else:
      return True


def string2kv(s, d1, d2):
  kv = {}
  if type(s) == type(None) or s == '':
    return kv
  for ele in s.split(d1):
    pair = ele.split(d2)
    if len(pair) != 2:
      continue
    kv[pair[0]] = pair[1]
  return kv


def str2typefunc(demo_value):
  if type(demo_value) == str:
    return lambda x: str(x)
  elif type(demo_value) == bool:
    return lambda x: mybool(x)
  elif type(demo_value) == int:
    return lambda x: int(float(x))
  elif type(demo_value) == float:
    return lambda x: float(x)
  elif type(demo_value) == list:
    if len(demo_value) > 0:
      sonfunc = str2typefunc(demo_value[0])
      return lambda x: [sonfunc(tt) for tt in x.split('|')]
    else:
      return lambda x: x.split('|')
  else:
    print 'Unkown type in str2typefunc:', demo_value, type(demo_value)
    return lambda x: str(x)


def myprint(strr):
  print(time.strftime('%Y-%m-%d %H:%M:%S') + " - " + str(strr))
  sys.stdout.flush()
