# -*- coding:utf8 -*-
import json
import sys
from collections import OrderedDict

def gen(file1, file2):
  f1 = []
  f2 = []

  with open(file1) as f:
    lines = f.readlines()
    for line in lines:
      line = line.strip()
      if not line:
        continue
      f1 .append(line)

  with open(file2) as f:
    lines = f.readlines()
    for line in lines:
      line = line.strip()
      if not line:
        continue
      if line not in f1:
        print line

if __name__ == '__main__':
    gen(sys.argv[1], sys.argv[2])