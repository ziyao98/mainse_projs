#-*- coding: utf-8 -*-
from tensorflow.python.ops import partitioned_variables

def get_partitioner(ps_num, mem=8 * 1024 * 1024):
    linear_partitioner = partitioned_variables.min_max_variable_partitioner(max_partitions=ps_num, min_slice_size=mem)
    return linear_partitioner