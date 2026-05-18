from utils.data_io import hdfs_client, filesystem


def get_dynamic_filelist(table_name, eval_table_name, train_parts, eval_parts, project='search_offline', predict=False):
  if predict is True:
    train_table = table_name
  else:
    train_table = table_name
  file_list_train = []
  for ds in train_parts:
    file_list_train.extend(_get_all_file_list(project=project, table=train_table, partition="ds={}".format(ds)))
  file_list_eval = []
  for ds in eval_parts:
    file_list_eval.extend(
      _get_all_file_list(project=project, table=eval_table_name + '', partition="ds={}".format(ds)))
  return file_list_train, file_list_eval


def _get_all_file_list(project, table, partition, allow_empty=False):
  import os
  defaultFS = os.getenv('HDFS_DEFAULT_FS')  # 'hdfs://hdpet2gpu'#os.getenv('HDFS_DEFAULT_FS')
  # defaultFS = 'hdfs://na61storage' ##hdfs://et2prod2/
  if 'na61storage' in defaultFS:
    base_path = '/pora/search_rank/'
  elif 'lsc_log_wide_wdlfg_ctr_keep' == table:
    base_path = '/pora/hdfs-table-keep/'
  else:
    base_path = '/pora/hdfs-table/'

  current_path = base_path + project + '/' + table + '/' + partition + '/filelist'
  client = hdfs_client.get_hdfs_client()
  hdfs_fs = filesystem.HDFSFilesystem()
  done = hdfs_fs.exists(current_path)
  if not done:
    if allow_empty:
      return []
    else:
      print "path:{},file not exist!".format(current_path)
      return None
  with client.read(hdfs_path=current_path) as reader:
    content = reader.read().strip()
    file_list = str(content).split('\n')
  return file_list
