import filesystem
import hdfs_client


def get_all_file_list(project, table, partition, allow_empty=False):
  base_path = '/pora/hdfs-table/'
  current_path = base_path + project + '/' + table + '/' + partition + '/filelist'
  print "current path:", current_path
  client = hdfs_client.get_hdfs_client()
  hdfs_fs = filesystem.HDFSFilesystem()
  done = hdfs_fs.exists(current_path)
  if not done:
    if allow_empty:
      return []
    else:
      print "file not exist!"
      return None
  with client.read(hdfs_path=current_path) as reader:
    content = reader.read()
    file_list = str(content).split('\n')
  return file_list


def get_current_task_file_list(file_list, task_num, task_id, allow_empty):
  task_file_list = []
  if len(file_list) < task_num and not allow_empty:
    raise Exception("file num less than task num")
  for i in range(len(file_list)):
    if task_id == i % task_num:
      task_file_list.append(file_list[i])
  return task_file_list


def get_task_file_list(project, table, partition, task_num, task_id, allow_empty=False):
  file_list = get_all_file_list(project=project, table=table, partition=partition, allow_empty=allow_empty)
  return get_current_task_file_list(file_list=file_list, task_num=task_num, task_id=task_id, allow_empty=allow_empty)
