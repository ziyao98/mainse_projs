import os
import traceback
import time
import urllib2
import json

import tensorflow as tf
from prada_interface.base_algorithm import BaseAlgorithm
from tensorflow.python.lib.io import file_io

import logging

logging_format = '[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)-4d] [%(message)s]'
logging.basicConfig(format=logging_format, level=logging.INFO)
logger = logging.getLogger("model_recover")

DEFAULT_SWIFT_ROOT = 'zfs://search-zk-swift01-et2.vip.tbsite.net:12182/swift/swift_hippo_et2'


class SwiftTopicUtil(object):
  def __init__(self, endpoint="http://fs-proxy.vip.tbsite.net:3066",
               cluster="swift_et2_online"):
    self.endpoint = endpoint
    self.cluster = cluster

  def is_topic_exist(self, topic_name):
    fn = lambda result: result["errorInfo"]["errCode"] == "ERROR_NONE"

    return self._retry_topic_op(op="getTopicInfo",
                                topic_name=topic_name,
                                retry_count=3,
                                process_result_fn=fn)

  def create_topic(self, topic_name, topic_config):
    return self._retry_topic_op(op="createTopic",
                                topic_name=topic_name,
                                params=topic_config,
                                retry_count=5,
                                process_result_fn=self.process_result)

  def delete_topic(self, topic_name):
    return self._retry_topic_op(op="deleteTopic",
                                topic_name=topic_name,
                                process_result_fn=self.process_result)

  def process_result(self, result):
    if result["errorInfo"]["errCode"] != "ERROR_NONE":
      raise Exception("create topic failed, error:%s" % (result))

  def _retry_topic_op(self, op, topic_name, params={}, retry_count=5, process_result_fn=None):
    while retry_count > 0:
      try:
        result = self._topic_op(op, topic_name, params)
        if process_result_fn != None:
          return process_result_fn(result)
        else:
          return result
      except Exception, e:
        logger.warn("retry operate swift topic, error:%s" % str(e))
        retry_count -= 1
        time.sleep(5)

      if retry_count <= 0:
        raise Exception("retry opterate swift topic failed, op:%s, topic_name:%s" % (
          op, topic_name))

  def _topic_op(self, op, topic_name, params={}):
    admin_addr = self._get_swift_admin_addr()
    url = "http://%s/Controller/%s" % (admin_addr, op)
    request = {
      "topicName": topic_name,
    }
    request.update(params)

    req = urllib2.Request(url=url, data=json.dumps(request))
    res = urllib2.urlopen(req)
    result = json.loads(res.read())
    logger.info("url: %s, op: %s, request:%s, result:%s" % (
      url, op, str(request), result))

    return result

  def _get_swift_admin_addr(self):
    url = "%s/%s/admin/leader_info.json" % (self.endpoint, self.cluster)
    logger.info("swift endpoint: %s" % url)

    response = urllib2.urlopen(url)
    http_address = json.loads(str(response.read()))['httpAddress']

    logger.info("swift admin http address:%s" % http_address)

    return http_address


class Train(BaseAlgorithm):
  def init(self, context):
    self.context = context
    self.config = context.get_config()
    self.task_id = context.get_task_id()
    self.swift_topic_util = SwiftTopicUtil()

  def build_input(self, context):
    return None, None, None

  def build_graph(self, context, features, feature_columns, label):
    pass

  def run_graph(self, context):
    if self.task_id == 0:
      logger.info("this is chief worker.")
      self.write_swift_config()
      self.create_topic()

  def get_swift_config(self, config_name, default_val=None):
    hook_configs = self.config.get_job_config("customized_functions")
    if not hook_configs:
      return self.config.get_job_config(config_name, default_val)

    swift_configs = {}
    hook_names = ["sync_send_swift", "send_incr_vars"]
    for hook_name in hook_names:
      if hook_configs.has_key(hook_name):
        swift_configs = hook_configs[hook_name]
        break

    if config_name in swift_configs:
      return swift_configs[config_name]

    return self.config.get_job_config(config_name, default_val)

  def write_swift_config(self):
    swift_topic = self.get_swift_config("rtp_table_topic")
    swift_root = self.get_swift_config("swift_root", DEFAULT_SWIFT_ROOT)
    batch_mode = self.get_swift_config("batch_mode", "true")
    if swift_topic == None or swift_root == None:
      raise Exception("swift_topic or swift_root is not specified in config.")

    new_swift_config = {}
    new_swift_config['swift_root'] = swift_root
    new_swift_config['need_field_filter'] = 'true'
    new_swift_config['topic_name'] = swift_topic
    new_swift_config['batch_mode'] = batch_mode

    ckpt_dir = self.config.get_job_config("cluster")["ckpt_dir"]
    logger.info("ckpt_dir is:%s" % ckpt_dir)

    swift_config_path = os.path.join(ckpt_dir, "swift_config")
    logger.info("swift_config_path is:%s" % swift_config_path)

    logger.info("swift_config is:%s" % str(new_swift_config))
    if file_io.file_exists(swift_config_path):
      file_io.delete_file(swift_config_path)
      logger.info("delete exist swift config:%s" % swift_config_path)
    if file_io.file_exists(os.path.join(os.path.dirname(ckpt_dir), 'swift_config')):
      file_io.delete_file(os.path.join(os.path.dirname(ckpt_dir), 'swift_config'))
      logger.info("delete exist swift config:%s" % os.path.join(os.path.dirname(ckpt_dir), 'swift_config'))

    logger.info("begin to write swift config ...")
    file_io.write_string_to_file(swift_config_path,
                                 json.dumps(new_swift_config, indent=2))
    logger.info("writing swift config success.")

  def create_topic(self):
    swift_topic = self.get_swift_config("rtp_table_topic")
    is_topic_exist = self.swift_topic_util.is_topic_exist(swift_topic)
    if is_topic_exist:
      logger.info("swift topic [%s] exists, not need create.")
      return

    swift_partition_count = int(self.get_swift_config(
      "swift_partition_count", "32"))
    swift_partition_max_buffer_size = int(self.get_swift_config(
      "swift_partition_max_buffer_size", "5120"))

    topic_config = {
      "partitionCount": swift_partition_count,
      "partitionMaxBufferSize": swift_partition_max_buffer_size
    }

    self.swift_topic_util.create_topic(swift_topic, topic_config)
    logger.info("create swift stopic [%s] success, topic_config: %s." % (swift_topic, str(topic_config)))


if __name__ == "__main__":
  Train().start()