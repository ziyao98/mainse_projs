# coding=utf-8
import datetime
import json
import time
import traceback

from model_ops.tflog import tflogger as logger
from search_hooks.odps_sink import OdpsSink


class SampleOdpsSink(OdpsSink):

  def __init__(self, odps_table, odps_project, snapshot_id, odps_user):
    super(SampleOdpsSink, self).__init__(odps_table, odps_project, snapshot_id, odps_user)

    # buffer
    self._buffer = []
    self._max_buffer_size = 100  # 100 batches, NOT row numbers

    # writer retry
    self._retry_max_count = 10  # retry writer
    self._retry_sleep_time = 60  # sleep 60s

  def write(self, step, key, value, worker_index=0, model_name=""):
    v = json.dumps(value.tolist())
    # print("======value_v======", v)
    v = v[1:len(v) - 1]
    v = v.split(", ")
    # v is the data of one batch, i is one row
    batch_data = []  # all data in this batch
    for i in v:
      i = i.replace("[\"", "")
      i = i.replace("\"]", "")
      # self._odps_writer.write(
      #   [model_name, worker_index, str(step), datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), key, i, ''])
      batch_data.append(
        [model_name, worker_index, str(step), datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), key, i, ''])

    self._buffer.append(batch_data)

  def flush(self, clear_buffer=False):
    """

    Args:
      clear_buffer: force to clear the buffer, even if the buffer is not full
    """
    # check if buffer is full
    if clear_buffer or len(self._buffer) >= self._max_buffer_size:
      # buffer is full. do writing
      while True:
        retry_count = 0
        try:
          logger.info("write buffer. buffer size: {}, buffer type: {}".format(len(self._buffer),
                                                                              type(self._buffer)))
          self.write_buffer()
          break
        except Exception, e:
          if retry_count <= self._retry_max_count:
            logger.warn("write failed, retry count: %s times, error: %s | %s",
                        retry_count, e, traceback.format_exc())
            time.sleep(self._retry_sleep_time)
          else:
            # retry failed
            logger.warn("write failed, try to flush, error: %s | %s", e, traceback.format_exc())

      # try close
      while True:
        retry_count = 0
        try:
          if self._odps_writer is None and len(self._buffer) > 0:
            # close failed. use a new writer to retry
            logger.info("close, create table writer and rewrite from buffer")
            self.create_writer()
            self.write_buffer()
            self.close()
            pass
          else:
            self.close()
            logger.info("close success. clear buffer (size: {})".format(len(self._buffer)))
          self._buffer = []
          break
        except Exception, e:
          if retry_count <= self._retry_max_count:
            logger.warn("close failed, retry %s times. error: %s | %s",
                        retry_count, e, traceback.format_exc())
            time.sleep(self._retry_sleep_time)
            self._odps_writer = None  # create a new writer and write buffer
          else:
            logger.warn("close failed, retry %s times. error: %s | %s",
                        retry_count, e, traceback.format_exc())
            logger.warn("retry too many times. EXIT. the buffer will be thrown (size {})".format(self._buffer))
            self._buffer = []
            break

      # create a new writer
      self.create_writer()

  def create_writer(self, with_retry=True):
    while True:
      retry_count = 0
      try:
        self._odps_writer = self._table.open_writer(
          partition="snapshot_id=%s" % (self.snapshot_id),
          blocks=None,
          create_partition=True,
          reopen=True)
        logger.info("create writer success.")
        break
      except Exception as e:
        if with_retry and retry_count <= self._retry_max_count:
          logger.warn("create writer failed, retry %s times, error: %s | %s",
                      retry_count, e, traceback.format_exc())
          time.sleep(self._retry_sleep_time)
        else:
          logger.error("create writer failed after retry %s times, give up",
                       retry_count)
          raise e

  def close(self):
    # can not call self.flush() here. self.flush() will call self.close(), which will raise an infinite recursion
    super(SampleOdpsSink, self).close()

  def write_buffer(self):
    for batch_data in self._buffer:
      self._odps_writer.write(batch_data)

# import json
#
# from search_hooks.odps_sink import OdpsSink
# import datetime
#
#
# class SampleOdpsSink(OdpsSink):
#
#   def __init__(self, odps_table, odps_project, snapshot_id, odps_user):
#     super(SampleOdpsSink, self).__init__(odps_table, odps_project, snapshot_id, odps_user)
#
#   def write(self, step, key, value, worker_index=0, model_name=""):
#     v = json.dumps(value.tolist())
#     # print("======value_v======", v)
#     v = v[1:len(v) - 1]
#     v = v.split(", ")
#     for i in v:
#       i = i.replace("[\"", "")
#       i = i.replace("\"]", "")
#       self._odps_writer.write(
#         [model_name, worker_index, str(step), datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), key, i, ''])
