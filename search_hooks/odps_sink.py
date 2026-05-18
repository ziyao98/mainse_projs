import json
import sys
import time
import odps as Odps
from odps.models import Schema

from model_ops.tflog import tflogger as logging

import datetime


class OdpsSink(object):

  def __init__(self, odps_table, odps_project, snapshot_id, odps_user):
    self.odps_table = odps_table
    self.odps_project = odps_project
    self.snapshot_id = snapshot_id
    self.createOdpsTable()
    self._odps_writer = self.getTableWriter(snapshot_id)

  def createOdpsTable(self):
    self._odpsoutput = Odps.ODPS("2HdYuaBgCQynw60M",
                                 "r12gKWJrTy7nvZObiwUQoharxF7aRx",
                                 "search_offline_dev", "http://service.odps.aliyun-inc.com/api")

    self._schema = Schema.from_lists(['model_name', 'worker_index', 'step', 'time', 'key', 'value'],
                                     ['STRING', 'STRING', 'STRING', 'STRING', 'STRING', 'STRING'],
                                     ['snapshot_id']
                                     , ['string'])
    print ("begin create table")
    sys.stdout.flush()
    self._table = self._odpsoutput.create_table(self.odps_table, self._schema, if_not_exists=True, lifecycle=7)
    print ("end create table")
    sys.stdout.flush()

  def getTableWriter(self, snapshot_id):
    while True:
      if self._odpsoutput.exist_table(self.odps_table):
        self._table = self._odpsoutput.get_table(self.odps_table)
        logging.info("Get table %s Done" % self.odps_table)
        break
      else:
        logging.info(
          "Waiting table %s to be created..." % self.odps_table)
        time.sleep(60)

    logging.info(
      'wait for table init done:%s/snapshot_id=%s' %
      (self.odps_table, snapshot_id))
    time.sleep(10)
    logging.info('wait done')
    tablew = self._table.open_writer(
      partition="snapshot_id=%s" % (snapshot_id),
      blocks=None,
      create_partition=True,
      reopen=True)
    return tablew

  def flush(self):
    self._odps_writer.close()
    self._odps_writer = self._table.open_writer(
      partition="snapshot_id=%s" % (self.snapshot_id),
      blocks=None,
      create_partition=True,
      reopen=True)

  def close(self):
    if self._odps_writer is not None:
      self._odps_writer.close()

  def write(self, step, key, value, worker_index=0, model_name=""):
    v = json.dumps(value.tolist())
    self._odps_writer.write(
      [model_name, worker_index, str(step), datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), key, v, ''])
