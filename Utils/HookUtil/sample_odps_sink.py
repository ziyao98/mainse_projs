# -*- coding: utf-8 -*-

import datetime
import json
import time
import sys
import odps as Odps
from odps.models import Schema


class OdpsSink(object):
    def __init__(self, odps_table, odps_project, snapshot_id, odps_user):
        self.odps_table = odps_table
        self.odps_project = odps_project
        self.snapshot_id = snapshot_id
        self.create_odps_table()
        self.create_table_writer(snapshot_id)

    def create_odps_table(self):
        self._odpsoutput = Odps.ODPS("2HdYuaBgCQynw60M",
                                     "r12gKWJrTy7nvZObiwUQoharxF7aRx",
                                     "search_offline_dev",
                                     "http://service.odps.aliyun-inc.com/api")

        self._schema = Schema.from_lists(['model_name', 'worker_index', 'step', 'time', 'key', 'value'],
                                         ['STRING', 'STRING', 'STRING', 'STRING', 'STRING', 'STRING'],
                                         ['snapshot_id'],
                                         ['string'])
        sys.stdout.flush()
        self._table = self._odpsoutput.create_table(self.odps_table, self._schema, if_not_exists=True, lifecycle=7)
        sys.stdout.flush()

    def create_table_writer(self, snapshot_id):
        while True:
            if self._odpsoutput.exist_table(self.odps_table):
                self._table = self._odpsoutput.get_table(self.odps_table)
                break
            else:
                time.sleep(60)

        time.sleep(10)
        self._odps_writer = self._table.open_writer(partition="snapshot_id=%s" % snapshot_id,
                                         blocks=None,
                                         create_partition=True,
                                         reopen=True)

    def flush(self):
        self._odps_writer.close()
        self._odps_writer = self._table.open_writer(partition="snapshot_id=%s" % self.snapshot_id,
                                                    blocks=None,
                                                    create_partition=True,
                                                    reopen=True)

    def close(self):
        if self._odps_writer is not None:
            self._odps_writer.close()

    def write(self, step, key, value, worker_index=0, model_name=""):
        v = json.dumps(value.tolist())
        self._odps_writer.write([model_name,
                                 worker_index,
                                 str(step),
                                 datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                 key, v, ''])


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
        v = v[1:len(v) - 1]
        v = v.split(", ")
        batch_data = []
        for i in v:
            i = i.replace("[\"", "")
            i = i.replace("\"]", "")
            batch_data.append([model_name, worker_index, str(step), datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), key, i, ''])

        self._buffer.append(batch_data)

    def flush(self, clear_buffer=False):
        if clear_buffer or len(self._buffer) >= self._max_buffer_size:
            while True:
                retry_count = 0
                try:
                    self.__write_buffer()
                    break
                except Exception as e:
                    if retry_count <= self._retry_max_count:
                        time.sleep(self._retry_sleep_time)

            while True:
                retry_count = 0
                try:
                    if self._odps_writer is None and len(self._buffer) > 0:
                        self.__create_writer()
                        self.__write_buffer()
                        self.close()
                        pass
                    else:
                        self.close()
                    self._buffer = []
                    break
                except Exception as e:
                    if retry_count <= self._retry_max_count:
                        time.sleep(self._retry_sleep_time)
                        self._odps_writer = None  # create a new writer and write buffer
                    else:
                        self._buffer = []
                        break
            self.__create_writer()

    def __create_writer(self, with_retry=True):
        while True:
            retry_count = 0
            try:
                self._odps_writer = self._table.open_writer(partition="snapshot_id=%s" % self.snapshot_id,
                                                            blocks=None,
                                                            create_partition=True,
                                                            reopen=True)
                break
            except Exception as e:
                if with_retry and retry_count <= self._retry_max_count:
                    time.sleep(self._retry_sleep_time)
                else:
                    raise e

    def close(self):
        super(SampleOdpsSink, self).close()

    def __write_buffer(self):
        for batch_data in self._buffer:
            self._odps_writer.write(batch_data)
