# coding=utf8
import logging
import sys

def reset_tf_logger(newlogger):
  # Reset Tensorflow Logger
  tf_log = logging.getLogger('tensorflow')
  tf_log.setLevel(logging.INFO)
  for hh in newlogger.handlers:
    tf_log.addHandler(hh)

class Logger:
  FORMAT = '%(asctime)s %(levelname)s %(filename)-16s:%(lineno)-3d pid:%(process)s %(threadName)s -- %(message)s'

  @classmethod
  def stdLogger(cls, name):
    retLog = logging.getLogger(name)
    retLog.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(Logger.FORMAT)
    h.setFormatter(formatter)
    retLog.addHandler(h)
    return retLog

  @classmethod
  def fileLogger(cls, name, logPath):
    retLog = logging.getLogger(name)
    retLog.setLevel(logging.INFO)
    retLog.handlers = []
    h = logging.FileHandler(logPath, mode='a')
    formatter = logging.Formatter(Logger.FORMAT)
    h.setFormatter(formatter)
    retLog.addHandler(h)
    return retLog


tflogger = Logger.stdLogger('tflogger')

if sys.argv[0].count('application_') > 0 and sys.argv[0].count('container_') > 0:
  import datetime
  dateStr = datetime.datetime.now().strftime('%Y-%m-%d---%H-%M-%S-%f')
  chunks = sys.argv[0].split('/')
  path = '/'.join([one if one.count('application_') or one.count('container_') else '' for one in chunks]).strip('/')
  logPath = sys.argv[0].split('nm-local-dir')[0] + 'nm-logs/%s/%s-log-%s' % (path, 'tf', dateStr)
  tflogger = Logger.fileLogger('tf', logPath)

reset_tf_logger(tflogger)
