#-*- coding: utf-8 -*-
import logging
import numpy as np
np.set_printoptions(threshold=np.inf, linewidth=np.inf)

class FileLogger:
    FORMAT = "%(asctime)s │ %(levelname)-7s │ %(filename)-15s:%(lineno)-3d │----> %(message)s\n"

    @classmethod
    def file_logger(cls, name, logPath):
        retLog = logging.getLogger(name)
        retLog.setLevel(logging.INFO)
        retLog.handlers = []
        h = logging.FileHandler(logPath, mode='a')
        formatter = logging.Formatter(FileLogger.FORMAT, "%Y-%m-%d %H:%M:%S")
        h.setFormatter(formatter)
        retLog.addHandler(h)
        return retLog

def get(name, log_path):
    return FileLogger.file_logger(name, log_path)