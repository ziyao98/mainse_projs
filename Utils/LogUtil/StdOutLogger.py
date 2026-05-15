#-*- coding: utf-8 -*-
import sys
import logging
import numpy as np
np.set_printoptions(threshold=np.inf, linewidth=np.inf)

class StdOutLogger:
    FORMAT = "%(asctime)s │ %(levelname)-7s │ %(filename)-15s:%(lineno)-3d │----> %(message)s\n"

    @classmethod
    def stdout_logger(cls, name):
        retLog = logging.getLogger(name)
        retLog.setLevel(logging.INFO)
        h = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(StdOutLogger.FORMAT)
        h.setFormatter(formatter)
        retLog.addHandler(h)
        return retLog

def get():
    return StdOutLogger.stdout_logger("stdout_logger")