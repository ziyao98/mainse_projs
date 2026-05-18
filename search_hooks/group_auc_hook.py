from tensorflow.python.training import session_run_hook
from tensorflow.python.training import training_util
from tensorflow.python.training.basic_session_run_hooks import SecondOrStepTimer
from tensorflow.python.training.session_run_hook import SessionRunArgs
from model_ops.tflog import tflogger as logging

class AUC(object):
  def __init__(self):
    self.rank_num = 2000
    self.buffer = {}
    self.total_num = 0.0

  def iterate(self, prob, pos_num, neg_num):
    tmp_rank = int(prob * self.rank_num)

    if tmp_rank >= self.rank_num:
      tmp_rank = tmp_rank - 1

    if tmp_rank not in self.buffer.keys():
      self.buffer[tmp_rank] = [0, 0]
    self.buffer[tmp_rank][0] += pos_num
    self.buffer[tmp_rank][1] += neg_num
    self.total_num = pos_num + neg_num + self.total_num

  def get_total_num(self):
    return self.total_num

  def terminate(self):
    neg_now_num = 0.0
    pos_now_num = 0.0
    auc = 0.0
    buf_len = len(self.buffer)

    if buf_len * 100 < self.rank_num:
      keyset = list(self.buffer.keys())
      keyset.sort()
    else:
      keyset = range(0, self.rank_num)

    for i in keyset:
      if i in self.buffer.keys():
        pos_old_num = pos_now_num
        pos_now_num += self.buffer[i][0]
        neg_now_num += self.buffer[i][1]
        auc += (pos_now_num + pos_old_num) * self.buffer[i][1] / 2.0

    if pos_now_num == 0:
      if neg_now_num > 0:
        return 0.0
      else:
        return 1.0
    elif neg_now_num == 0:
      return 1.0

    auc /= float(pos_now_num * neg_now_num)
    auc = 1 - auc
    return auc


class GaucTensorHook(session_run_hook.SessionRunHook):
    """Saves summaries every N steps."""
    def __init__(self,
                 save_steps=100,
                 save_secs=300,
                 group_list=None,
                 features=None,
                 predictions=None,
                 labels=None,
                 step=None,
                 tag = None,
                 merge = None):

        """Initializes a `SummarySaverHook`.

        Args:
          save_steps: `int`, save summaries every N steps. Exactly one of
              `save_secs` and `save_steps` should be set.
          save_secs: `int`, save summaries every N seconds.

        Raises:
          ValueError: Exactly one of scaffold or summary_op should be set.
        """
        self.tag = tag
        self.merge = merge
        self._trace_ops = {}
        self.gauc = {}
        self.features = features
        self.group_list = group_list
        for i in self.group_list:
            self._trace_ops[i] = features[i]
            self.gauc[i] = {}

        self._trace_ops["predictions"] = predictions
        self._trace_ops["labels"] = labels
        self._trace_ops["global_step"] = step
        self._timer = SecondOrStepTimer(every_secs=save_secs,
                                        every_steps=save_steps)
        self._next_step = None
        self.should_trace = True

    def begin(self):
        self._requests1 = {"global_step": self._trace_ops["global_step"]}
        self._requests2 = {"global_step": self._trace_ops["global_step"]}
        for key in self._trace_ops:
            self._requests2[key] = self._trace_ops[key]

    def before_run(self, run_context):
        self._should_trace = (
            self._next_step is None or
            self._timer.should_trigger_for_step(self._next_step))
        #if self._should_trace:
        if True:
            requests = self._requests2
        else:
            requests = self._requests1

        return SessionRunArgs(requests)

    def after_run(self, run_context, run_values):
        _ = run_context
        self._next_step = run_values.results["global_step"]
        #logging.info("======model_name%s======step:%s=========="%(self.tag, str(self._next_step)))
        #if self._should_trace:
        if True:
            self._timer.update_last_triggered_step(self._next_step)
            group_dict = {}
            for group_key in self.group_list:
                group_dict[group_key] = set()
                for i in range((len(run_values.results[group_key].values))):
                    index = run_values.results[group_key].indices[i][0]
                    group_dict[group_key].add(run_values.results[group_key].values[i])
                    if self.gauc[group_key].has_key(run_values.results[group_key].values[i]) is False:
                        self.gauc[group_key][run_values.results[group_key].values[i]] = AUC()
                    if run_values.results["labels"][index] == 0.0:
                        self.gauc[group_key][run_values.results[group_key].values[i]].iterate(run_values.results["predictions"][index], 0, 1)
                    else:
                        self.gauc[group_key][run_values.results[group_key].values[i]].iterate(run_values.results["predictions"][index], 1, 0)
            for group_key in self.group_list:
                if self.merge == True:
                    auc_merge = 0.0
                    num_merge = 0.0
                    confidence_num = 1
                    skip_count = 0.0
                    for k, v in self.gauc[group_key].items():
                        if v.get_total_num() < confidence_num:
                            skip_count = skip_count + 1
                            continue
                        num_merge = num_merge + v.get_total_num()
                        auc_merge = auc_merge + v.terminate() * v.get_total_num()
                    if skip_count != len(self.gauc[group_key]):
                        auc_merge = auc_merge / num_merge
                        logging.info("model_name:%s, step:%s, group_name:%s, gauc:%s, total_num:%s, skip_ratio:%s"
                                     % (self.tag, str(self._next_step), group_key, str(auc_merge), str(num_merge),
                                        str(skip_count / len(self.gauc[group_key]))))
                else:
                    for k, v in self.gauc[group_key].items():
                        logging.info("model_name:%s, group_name:%s, value:%s, gauc:%s"
                                     % (self.tag, group_key, k, v.terminate()))
