from collections import OrderedDict

import tensorflow as tf
from tensorflow.python.training import session_run_hook
from tensorflow.python.training.basic_session_run_hooks import SecondOrStepTimer
from tensorflow.python.training.session_run_hook import SessionRunArgs

from odps_sink import OdpsSink
from sample_odps_sink import SampleOdpsSink

from model_ops.tflog import tflogger as logger



def buildBatchTraceHook(odps_table,
                        snapshot_id,
                        trace_ops,
                        odps_project,
                        model_name,
                        worker_index,
                        trace_step=None,
                        trace_time=300,
                        odps_user='',
                        join_flag=False,
                        step=None):
  writer = OdpsSink(odps_table, odps_project, snapshot_id, odps_user)
  trace_hook = TraceBatchTensorHook(model_name, worker_index, trace_step, trace_time, writer, trace_ops, join_flag,
                                    step=step)
  return trace_hook


def buildSampleTraceHook(odps_table,
                         snapshot_id,
                         trace_ops,
                         odps_project,
                         model_name,
                         worker_index,
                         trace_step=None,
                         trace_time=300,
                         odps_user='',
                         join_flag=False,
                         step=None):
  writer = SampleOdpsSink(odps_table, odps_project, snapshot_id, odps_user)
  trace_hook = TraceSampleTensorHook(model_name, worker_index, trace_step, trace_time, writer, trace_ops, join_flag,
                                     step=step)
  return trace_hook


def buildTraceHook(odps_table,
                   snapshot_id,
                   trace_ops,
                   odps_project,
                   model_name,
                   worker_index,
                   odps_user='',
                   join_flag=False,
                   step=None):
  writer = SampleOdpsSink(odps_table, odps_project, snapshot_id, odps_user)
  trace_hook = TraceTensorHook(model_name, worker_index, writer, trace_ops, join_flag, step=step)
  return trace_hook


class TraceBatchTensorHook(session_run_hook.SessionRunHook):
  """Saves summaries every N steps."""

  def __init__(self,
               model_name="",
               worker_index=0,
               save_steps=100,
               save_secs=300,
               output_writer=None,
               trace_ops=None,
               join_flag=False,
               step=None):
    """Initializes a `SummarySaverHook`.

    Args:
      save_steps: `int`, save summaries every N steps. Exactly one of
          `save_secs` and `save_steps` should be set.
      save_secs: `int`, save summaries every N seconds.

    Raises:
      ValueError: Exactly one of scaffold or summary_op should be set.
    """
    self.worker_index = worker_index
    self.model_name = model_name
    if output_writer is None or trace_ops is None:
      raise ValueError("output_writer or trace_ops must be provided.")
    self._trace_ops = {}
    if isinstance(trace_ops, dict):
      self._trace_ops = trace_ops
    elif isinstance(trace_ops, list):
      for i in trace_ops:
        self._trace_ops[i] = i
    else:
      self._trace_ops[trace_ops] = trace_ops

    if join_flag:
      orig = self._trace_ops.keys()[0]
      join_key = orig
      orig = self._trace_ops[orig]
      for t in self._trace_ops:
        tmp = self._trace_ops[t]
        if tmp == orig:
          continue
        if orig.dtype != "string" and orig.dtype != "string_ref":
          print("orig", orig)
          orig = tf.as_string(orig)
        if tmp.dtype != "string" and tmp.dtype != "string_ref":
          print("tmp", tmp)
          tmp = tf.as_string(tmp)
        orig = tf.string_join([orig, tmp], separator=";")
        join_key = join_key + ";" + t
      self._trace_ops = {}
      self._trace_ops[join_key] = orig

    self._output_writer = output_writer
    self._timer = SecondOrStepTimer(
      every_secs=save_secs, every_steps=save_steps)
    self._next_step = None
    self._should_trace = True
    self.step = step

  def begin(self):
    self._requests1 = {"global_step": self.step}
    self._requests2 = {"global_step": self.step}
    for key in self._trace_ops:
      self._requests2[key] = self._trace_ops[key]

  def before_run(self, run_context):  # pylint: disable=unused-argument
    # self._should_trace = (self._next_step is None
    #                       or self._timer.should_trigger_for_step(
    #                           self._next_step))
    if self._should_trace:
      requests = self._requests2
    else:
      requests = self._requests1

    return SessionRunArgs(requests)

  def after_run(self, run_context, run_values):
    _ = run_context
    self._next_step = run_values.results["global_step"]
    if self._should_trace:
      self._timer.update_last_triggered_step(self._next_step)
      for key in self._trace_ops:
        self._output_writer.write(self._next_step, key,
                                  run_values.results[key], worker_index=self.worker_index, model_name=self.model_name)
      self._output_writer.flush()

  def end(self, session=None):
    if self._output_writer:
      self._output_writer.flush()
      self._output_writer.close()


class TraceSampleTensorHook(session_run_hook.SessionRunHook):
  """Saves summaries every N steps."""

  def __init__(self,
               model_name="",
               worker_index=0,
               save_steps=100,
               save_secs=300,
               output_writer=None,
               trace_ops=None,
               join_flag=False,
               step=None):
    """Initializes a `SummarySaverHook`.

    Args:
      save_steps: `int`, save summaries every N steps. Exactly one of
          `save_secs` and `save_steps` should be set.
      save_secs: `int`, save summaries every N seconds.

    Raises:
      ValueError: Exactly one of scaffold or summary_op should be set.
    """
    self.worker_index = worker_index
    self.model_name = model_name
    if output_writer is None or trace_ops is None:
      raise ValueError("output_writer or trace_ops must be provided.")
    self._trace_ops = OrderedDict()
    if isinstance(trace_ops, dict):
      for trace_op in trace_ops:
        if trace_ops[trace_op].dtype != "string" and trace_ops[trace_op].dtype != "string_ref":
          trace_ops[trace_op] = tf.as_string(trace_ops[trace_op])
        trace_ops[trace_op] = tf.reduce_join(trace_ops[trace_op], reduction_indices=[1], keep_dims=True, separator=' ')
        trace_ops[trace_op] = tf.reshape(trace_ops[trace_op], [-1, 1])
        self._trace_ops[trace_op] = trace_ops[trace_op]
    elif isinstance(trace_ops, list):
      for trace_op in trace_ops:
        trace_op = tf.as_string(trace_op)
        trace_op = tf.reduce_join(trace_op, reduction_indices=[1], keep_dims=True, separator=' ')
        trace_op = tf.reshape(trace_op, [-1, 1])
        self._trace_ops[trace_op] = trace_ops[trace_op]
    else:
      trace_op = tf.as_string(trace_ops)
      trace_op = tf.reduce_join(trace_op, reduction_indices=[1], keep_dims=True, separator=' ')
      trace_op = tf.reshape(trace_op, [-1, 1])
      self._trace_ops[trace_ops] = trace_op

    if join_flag:
      orig = self._trace_ops.keys()[0]
      join_key = orig
      orig = self._trace_ops[orig]
      for t in self._trace_ops:
        tmp = self._trace_ops[t]
        if tmp == orig:
          continue
        if orig.dtype != "string" and orig.dtype != "string_ref":
          print("orig", orig)
          orig = tf.as_string(orig)
        if tmp.dtype != "string" and tmp.dtype != "string_ref":
          print("tmp", tmp)
          tmp = tf.as_string(tmp)
        orig = tf.string_join([orig, tmp], separator=";")
        join_key = join_key + ";" + t
      self._trace_ops = {}
      self._trace_ops[join_key] = orig

    self._output_writer = output_writer
    self._timer = SecondOrStepTimer(
      every_secs=save_secs, every_steps=save_steps)
    self._next_step = None
    self._should_trace = True
    self.step = step

  def begin(self):
    self._requests1 = {"global_step": self.step}
    self._requests2 = {"global_step": self.step}
    for key in self._trace_ops:
      self._requests2[key] = self._trace_ops[key]

  def before_run(self, run_context):  # pylint: disable=unused-argument
    # self._should_trace = (self._next_step is None
    #                       or self._timer.should_trigger_for_step(
    #                           self._next_step))
    if self._should_trace:
      requests = self._requests2
    else:
      requests = self._requests1

    return SessionRunArgs(requests)

  def after_run(self, run_context, run_values):
    _ = run_context
    self._next_step = run_values.results["global_step"]
    if self._should_trace:
      self._timer.update_last_triggered_step(self._next_step)
      for key in self._trace_ops:
        self._output_writer.write(self._next_step, key,
                                  run_values.results[key], worker_index=self.worker_index, model_name=self.model_name)
      self._output_writer.flush()

  def end(self, session=None):
    logger.info("session end. "
                "call end() of TraceSampleTensorHook with self._output_writer: {}".format(self._output_writer))
    if self._output_writer:
      self._output_writer.flush(clear_buffer=True)
      self._output_writer.close()


class TraceTensorHook(session_run_hook.SessionRunHook):
  """Saves summaries every N steps."""

  def __init__(self,
               model_name="",
               worker_index=0,
               output_writer=None,
               trace_ops=None,
               join_flag=False,
               step=None):
    """Initializes a `SummarySaverHook`.

    Args:
      save_steps: `int`, save summaries every N steps. Exactly one of
          `save_secs` and `save_steps` should be set.
      save_secs: `int`, save summaries every N seconds.

    Raises:
      ValueError: Exactly one of scaffold or summary_op should be set.
    """
    self.worker_index = worker_index
    self.model_name = model_name
    if output_writer is None or trace_ops is None:
      raise ValueError("output_writer or trace_ops must be provided.")
    self._trace_ops = {}
    if isinstance(trace_ops, dict):
      self._trace_ops = trace_ops
    elif isinstance(trace_ops, list):
      for i in trace_ops:
        self._trace_ops[i] = i
    else:
      self._trace_ops[trace_ops] = trace_ops

    if join_flag:
      orig = self._trace_ops.keys()[0]
      join_key = orig
      orig = self._trace_ops[orig]
      for t in self._trace_ops:
        tmp = self._trace_ops[t]
        if tmp == orig:
          continue
        if orig.dtype != "string" and orig.dtype != "string_ref":
          print("orig", orig)
          orig = tf.as_string(orig)
        if tmp.dtype != "string" and tmp.dtype != "string_ref":
          print("tmp", tmp)
          tmp = tf.as_string(tmp)
        orig = tf.string_join([orig, tmp], separator=";")
        join_key = join_key + ";" + t
      self._trace_ops = {}
      self._trace_ops[join_key] = orig

    self._output_writer = output_writer
    self.step = step

  def begin(self):
    self._requests1 = {"global_step": self.step}
    self._requests2 = {"global_step": self.step}
    for key in self._trace_ops:
      self._requests2[key] = self._trace_ops[key]

  def before_run(self, run_context):  # pylint: disable=unused-argument
    requests = self._requests2
    return SessionRunArgs(requests)

  def after_run(self, run_context, run_values):
    _ = run_context
    self._next_step = run_values.results["global_step"]

    for key in self._trace_ops:
      self._output_writer.write(self._next_step, key,
                                run_values.results[key], worker_index=self.worker_index, model_name=self.model_name)
    self._output_writer.flush()

  def end(self, session=None):
    if self._output_writer:
      self._output_writer.flush()
      self._output_writer.close()
