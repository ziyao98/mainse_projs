import time

import tensorflow as tf
from tensorflow.python.platform import tf_logging as logging
from tensorflow.python.training import session_run_hook
from tensorflow.python.training.basic_session_run_hooks import CheckpointSaverHook


class SavingObj(object):
  def __init__(self,
               is_saving,
               set_saving_true,
               set_saving_false):
    self.is_saving = is_saving
    self.set_saving_true = set_saving_true
    self.set_saving_false = set_saving_false


class SyncCheckpointSaverHook(CheckpointSaverHook):
  def __init__(self,
               checkpoint_dir,
               saving_obj,
               save_secs=None,
               save_steps=None,
               saver=None,
               checkpoint_basename="model.ckpt",
               scaffold=None,
               save_sync=True,
               listeners=None):
    self.saving_obj = saving_obj
    super(SyncCheckpointSaverHook, self).__init__(
      checkpoint_dir,
      save_secs,
      save_steps,
      saver,
      checkpoint_basename,
      scaffold,
      save_sync,
      listeners)

  @staticmethod
  def declare_is_saving():
    with tf.device("/job:ps/task:0"):
      is_saving = tf.Variable(initial_value=False,
                              name='is_saving_chekcpoint',
                              dtype=tf.bool,
                              trainable=False,
                              collections=[])
      set_saving_true = tf.assign(is_saving, value=True, name='set_saving_true')
      set_saving_false = tf.assign(is_saving, value=False, name='set_saving_false')
    return SavingObj(is_saving, set_saving_true, set_saving_false)

  def reset_is_saving(self, session):
    session.run(self.saving_obj.set_saving_false, {'training:0': False})

  def after_run(self, run_context, run_values):
    stale_global_step = run_values.results
    if self._timer.should_trigger_for_step(stale_global_step + 1):
      # get the real value after train op.
      global_step = run_context.session.run(self._global_step_tensor, {'training:0': False})
      if self._timer.should_trigger_for_step(global_step):
        last_triggered_step = self._timer.last_triggered_step()
        self._timer.update_last_triggered_step(global_step)
        # Perf. issue, skip unnecessary save CKPT
        # Don't save CKPT in first step after restore
        # Do save CKPT in step-1 with an empty CKPT
        if last_triggered_step is None and global_step > 1:
          return
        logging.info('sync save checkpoint begin')
        run_context.session.run(self.saving_obj.set_saving_true, {'training:0': False})
        self._save(run_context.session, global_step)
        run_context.session.run(self.saving_obj.set_saving_false, {'training:0': False})
        logging.info('sync save checkpoint end')


class WaitCheckpointSaveDoneHook(session_run_hook.SessionRunHook):
  def __init__(self, is_saving):
    self._is_saving = is_saving

  def before_run(self, run_context):
    return session_run_hook.SessionRunArgs(self._is_saving)

  def after_run(self, run_context, run_values):
    is_saving = [run_values.results]
    while is_saving[0]:
      logging.info('wait checkpoint save done')
      time.sleep(10)
      is_saving[0] = run_context.session.run(self._is_saving, {'training:0': False})
