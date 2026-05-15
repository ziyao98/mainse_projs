from prada_utils.job_meta import JobMetadata
import tensorflow as tf
from tensorflow.python.training import session_run_hook


class GlobalStepRestHook(session_run_hook.SessionRunHook):
    def __init__(self, global_step_reset, ckpt_dir, workflow_id):
        self._ckpt_dir = ckpt_dir
        self._workflow_id = workflow_id
        self._global_step_reset = global_step_reset

    def after_create_session(self, session, coord):
        jm = JobMetadata().init_from(self._ckpt_dir, quietly=True)
        if jm.get('workflow_id', None) == self._workflow_id:
            return
        session.run(self._global_step_reset)
