import random
from collections import OrderedDict

import pai
import tensorflow as tf
from tensorflow.contrib import layers
from tensorflow.contrib.framework.python.ops import arg_scope
from tensorflow.python.framework import ops
from tensorflow.python.ops import variable_scope
from prada_utils import quant_util
import utils.checkpoint_utils_v2 as checkpoint_utils

import model_ops.optimizer_ops as myopt
from model_ops import learning_rate_ops, ngram_ops
from model_ops import ops as base_ops, metrics
from model_ops import utils
from model_ops.tflog import tflogger as logging
import offline_ops.rtp_feature_generator as rtp_fg

random.seed(1234)


class BaseModel(object):
  def __init__(self,
               model_config,
               training_config,
               fg,
               mc,
               name="CTR"):
    # Config.
    self.config = model_config
    self.training_config = training_config
    self.fg = fg
    self.mc = mc

    # self.worker_device = "/job:worker/task:{}".format(self.training_config.task_id)
    import os
    self.worker_device = "/job:{}/task:{}".format(os.environ['role_name'], self.training_config.task_id)

    # A batch of dict of id
    self.id = None

    # A batch of dict of feature-name & feature-value.
    self.features = None

    # A float32 Tensor with shape [batch_size, 1].
    self.label = None
    self.type = None
    self.soft_label = None

    # A float32 Tensor with shape [batch_size, 1].
    self.logits = None

    # A float32 Tensor with shape [batch_size, 1]. after sigmoid
    self.predictions = None

    # A float32 scalar Tensor; the total loss for the trainer to optimize.
    self.loss = None

    # A dict of metrics in graph.
    self.metrics = {}

    # A dict of sample_trace in graph.
    self.sample_trace_dict = OrderedDict()

    # A dict of batch_trace in graph.
    self.batch_trace_dict = {}

    # Model Name
    self.name = name

    # Define model variables collection
    self.collections_dnn_hidden_layer = "{}_dnn_hidden_layer".format(self.name)
    self.collections_dnn_hidden_output = "{}_dnn_hidden_output".format(self.name)

    self.column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns', 'ctr_score_columns', 'ranking_score_columns']
    self.dnn_column_blocks = ['user_columns', 'query_columns', 'item_columns', 'ui_columns', 'ctr_score_columns', 'ranking_score_columns']

    self.layer_dict = OrderedDict()


  def build_placeholder(self):
    self.is_training = self.config.is_training


  def gen_features(self, batch_data_list):
    if self.training_config.orc_reader:
      self.gen_features_orc(batch_data_list)
    else:
      self.gen_features_normal(batch_data_list)
    return None, None, None


  def setup_global_step(self):
    global_step = tf.Variable(
      initial_value=self.training_config.gs_init,
      name="global_step",
      trainable=False,
      dtype=tf.int64,
      collections=[tf.GraphKeys.GLOBAL_STEP, tf.GraphKeys.GLOBAL_VARIABLES])
    self.global_step = global_step


  # learning rate cold-start global step.
  def setup_cl_global_step(self):
    # single task step not in tf.GraphKeys.GLOBAL_STEP collection
    global_step = tf.Variable(
      initial_value=self.training_config.gs_init,
      name="{}_global_step".format(self.name),
      trainable=False,
      dtype=tf.int64,
      collections=[tf.GraphKeys.GLOBAL_VARIABLES])
    self.global_step = global_step
    tf.summary.scalar('global_step/' + self.global_step.name, self.global_step)

    # learning rate cold-start global step.
    if self.training_config.use_lr_cs:
      logging.info("DEBUG: use learning rate cold start.")
      lr_cs_gs = tf.Variable(
        initial_value=0,
        name="{}_lr_cs_gs".format(self.name),
        trainable=False,
        dtype=tf.int64,
        collections=[tf.GraphKeys.GLOBAL_VARIABLES])
      self.lr_cs_gs = lr_cs_gs
      self.lr_cs_gs_add = tf.assign_add(self.lr_cs_gs, 1, use_locking=True)
      tf.summary.scalar('global_step/' + self.lr_cs_gs.name, self.lr_cs_gs)


  def setup_saver(self):
    logging.info("setup saver")
    from tensorflow.python.framework import ops
    self.saver = tf.train.Saver(max_to_keep=self.training_config.max_checkpoints_to_keep,
                                sharded=True,
                                allow_empty=True,
                                builder=pai.utils.PartialRestoreSaverBuilder())
    ops.add_to_collection(ops.GraphKeys.SAVERS, self.saver)


  def embedding_layer(self):
    with tf.variable_scope(name_or_scope="Embedding_Layer",
                           partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.embedding_partitino_size),
                           reuse=tf.AUTO_REUSE) as scope:
      # if self.training_config.do_diff is True:
      #   target_vb = self.features['vb']
      #   target_vb = tf.expand_dims(target_vb, axis=1)
      #   temp_vb = self.features['offline_page_seq_diff_vb']
      #   temp_vb = temp_vb - target_vb
      #   self.features['offline_page_seq_diff_vb'] = temp_vb
      #   target_vu = self.features['vu']
      #   target_vu = tf.expand_dims(target_vu, axis=1)
      #   temp_vu = self.features['offline_page_seq_diff_vu']
      #   temp_vu = temp_vu - target_vu
      #   self.features['offline_page_seq_diff_vu'] = temp_vu
      # else:
      #   logging.warn('No offline_page_seq_vb2')

      if self.training_config.change_bid is True and self.training_config.predict is True:
        self.features['qzt_bid_price'] = self.features['qzt_bid_price'] * self.training_config.monotonicity_w

      for block_name in self.column_blocks:
        if (not self.mc.has_block(block_name) or
            len(self.mc.get_column_names_by_block_name(block_name)) == 0):
          logging.warn('[Fetch embedding, mc conf] does not has block : {}'.format(block_name))
          continue
        column_names = self.mc.get_column_names_by_block_name(block_name)
        self.layer_dict[block_name] = layers.input_from_feature_columns(self.features,
                                                                        self.fg.feature_columns_from_column_names(
                                                                          column_names),
                                                                        scope=scope) 

    if self.config.warmstart and self.config.embedding_checkpoint_dir is not None:
      with tf.name_scope(name="Partially_recovery"):
        logging.info('Init ckpt from Embedding_Layer/ to Embedding_Layer/')
        checkpoint_utils.init_from_checkpoint(self.config.embedding_checkpoint_dir,
                                              {"Embedding_Layer/": "Embedding_Layer/"},
                                              restore_versions=self.training_config.restore_versions)
        logging.info('Init ckpt from seq_input_from_feature_columns/ to seq_input_from_feature_columns/')
        checkpoint_utils.init_from_checkpoint(self.config.embedding_checkpoint_dir,
                                              {
                                                "seq_input_from_feature_columns/": "seq_input_from_feature_columns/"},
                                              restore_versions=self.training_config.restore_versions)

  def dnn_layer(self):
    dnn_layer = []
    for block_name in self.dnn_column_blocks:
      if not self.layer_dict.has_key(block_name):
        logging.warn('[DNN layer, layer dict] does not has block : {}'.format(block_name))
        continue
      dnn_layer.append(self.layer_dict[block_name])

    dnn_layer_add_feat = []
    for block_name in self.dnn_add_feat_columns_blocks:
      if not self.layer_dict.has_key(block_name):
        logging.warn('[DNN layer, layer dict] does not has block : {}'.format(block_name))
        continue
      dnn_layer_add_feat.append(self.layer_dict[block_name])

    with tf.variable_scope(name_or_scope="{}_Score_Network".format(self.name),
                           partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.dnn_partition_size)):
      self.dnn_net = tf.concat(values=dnn_layer, axis=1)
      with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
        for layer_id, num_hidden_units in enumerate(self.config.dnn_hidden_units):
          with variable_scope.variable_scope("hiddenlayer_{}".format(layer_id)) as dnn_hidden_layer_scope:
            self.dnn_net = layers.fully_connected(
              self.dnn_net,
              num_hidden_units,
              utils.getActivationFunctionOp(self.config.activation_op),
              scope=dnn_hidden_layer_scope,
              variables_collections=[self.collections_dnn_hidden_layer],
              outputs_collections=[self.collections_dnn_hidden_output],
              normalizer_fn=layers.batch_norm,
              normalizer_params={"scale": True, "is_training": self.is_training})

  def logits_layer(self):
    with tf.variable_scope(name_or_scope="{}_Logits".format(self.name),
                           partitioner=base_ops.partitioner(self.config.ps_num,
                                                            self.training_config.dnn_partition_size)) as dnn_logits_scope:
      with arg_scope(base_ops.model_arg_scope(weight_decay=self.training_config.dnn_l2_reg)):
        self.logits = layers.linear(
          self.dnn_net,
          1,
          scope=dnn_logits_scope,
          variables_collections=[self.collections_dnn_hidden_layer],
          outputs_collections=[self.collections_dnn_hidden_output])

  def build_model(self):
    self.embedding_layer()
    self.dnn_layer()
    self.logits_layer()

  def update_op(self):
    update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
    self.update_ops = []
    for update_op in update_ops:
      if update_op.name.startswith(self.name):
        self.update_ops.append(update_op)

  def reg_loss(self):
    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    self.reg_losses = []
    for reg_loss in reg_losses:
      if reg_loss.name.startswith(self.name):
        self.reg_losses.append(reg_loss)
    self.reg_loss = tf.reduce_sum(self.reg_losses)

  def training_op(self):
    if self.training_config.predict:
      self.train_op = None
      return
    learning_rate_decay_cs = lambda lr, gs: learning_rate_ops.lr_cold_start(
      self.training_config.initial_learning_rate,
      gs,
      self.training_config.lrcs_init_lr,
      self.training_config.lrcs_init_step)
    with tf.variable_scope(name_or_scope="Optimize_Layer",
                           reuse=tf.AUTO_REUSE):
      if self.training_config.use_lr_cs:
        gs = self.lr_cs_gs
        self.update_ops.append(self.lr_cs_gs_add)
      else:
        gs = tf.train.get_or_create_global_step()
      gs_for_ev_optimizer = tf.train.get_or_create_global_step()
      logging.info("Global_step:{},{}".format(self.name, str(self.global_step)))
      logging.info("Global_step_cs:{},{}".format(self.name, str(gs)))
      logging.info("Global_step_for_ev_optimizer:{},{}".format(self.name, str(gs_for_ev_optimizer)))
      logging.info("Model_name:{},train_op_final_loss:{}".format(self.name, str(self.loss)))
      self.train_op, _, _ = myopt.optimize_loss(
        loss=self.loss,
        global_step=self.global_step,
        learning_rate=self.training_config.initial_learning_rate,
        optimizer=utils.getOptimizer(self.training_config,
                                     global_step=gs,
                                     learning_rate=self.training_config.initial_learning_rate,
                                     learning_rate_decay_fn=learning_rate_decay_cs,
                                     gs_for_ev_optimizer=gs_for_ev_optimizer),
        update_ops=self.update_ops,
        clip_gradients=self.training_config.clip_gradients,
        variables=ops.get_collection(ops.GraphKeys.TRAINABLE_VARIABLES),
        # learning_rate_decay_fn=learning_rate_decay_cs,
        increment_global_step=True,
        summaries=myopt.OPTIMIZER_SUMMARIES)

  def loss_op(self):
    with tf.name_scope("{}_Loss_Op".format(self.name)):
      label = self.label
      self.loss = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(
          logits=self.logits,
          labels=label))
      self.loss = self.loss + self.reg_loss

  def mark_output(self):
    with tf.name_scope("{}_Mark_Output".format(self.name)):
      logistic = tf.identity(self.predictions, name="rank_predict")

  def predictions_op(self):
    with tf.name_scope("{}_Predictions_Op".format(self.name)):
      self.predictions = tf.sigmoid(self.logits)
    # if self.training_config.npu_cal_data:
    #   with tf.device(self.worker_device):
    #     self.quant_predictions = quant_util.quant_summary(
    #       rank_predicts=[self.predictions],
    #       regexs=['.*Main_Score_Network.*', '.*main_net.*'])

  def metrics_op(self):
    with tf.name_scope("{}_Metrics".format(self.name)):
      with tf.device(self.worker_device):
        label = self.label
        self.current_auc, self.total_auc = metrics.auc(labels=label,
                                                       predictions=self.predictions,
                                                       num_thresholds=2000)
        if hasattr(self, 'quant_predictions'):
          quant_current_auc, quant_total_auc = metrics.auc(
            labels=label,
            predictions=self.quant_predictions,
            num_thresholds=2000)
          self.metrics['scalar/quant_auc'] = quant_current_auc
          self.metrics['scalar/quant_total_auc'] = quant_total_auc
          self.metrics['scalar/quant_auc_diff'] = quant_current_auc - self.current_auc
          self.metrics['scalar/quant_total_auc_diff'] = quant_total_auc - self.total_auc
      # scalar
      self.metrics['scalar/loss'] = self.loss
      self.metrics['scalar/reg_loss'] = self.reg_loss
      self.metrics['scalar/auc'] = self.current_auc
      self.metrics['scalar/total_auc'] = self.total_auc
      self.metrics['scalar/label_mean'] = tf.reduce_mean(label)
      self.metrics['scalar/logits_mean'] = tf.reduce_mean(self.logits)
      self.metrics['scalar/predictions_mean'] = tf.reduce_mean(self.predictions)

  def summary_op(self):
    with tf.name_scope("{}_Metrics_Scalar".format(self.name)):
      for key, metric in self.metrics.items():
        tf.summary.scalar(name=key, tensor=metric)

    with tf.name_scope("{}_Layer_Summary".format(self.name)):
      base_ops.add_norm2_summary(self.collections_dnn_hidden_layer)
      base_ops.add_dense_output_summary(self.collections_dnn_hidden_output)
      base_ops.add_weight_summary(self.collections_dnn_hidden_layer)

    with tf.name_scope('{}_Embedding_Summary'.format(self.name)):
      for block_name, layer in self.layer_dict.items():
        if not self.mc.has_block(block_name):
          continue
        base_ops.add_embed_layer_norm(layer,
                                      self.fg.feature_columns_from_column_names(
                                        self.mc.get_column_names_by_block_name(
                                          block_name)))
    if self.training_config.embedding_variable:
      with tf.name_scope('{}_Embedding_Count'.format(self.name)):
        from tensorflow.python.ops.kv_variable_ops import EmbeddingVariable
        ev = []
        for v in (tf.global_variables()):
          if isinstance(v, EmbeddingVariable):
            ev.append(v)
        # logging.info("ev : {}".format(ev))
        f_names = []
        for block_name, layer in self.layer_dict.items():
          if not self.mc.has_block(block_name):
            continue
          feature_column_name = self.mc.get_column_names_by_block_name(block_name)
          f_names += feature_column_name
        # logging.info("f_names : {}".format(f_names))
        op = {}
        f_names = set(f_names)
        for f in f_names:
          f = f + '_shared_embedding'
          for v in ev:
            if f in v.name and 'Optimize_Layer' not in v.name:
              t_c = v.total_count()[0]
              t_c = tf.cast(t_c, tf.int64)
              if op.has_key(f):
                op[f] = tf.add(op[f], t_c)
              else:
                op[f] = t_c
        print op
        # logging.info("op : {}".format(op))
        for k, v in op.items():
          tf.summary.scalar(name=k, tensor=v)

  @property
  def model_name(self):
    return self.name

  def build(self):
    """Creates all ops for training and evaluation."""
    self.build_placeholder()
    self.build_model()
    self.setup_global_step()
    self.reg_loss()
    self.loss_op()
    self.update_op()
    self.training_op()
    self.setup_saver()
    self.predictions_op()
    self.mark_output()
    self.metrics_op()
    self.summary_op()
    self.trace_sample_op()

  def build_main_part(self):
    """Creates all ops for training and evaluation."""
    self.build_placeholder()
    self.build_model()
    self.setup_cl_global_step()
    self.reg_loss()
    self.loss_op()
    self.update_op()
    self.training_op()
    self.predictions_op()
    self.mark_output()
    self.metrics_op()
    self.summary_op()
    self.trace_sample_op()

  def trace_sample_op(self):
    self.sample_trace_dict["id"] = self.id
    self.sample_trace_dict["predictions"] = self.predictions
    self.sample_trace_dict["label"] = self.features["label"]
    self.sample_trace_dict["is_p4p"] = tf.sparse_tensor_to_dense(self.features["is_p4p"], default_value="false")
    for feature in self.training_config.gauc:
      try:
        self.sample_trace_dict[feature] = tf.sparse_tensor_to_dense(self.features[feature], default_value="")
      except:
        self.sample_trace_dict[feature] = self.features[feature]


  def gen_features_normal(self, batch_data_list):
    features = rtp_fg.parse_genreated_fg(self.fg.feature_conf, batch_data_list[1])
    features = self.reset_feature(features)
    features['label'] = tf.reshape(tf.string_to_number(batch_data_list[2], out_type=tf.float32), [-1, 1])
    features['id'] = tf.reshape(batch_data_list[0], [-1, 1])

    if self.training_config.use_staged:
      logging.warn('use_staged -==- !')
      features = pai.data.prefetch(features, capacity=4, num_threads=4,
                                   closed_exception_types=(tf.errors.OutOfRangeError,))
    else:
      logging.warn('not use_staged -==- !')
    self.features = features
    self.label = features['label']
    self.id = features['id']

  def gen_features_orc(self, batch_data_list):
    features = self.rename_features(batch_data_list)
    features = self.reset_feature(features)
    features['label'] = tf.reshape(tf.cast(features["label"], tf.float32), [-1, 1])
    features['label'] = tf.cast(tf.reshape(features["label"], [-1, 1]), dtype=tf.float32)

    if self.training_config.reader == 'holo':
      # features['id'] = tf.reshape(features['uniqueId'], [-1, 1])
      if self.config.change_label and not self.training_config.predict:
        if self.name == "CTR" or self.name == "ctr":
            label = tf.cast(features['ipv'], dtype=tf.float32)
        elif self.name == "CVR" or self.name == "cvr":
            label = tf.cast(features['pay'], dtype=tf.float32)
        features['label'] = tf.cast(label, dtype=tf.float32)
    else:
      features['id'] = tf.reshape(features['id'], [-1, 1])
    if self.training_config.use_staged:
      logging.warn('use_staged -==- !')
      features = pai.data.prefetch(features, capacity=4,
                                   num_threads=4,
                                   closed_exception_types=(tf.errors.OutOfRangeError,))
    else:
      logging.warn('not use_staged -==- !')
    self.features = features
    self.label = features['label']
    self.id = features['id']

  def rename_features(self, batch_data_list):
    prefix = 'feature_'
    renamed_batch_data_list = {}
    for key, tensor in batch_data_list.iteritems():
      if key.startswith(prefix):
        renamed_batch_data_list[key[len(prefix):]] = tensor
      else:
        renamed_batch_data_list[key] = tensor
    return renamed_batch_data_list

  def reset_feature(self, features):
    def reset_zero_item(feature, shape_like):
      if isinstance(feature, tf.Tensor):
        return tf.zeros_like(feature)
      else:
        return tf.SparseTensor(shape_like.indices, tf.zeros_like(shape_like.values), shape_like.dense_shape)

    def rest_empty(shape_like):
      return tf.SparseTensor(tf.constant([], dtype=tf.int64, shape=[0, 2]),
                             tf.constant([], dtype=tf.string, shape=[0]), shape_like.dense_shape)

    def reset_zero(feature):
      if isinstance(feature, tf.Tensor):
        return tf.zeros_like(feature)
      else:
        return tf.SparseTensor(feature.indices, tf.zeros_like(feature.values), feature.dense_shape)

    for feature in self.training_config.rest_empty_feat:
      if feature in features:
        logging.info("['reset %s to zero']" % feature)
        features[feature] = rest_empty(features[feature])

    for feature in self.training_config.reset_features_user:
      if feature in features:
        logging.info("['reset %s to zero']" % feature)
        features[feature] = reset_zero(features[feature])
      else:
        logging.info("['reset %s to zero failed']" % feature)

    for feature in self.training_config.reset_seq_features:
      if '__' not in feature:
        continue
      block_name = feature.split('__')[0]
      feat = feature.split('__')[1]
      max_len = self.fg.get_seq_len_by_block_name(block_name)
      for i in range(max_len):
        feature = block_name + '_' + str(i) + '_' + feat
        if feature in features:
          logging.info("['reset %s to zero']" % feature)
          features[feature] = reset_zero(features[feature])
        else:
          logging.info("['reset %s to zero failed']" % feature)

    for feature in self.training_config.reset_features_item:
      if feature in features:
        logging.info("['reset %s to zero']" % feature)
        features[feature] = reset_zero_item(features[feature], features['item_id_d'])
      else:
        logging.info("['reset %s to zero failed']" % feature)

    return features
