from aop.client.aop_client import AOPClient
from aop.contrib.train.tf_train import tf_train
from aop import odps_table

sys_params = [
  "SYS:intra_op_parallelism_threads=48",
  "SYS:inter_op_parallelism_threads=48",
  "SYS:global_io_parallelism_threads=1",
  "ENV:zksession_timeout=300",
  "ENV:SAVE_CKPT_TIMEOUT_SEC=1800",
  "stateless_ps=False",
  "client=1",
]

if __name__ == '__main__':
  partitions = 'ds=20250506'
  source = odps_table(project='search_algo',
                            table='mainse_mixrank_xfc_spark_cvr_sample',
                            # table='mainse_mixrank_cvr_clean_addfeat',
                            access_id='REPLACE_WITH_ACCESS_ID',
                            access_key='REPLACE_WITH_ACCESS_KEY',
                            end_point='http://service-corp.odps.aliyun-inc.com/api',
                            partition=partitions)

  train = tf_train(source,
                   fg_config='conf_fg.json',
                   model_path='search_model/main_cotrain_streaming.py',
                   model_name="mixrank_value_cvr_big_model_spark_adname_pred",
                   user_params="conf_train_predict.json",
                   sys_params=",".join(sys_params),
                   train_from_version='202503292357',
                  #  train_from_model='mixrank_value_cvr_model_seq_atten2',
                   train_from_model='mixrank_value_cvr_big_model_adname_spark',
                   env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,AM:stopRatio=0.90",
                   ps_num=80,
                   worker_num=10)
  print("success prepare tf_train!")

  with AOPClient("mixrank_value_cvr_big_model_spark_adname_pred") as client:
    client.add_code('./search_model.zip')
    client.add_runconf('conf_run_only.json')
    client.add_debug_version("aop_version_tf112")
    client.add_param("resourceQueueName", "mainse_xdl_na63_online_private_queue")
    client.run(train)