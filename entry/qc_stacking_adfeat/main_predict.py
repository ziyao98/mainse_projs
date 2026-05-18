from aop.client.aop_client import AOPClient
from aop.contrib.train.tf_train import tf_train
from aop import odps_table

print "heihei"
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
  partitions = 'ds=20221020'
  base_table = odps_table(project='search_algo',
                      table='mainse_rank_xfc_cvr_sample_hc',
                      access_id='REPLACE_WITH_ACCESS_ID',
                      access_key='REPLACE_WITH_ACCESS_KEY',
                      end_point='http://service-corp.odps.aliyun-inc.com/api',
                      partition=partitions)
  qc_table = odps_table(project='search_algo',
                      table='mainse_rank_xfc_cvr_adfeat_zy',
                      access_id='REPLACE_WITH_ACCESS_ID',
                      access_key='REPLACE_WITH_ACCESS_KEY',
                      end_point='http://service-corp.odps.aliyun-inc.com/api',
                      partition=partitions)
  source = [base_table, qc_table]

  train = tf_train(source,
                   fg_config='conf_fg.json',
                   model_path='search_model/main_cotrain_streaming.py',
                   model_name="pipeline_cvr_drop_maee_gender_qc_2month_v5_wsall_predict",
                   user_params="conf_train_predict.json",
                   sys_params=",".join(sys_params),
                   train_from_version='NEWEST',
                   train_from_model='pipeline_cvr_drop_maee_gender_qc_2month_v5_wsall',
                   env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,AM:stopRatio=0.90",
                   ps_num=80,
                   worker_num=10)
  print("success prepare tf_train!")

  with AOPClient("") as client:
    client.add_code('./search_model.zip')
    client.add_runconf('conf_run_predict.json')
    client.add_debug_version("aop_version_tf112")
    client.run(train)