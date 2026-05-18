from aop.client.aop_client import AOPClient
from aop.contrib.train.tf_train import tf_train
from aop import odps_table

print "heihei"
sys_params = [
  "ENV:enable_hippo_onednn=true",
  "SYS:intra_op_parallelism_threads=48",
  "SYS:inter_op_parallelism_threads=48",
  "SYS:global_io_parallelism_threads=1",
  "ENV:zksession_timeout=300",
  "ENV:SAVE_CKPT_TIMEOUT_SEC=1800",
  "stateless_ps=False",
  "client=1",
]

if __name__ == '__main__':
#   partitions = 'ds=20230325'
  partitions = 'ds=20230718'

  base_table = odps_table(project='search_algo',    #
                      table='mainse_rank_xfc_ctr_sample_hc',
                      access_id='REPLACE_WITH_ACCESS_ID',
                      access_key='REPLACE_WITH_ACCESS_KEY',
                      end_point='http://service-corp.odps.aliyun-inc.com/api',
                      partition=partitions)
  bts_table = odps_table(project='search_offline',
                         table='page_seq_tiled_hash_cluster_add_diff_ctr',
                         access_id='REPLACE_WITH_ACCESS_ID',
                         access_key='REPLACE_WITH_ACCESS_KEY',
                         end_point='http://service-corp.odps.aliyun-inc.com/api',
                         partition=partitions)
  source = [base_table, bts_table]

  train = tf_train(source,
                   model_path='search_model/main_cotrain_streaming.py',
                   model_name="ctr_stacking_base_model_vb_diff_pred",     #
                   user_params="conf_train_predict2.json",
                   sys_params=",".join(sys_params),
                #    train_from_version='NEWEST',
                   train_from_version='202307281021',          #
                   train_from_model='ctr_stacking_base_model_vb_diff',   #
                   env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,stop_timeout_in_second=600",
                   ps_num=80,
                   worker_num=10)
  print("success prepare tf_train!")

  with AOPClient("ctr_stacking_base_model_vb_diff_pred") as client:
    client.add_code('./search_model.zip')
    client.add_runconf('conf_run_predict.json')
    client.add_debug_version("aop_version_tf112")
    client.run(train)