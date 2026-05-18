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
  # "use_star_server=True",
  "stateless_ps=False",
  "client=1",
]

if __name__ == '__main__':
  partitions = 'ds=${train_parts}'
  # partitions = 'ds=20210301,ds=20210302,ds=20210303,ds=20210304,ds=20210305,ds=20210306,ds=20210307,ds=20210308,ds=20210309,ds=20210310,ds=20210311,ds=20210312,ds=20210313'

  source = odps_table(project='search_offline',
                      table='lsc_log_cvr_neg_one_fifth_orc_hash_nantong_expr',
                      access_id='REPLACE_WITH_ACCESS_ID',
                      access_key='REPLACE_WITH_ACCESS_KEY',
                      end_point='http://service-corp.odps.aliyun-inc.com/api',
                      partition=partitions)
  train = tf_train(source,
                   model_path='search_model/main_cotrain_streaming.py',
                   model_name="gtx_cvr_rankloss_adfeat_lpcadfeat_cartseq_predict",
                   user_params="../../train_conf/gtx_cvr/gtx_cvr_rankloss_adfeat_lpcadfeat_cartseq_predict.json",
                   sys_params=",".join(sys_params),
                   train_from_version='NEWEST-1',
                   train_from_model='gtx_cvr_rankloss_adfeat_lpcadfeat_cartseq',
                   env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,stop_timeout_in_second=600",
                   ps_num=80,
                   worker_num=10)
  print("success prepare tf_train!")

  with AOPClient("gtx_cvr_rankloss_adfeat_lpcadfeat_cartseq_predict") as client:
    client.add_code('./search_model.zip')
    client.add_runconf('../../run_conf/running_conf_gtx_pre.json')
    client.add_debug_version("aop_version_tf112")
    client.run(train)
