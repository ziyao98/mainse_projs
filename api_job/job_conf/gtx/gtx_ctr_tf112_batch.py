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
  "ENV:exit_when_chief_finish=true",
  # "use_star_server=True",
  "stateless_ps=False",
  "client=1",
]

if __name__ == '__main__':
  partitions = 'ds=${train_parts}'
  source = odps_table(project='search_rank',
                      table='lsc_log_ctr_neg_one_fifth_orc_hash_nantong',
                      access_id='REPLACE_WITH_ACCESS_ID',
                      access_key='REPLACE_WITH_ACCESS_KEY',
                      end_point='http://service-corp.odps.aliyun-inc.com/api',
                      partition=partitions)
  train = tf_train(source,
                   # new entry
                   model_path='search_model/main.py',
                   # new model
                   model_name="gtx_ctr_tf112_batch",
                   user_params="../../train_conf/gtx/gtx_ctr_tf112_batch.json",
                   sys_params=",".join(sys_params),
                   train_from_version='NEWEST',
                   # cp from batch model
                   train_from_model='gtx_ctr_tf112',
                   env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600",
                   ps_num=1,
                   worker_num=1)
  print("success prepare tf_train!")

  with AOPClient("gtx_ctr_tf112_batch") as client:
    client.add_code('./search_model.zip')
    # fake conf
    client.add_runconf('../../run_conf/running_conf_fake.json')
    client.add_debug_version("aop_version_tf112")
    client.run(train)