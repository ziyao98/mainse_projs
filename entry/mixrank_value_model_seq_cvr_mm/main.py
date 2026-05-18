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
    "ENV:IMAGE_READ_DFS_PREPARTITION_ENABLED=1"
    # "ENV:shuffle_within_ds=true", # train day by day
    "ENV:is_debug=True"
]

if __name__ == '__main__':
    partitions = 'ds=20241011'
    base_table = odps_table(project='search_offline',
                            table='mainse_mix_rank_ctr_expr_backbone_clean',
                            access_id='REPLACE_WITH_ACCESS_ID',
                            access_key='REPLACE_WITH_ACCESS_KEY',
                            end_point='http://service-corp.odps.aliyun-inc.com/api',
                            partition=partitions)
    bts_table1 = odps_table(project='search_offline',
                            table='mainse_mixrank_ctr_addfeat',
                            access_id='REPLACE_WITH_ACCESS_ID',
                            access_key='REPLACE_WITH_ACCESS_KEY',
                            end_point='http://service-corp.odps.aliyun-inc.com/api',
                            partition=partitions)
    source = [base_table, bts_table1]

    train = tf_train(source,
                     fg_config='conf_fg.json',
                     model_path='search_model/main_cotrain_streaming.py',
                     model_name="mixrank_value_model_seq_ctr_base",
                     user_params="conf_train.json",
                     sys_params=",".join(sys_params),
                     train_from_version='NEW',
                     train_from_model='mixrank_value_model_seq_ctr_base_new',
                     env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,AM:stopRatio=0.90",
                     ps_num=80,
                     worker_num=10)
    print("success prepare tf_train!")

    with AOPClient("mixrank_value_model_seq_ctr_base") as client:
        client.add_code('./search_model.zip')
        client.add_runconf('conf_run.json')
        # client.add_runconf('conf_run_only.json')
        client.add_debug_version("aop_version_tf112")
        # client.add_param("resourceQueueName", "mainse_xdl_na63_online_private_queue")
        client.run(train)
