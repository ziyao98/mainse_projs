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
    partitions = 'ds=20220817,ds=20220818,ds=20220819,ds=20220820,ds=20220821,ds=20220822,ds=20220823,ds=20220824,ds=20220825,ds=20220826,ds=20220827,ds=20220828,ds=20220829,ds=20220830,ds=20220831,ds=20220901,ds=20220902,ds=20220903,ds=20220904,ds=20220905,ds=20220906,ds=20220907,ds=20220908,ds=20220909,ds=20220910,ds=20220911,ds=20220912,ds=20220913,ds=20220914,ds=20220915,ds=20220916,ds=20220917,ds=20220918,ds=20220919,ds=20220920,ds=20220921,ds=20220922,ds=20220923,ds=20220924,ds=20220925,ds=20220926,ds=20220927,ds=20220928,ds=20220929,ds=20220930,ds=20221001,ds=20221002,ds=20221003,ds=20221004,ds=20221005,ds=20221006,ds=20221007,ds=20221008,ds=20221009,ds=20221010,ds=20221011,ds=20221012,ds=20221013,ds=20221014,ds=20221015,ds=20221016,ds=20221017,ds=20221018,ds=20221019,ds=20221020'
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
                     model_name="pipeline_cvr_drop_maee_gender_qc_2month_v5_wsall",
                     user_params="conf_train.json",
                     sys_params=",".join(sys_params),
                     train_from_version='NEW',
                     env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,AM:stopRatio=0.90",
                     ps_num=80,
                     worker_num=10)
    print("success prepare tf_train!")

    with AOPClient("") as client:
        client.add_code('./search_model.zip')
        client.add_runconf('conf_run.json')
        client.add_debug_version("aop_version_tf112")
        client.run(train)
