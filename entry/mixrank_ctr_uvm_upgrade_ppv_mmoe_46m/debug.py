from aop.client.aop_client import AOPClient
from aop.contrib.train.tf_train import tf_train
from aop import odps_table

sys_params = [
    "SYS:intra_op_parallelism_threads=48",
    "SYS:inter_op_parallelism_threads=48",
    "SYS:global_io_parallelism_threads=1",
    "ENV:zksession_timeout=300",
    "ENV:SAVE_CKPT_TIMEOUT_SEC=1800",
    "ENV:EnableAsyncGrad=True",
    "ENV:EnableBatchNormAsyncGrad=True",
    "stateless_ps=False",
    "client=1",
    "ENV:is_debug=True"
]

if __name__ == '__main__':
    partitions = 'ds=20260206'
    train = tf_train('',
                     fg_config='conf_fg.json',
                     model_path='search_model/main_cotrain_streaming.py',
                     model_name="debug_mixrank_ctr_uvm_upgrade_ppv_mmoe_46m",
                     user_params="conf_train_debug.json",
                     sys_params=",".join(sys_params),
                     train_from_version='NEW',
                     train_from_model='NEW',
                     env_params="AM:enableDynamicResource=false,AM:heartBeatTimeout=600,UNIQ_IN_WORKER=true,AM:enableSlowTaskRecover=true,AM:restartZombieWorker=true,AM:stopRatio=0.90",
                     ps_num=80,
                     worker_num=10)
    print("success prepare tf_train!")

    with AOPClient("debug_mixrank_ctr_uvm_upgrade_ppv_mmoe_46m") as client:
        client.add_code('./search_model.zip')
        client.add_runconf('conf_run_debug.json')
        client.add_debug_version("aop_version_tf112")
        client.run(train)