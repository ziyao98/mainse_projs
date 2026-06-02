# -*-coding:utf-8-*-

import os

import kfp.dsl as dsl
from nebula_component.nebula_component import create_op_from_component


@dsl.pipeline(
    name='mixrank ctr yc sx v0 baseline',
    description='mixrank ctr yc sx v0 baseline without sid features'
)
def run():
    git_info = "git@gitlab.alibaba-inc.com:search_algorithm/search_model.git"
    git_branch = "mixrank_ctr_yc_sx_v0"

    debugVersion = 'aop_version_tf112'
    platform_params = {
        "exclusive_mode": "TAG",
        "debugVersion": debugVersion,
        "resourcePackage": "tf_ppu810e",
        "resourceQueueName": "mainse_lq_PPU",
        "notifySuccess": "true",
        "adjustResourceBySample": "false",
        "enableRdma": "false",
        "openstorageUseInproc": "false",
    }

    advanced_params = {
        "SYS:intra_op_parallelism_threads": "64",
        "SYS:inter_op_parallelism_threads": "64",
        "SYS:global_io_parallelism_threads": "2",
        "SYS:server_intra_op_parallelism_threads": "64",
        "SYS:server_inter_op_parallelism_threads": "64",
        "ENV:SAVE_CKPT_TIMEOUT_SEC": "7200",
        "ENV:SESSION_RUN_TIMEOUT_SEC": "7200",
        "ENV:ENABLE_GFLOPS": "false",
        "ENV:enable_hippo_onednn": "false",
        "ENV:UNIQ_IN_WORKER": "false",
        "ENV:tensor_fuse": "true",
        "ENV:ShowRecvTensor": "true",
        "ENV:OPT_SEQUENCE_MASK": "true",
        "ENV:shuffle_within_ds": "true",
        "ENV:MAX_GPU_MEM_EXTEND": "1073741824",
        "ENV:TF_GPU_THREAD_MODE": "gpu_private",
        "ENV:TF_GPU_THREAD_COUNT": "4",
        "ENV:TF_GPU_EVENT_THREAD_COUNT": "4",
        "ENV:EnableAsyncGrad": "true",
        "ENV:EnableBatchNormAsyncGrad": "true",
        "ENV:FINISH_BY_WORKER_QUEUE_RATIO": "-1",
        "ENV:ENABLE_H2D_OPT": "true",
        "ENV:H2D_VERSION": "v2",
        "ENV:ENABLE_PAIIO_HASH_V2": "true",
        "ENV:ENABLE_EMBEDDING_FUSION_V2": "true",
        "ENV:SKIP_INIT_OP_OPTMIZER": "true",
        "ENV:ENABLE_OPT_RAGGED_TENSOR": "true",
        "ENV:ENABLE_OPT_ORC_MEM_V2": "true",
        "ENV:ENABLE_OPT_TRAINING_PLACEHOLDER": "true",
        "ENV:ENABLE_EMB_CACHE": "true",
        "ENV:ENABLE_OPT_SPARSE_SEGMENT_MEAN": "true",
        "ENV:IMAGE_READ_DFS_PREPARTITION_ENABLED": "1",
        "ENV:IMAGE_READ_TABLE_CAPACITY": "10240",
        "ENV:IMAGE_READ_THREAD_NUM": "64",
        "SYS:update_malloc": "true",
        "ENV:LD_PRELOAD": "./env1/plib/libtcmalloc_minimal.so",
        "ENV:TCMALLOC_MAX_TOTAL_THREAD_CACHE_BYTES": "1073741824",
        "ENV:TCMALLOC_AGGRESSIVE_DECOMMIT": "1",
        "ENV:MALLOC_ARENA_MAX": "0",
        "ENV:OPT_ORC_MEM_RATE": "4",
        "ENV:AOP_FUSION": "select,constant,sparse",
        "ENV:ENABLE_REMOTE_CPU": "true",
        "ENV:PACK_GRAD": "true",
        "ENV:halo_agent_thread_pool_size": "32",
    }

    run_script_path = 'main_cotrain_streaming.py'
    workspace_prefix = "/entry/%s" % "mixrank_value_model_seq_ctr_slot"
    fg_conf_path = "%s/conf_fg_nid.json" % workspace_prefix
    running_conf_path = "%s/conf_run_ppu.json" % workspace_prefix
    train_conf_path = "%s/conf_train.json" % workspace_prefix
    predict_conf_path = "%s/conf_train_predict.json" % workspace_prefix

    access_id = os.environ.get("ODPS_ACCESS_ID", "")
    access_key = os.environ.get("ODPS_ACCESS_KEY", "")
    end_point = "http://service-corp.odps.aliyun-inc.com/api"
    odps_project = "search_offline"
    odps_table = "mainse_mixrank_xfc_ctr_sample"

    train_ds = "20260525,20260524,20260523,20260522,20260521,20260520"
    train_parts = train_ds
    print("    train_ds_list:", train_parts)

    eval_ds = "20260526"
    eval_parts = eval_ds
    print("    eval_ds_list:", eval_parts)

    model_name = "mixrank_ctr_model_yc_sx_v0"
    rtp_table_name = "mixrank_ctr_model_yc_sx_v0"

    train_from_version = ""
    train_from_model = ""

    customized_functions = {
        "min_max_scalar": {
            "open": True,
            "interval": 1
        },
        "save_ckpt_before_exit": {
            "open": True,
            "global_auc_threshold": 0.65,
            "current_auc_threshold": 0.65,
            "enable_check_weights": True,
            "max_continuous_aliivr_alarm_num": 2
        },
        "sync_ckpt": {
            "open": True,
            "global_auc_threshold": 0.65,
            "current_auc_threshold": 0.65,
            "enable_check_weights": True,
            "max_continuous_aliivr_alarm_num": 2
        },
        "timeline_hook": {
            "open": False,
            "worker_id_seed": 50,
            "save_secs": 1800,
            "show_memory": False
        },
        "train_summary": {
            "open": True,
            "save_steps": 3000
        },
        "send_incr_vars": {
            "reuse_topic": False,
            "open": True,
            "first_trigger_time": 99999999,
            "interval_time": 9999999,
            "rtp_table_name": rtp_table_name,
            "rtp_table_topic": rtp_table_name + "_" + train_ds,
            "output_collection": "mlp_output_collection",
            "global_auc_threshold": "0.9999",
            "current_auc_threshold": "0.9999"
        }
    }

    cotrain_conf = {
        "use_lr_cs": "false",
        "npu_cal_data": "false",
        "use_staged": "false",
        "orc_reader": "true",
        "model_type": "base_mixrank_value_model_seq_ctr_slot",
        "cotrain_conf": "conf_task_seq_slot.json",
        "optimizer": "AdagradDecayV2",
        "decay_step": "14971244880",
        "decay_rate": "0.99999999",
        "embedding_variable": "true",
        "atten_mode": "ln",
        "dnn_hidden_units": "512|512|256|256|128|64",
        "bias_dnn_hidden_units": "256|64",
        "steps_to_live": "20000000",
        "file_shuffle": "true",
        "restore_versions": "true",
        "gauc": "is_p4p",
        "atten_columns": "item_columns|ui_columns|ranking_score_columns"
    }

    common_train_extend = {
        "automatic_stage_variable_as_start_nodes": True,
        "automatic_stage": True,
        "automatic_stage_capacity": 6,
        "automatic_stage_num_threads": 6,
        "automatic_stage_for_gather": True,
        "automatic_stage_for_gather_capacity": 2,
        "automatic_stage_num_for_gather_threads": 1,
        "automatic_stage_max_byte_to_pack": 102400000,
        "automatic_stage_remove_useless_nodes": True,
        "node_place": {
            "enable": 1,
            "clear_all": 1,
            "force_all_cpu": 0,
            "auto_set_by_rules": 1,
            "enable_rules": [
                "GPR_CtrInA100"
            ]
        },
        "paiio_hash_exclusive_features": {
            "CTR": [
                "is_p4p"
            ]
        }
    }

    train_conf_extend = dict(common_train_extend)
    train_conf_extend.update({
        "customized_functions": customized_functions,
        "cotrain_conf": cotrain_conf,
        "conf_prefix": workspace_prefix + "/",
        "source": {
            "CTR": [
                {
                    "sample_name": odps_table,
                    "odps_project": odps_project,
                    "odps_table": odps_table,
                    "train_parts": train_parts,
                    "eval_parts": train_parts,
                    "odps_partitions": train_parts,
                    "seq_extracted": False,
                    "need_transpose": False,
                    "is_debug": False,
                    "odps_table_threads": 6,
                    "access_id": access_id,
                    "access_key": access_key,
                    "end_point": end_point,
                    "type": "odps_table"
                }
            ]
        }
    })

    train_op = create_op_from_component(
        'aop_train',
        display_name="train_%s" % model_name,
        git_info=git_info,
        branch=git_branch,
        model_name=model_name,
        run_script=run_script_path,
        fg_conf=fg_conf_path,
        resource_conf=running_conf_path,
        train_from_version=train_from_version,
        train_from_model=train_from_model,
        train_conf=train_conf_path,
        train_conf_extend=train_conf_extend,
        platform_params=platform_params,
        advanced_params=advanced_params
    )
    train_job_id = train_op.outputs["job_id"]

    generate_version_op = create_op_from_component(
        'aop_model_version_generate',
        display_name="generate_version_%s" % model_name,
        model_name=model_name
    )
    generate_version_op.after(train_op)
    new_version = generate_version_op.outputs["version"]

    output_table = 'bz_predict_{}_{}'.format(model_name, eval_parts)
    predict_cotrain_conf = dict(cotrain_conf)
    predict_cotrain_conf.update({
        "predict_postfix": output_table,
        "predict": "true",
        "cotrain_focus_one": "CTR",
        "reset_step_one": "true"
    })

    predict_conf_extend = dict(common_train_extend)
    predict_conf_extend.update({
        "conf_prefix": workspace_prefix + "/",
        "cotrain_conf": predict_cotrain_conf,
        "num_epochs": 2,
        "source": {
            "CTR": [
                {
                    "sample_name": odps_table,
                    "odps_project": odps_project,
                    "odps_table": odps_table,
                    "train_parts": eval_parts,
                    "eval_parts": eval_parts,
                    "odps_partitions": eval_parts,
                    "seq_extracted": False,
                    "need_transpose": False,
                    "is_debug": False,
                    "odps_table_threads": 6,
                    "access_id": access_id,
                    "access_key": access_key,
                    "end_point": end_point,
                    "type": "odps_table"
                }
            ]
        }
    })

    predict_op = create_op_from_component(
        'aop_predict',
        display_name="predict_%s" % model_name,
        git_info=git_info,
        branch=git_branch,
        model_name=model_name + '_pred',
        run_script=run_script_path,
        fg_conf=fg_conf_path,
        resource_conf=running_conf_path,
        train_from_version=new_version,
        train_from_model=model_name,
        train_conf=predict_conf_path,
        train_conf_extend=predict_conf_extend,
        platform_params=platform_params,
        advanced_params=advanced_params
    )
    predict_op.after(generate_version_op)
    predict_job_id = predict_op.outputs["job_id"]

    auc_sql = """
        SELECT  COALESCE(is_p4p_item,'all') AS is_p4p_item
                ,COMPUTE_AUC_LINGYUN(pred_score,IF(label > 1e-5,1,0),IF(label>1e-5,0,1)) AS auc
                ,AVG(label) AS label_mean
                ,AVG(pred_score) AS pred_mean
                ,COUNT(1) AS sample
        FROM    (
                SELECT  id
                        ,MAX(rn) as rn
                        ,MAX(item_id) as item_id
                        ,MAX(label) as label
                        ,MAX(CAST(score[page_pos] AS DOUBLE)) AS pred_score
                        ,MAX(is_p4p) AS is_p4p_item
                FROM    (
                            SELECT  SPLIT_PART(value,';',1) AS id
                                    ,SPLIT(SPLIT(value,';')[0],'_')[0] AS rn
                                    ,SPLIT(SPLIT(value,';')[0],'_')[1] AS item_id
                                    ,SPLIT(SPLIT(value,';')[1],' ') AS score
                                    ,CAST(SPLIT(value,';')[2] AS INT) AS page_pos
                                    ,CAST(SPLIT(value,';')[3] AS INT) AS label
                                    ,CAST(SPLIT_PART(value,';',4) AS STRING) AS is_p4p
                            FROM    search_offline_dev.{output_table}
                        )
                WHERE   rn is not NULL AND rn !=''
                AND     item_id IS NOT NULL AND item_id != ''
                AND     label IS NOT NULL
                GROUP BY id
            )
        GROUP BY is_p4p_item
        GROUPING SETS ((),(is_p4p_item));
    """.format(output_table=output_table)

    gauc_sql = """
        SELECT avg(auc) as gauc
        from (
          SELECT COMPUTE_AUC_LINGYUN(pred, if(label>1e-5, 1, 0), if(label>1e-5, 0, 1)) as auc,
                 count(1) as cnt,
                 count_if(label >1e-5) as pos_cnt
          from(
            SELECT SPLIT_PART(id, '_', 1) as pv_id,
                   max(CAST(score[page_pos] AS DOUBLE)) as pred,
                   max(label) as label
            FROM (
              SELECT SPLIT_PART(value, ';', 1) as id,
                     SPLIT(SPLIT(value,';')[1],' ') AS score,
                     CAST(SPLIT(value,';')[2] AS INT) AS page_pos,
                     CAST(SPLIT(value,';')[3] AS INT) AS label
              from search_offline_dev.{output_table}
            )group by id
          ) group by pv_id
        ) where pos_cnt > 0 and pos_cnt < cnt;
    """.format(output_table=output_table)

    metric_op = create_op_from_component(
        'aop_auto_metric',
        display_name='metric',
        model_name=model_name,
        model_version=new_version,
        access_id=access_id,
        access_key=access_key,
        end_point=end_point,
        odps_project='search_algo_dev',
        metric_sqls={
            "CTR": {
                "auc": auc_sql,
                "gauc": gauc_sql,
            }
        }
    )
    metric_op.after(predict_op)
    auc = metric_op.outputs["auc"]
