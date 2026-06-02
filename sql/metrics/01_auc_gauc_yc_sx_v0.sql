WITH parsed_data AS (
    SELECT  SPLIT(value, ';')[0] AS id
            ,SPLIT(SPLIT(value, ';')[0], '_')[0] AS rn
            ,SPLIT(SPLIT(value, ';')[0], '_')[1] AS item_id
            ,SPLIT(SPLIT(value, ';')[1], ' ') AS score
            ,CAST(SPLIT(value, ';')[2] AS INT) AS page_pos
            ,CAST(SPLIT(value, ';')[3] AS DOUBLE) AS label
            ,CAST(SPLIT_PART(value, ';', 4) AS STRING) AS is_p4p
    FROM    search_offline_dev.bz_predict_mixrank_ctr_model_yc_sx_v0_20260526
),
dedup_data AS (
    SELECT  id
            ,MAX(rn) AS rn
            ,MAX(item_id) AS item_id
            ,MAX(label) AS label
            ,MAX(CAST(score[page_pos] AS DOUBLE)) AS pred_score
            ,MAX(is_p4p) AS is_p4p
    FROM    parsed_data
    WHERE   rn IS NOT NULL
    AND     rn != ''
    AND     item_id IS NOT NULL
    AND     item_id != ''
    AND     label IS NOT NULL
    GROUP BY id
),
auc_result AS (
    SELECT  'auc' AS metric_type
            ,COALESCE(is_p4p, 'all') AS is_p4p_item
            ,COMPUTE_AUC_LINGYUN(
                pred_score,
                IF(label > 1e-5, 1, 0),
                IF(label > 1e-5, 0, 1)
            ) AS metric_value
            ,AVG(label) AS label_mean
            ,AVG(pred_score) AS pred_mean
            ,COUNT(1) AS sample
            ,CAST(NULL AS BIGINT) AS valid_pv_cnt
    FROM    dedup_data
    GROUP BY is_p4p
    GROUPING SETS ((), (is_p4p))
),
pv_auc AS (
    SELECT  SPLIT_PART(id, '_', 1) AS pv_id
            ,COMPUTE_AUC_LINGYUN(
                pred_score,
                IF(label > 1e-5, 1, 0),
                IF(label > 1e-5, 0, 1)
            ) AS auc
            ,COUNT(1) AS cnt
            ,COUNT_IF(label > 1e-5) AS pos_cnt
    FROM    dedup_data
    GROUP BY SPLIT_PART(id, '_', 1)
),
gauc_result AS (
    SELECT  'gauc' AS metric_type
            ,'all' AS is_p4p_item
            ,AVG(auc) AS metric_value
            ,CAST(NULL AS DOUBLE) AS label_mean
            ,CAST(NULL AS DOUBLE) AS pred_mean
            ,CAST(NULL AS BIGINT) AS sample
            ,COUNT(1) AS valid_pv_cnt
    FROM    pv_auc
    WHERE   pos_cnt > 0
    AND     pos_cnt < cnt
)
SELECT  metric_type
        ,is_p4p_item
        ,metric_value
        ,label_mean
        ,pred_mean
        ,sample
        ,valid_pv_cnt
FROM    auc_result
UNION ALL
SELECT  metric_type
        ,is_p4p_item
        ,metric_value
        ,label_mean
        ,pred_mean
        ,sample
        ,valid_pv_cnt
FROM    gauc_result;