#!/usr/bin/env bash
source ~/.bash_profile
set -x

bizdate='20190612'
odpscmd -e "
drop table if exists lsc_trace_sample_by_curl;
CREATE TABLE IF NOT EXISTS lsc_trace_sample_by_curl (
    id STRING,
    features STRING,
    label STRING,
    type STRING
)
PARTITIONED BY (
    ds STRING)
LIFECYCLE 7;

alter table lsc_trace_sample_by_curl add partition(ds='${bizdate}');

tunnel upload ./file/curl_out_sample lsc_trace_sample_by_curl/ds='${bizdate}' -fd '\t';

"

odpscmd -e "
    set odps.isolation.session.enable = true;
    set odps.sql.udf.java.retain.legacy=false;
    jar -libjars odpsTohdfs-1.4-SNAPSHOT.jar
        -classpath http://schedule@{env}inside.cheetah.alibaba-inc.com/scheduler/res?id=100679372
        com.alibaba.search.offline.odpsTohdfsv1.OdpsToHdfsTool
        -j search_offline_dev -t lsc_trace_sample_by_curl -p ds=${bizdate}  -z true
        -c id,features,label,type
        -l et2prod2
        -m 100;

"