#!/usr/bin/env bash
. ~/.bash_profile

set -x

#export bizdate=`date +%Y%m%d --date="1 day ago"`
export bizdate=`date -j -v-1d +%Y%m%d`

function download()
{
    odpscmd -e "
        tunnel download ${table}/ds=${1} ${table}.txt -fd \t;
    "
}

table=$1
echo download table=${table} when ds=$2
download $2
python lsc_merge_bound_conf.py  ${table}.txt
