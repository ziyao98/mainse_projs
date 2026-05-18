##### only change model name and eval_parts and dir
model_name = "onepiece_gtx_ctr_merge_v2_lite"
eval_parts='20210827'
train_dir = "gtx_ctr_merge_v2_lite"

### Optional
task_type = 'CTR'
train_from_version = 'NEWEST'
#####

train_entry_file_name = 'main'
test_entry_file_name = train_entry_file_name + '_predict'
test_model_name = model_name + '_predict'

train_conf_name = 'conf_train'
test_conf_name = 'predict/conf_predict'

fw = open("{}/{}.py".format(train_dir, test_entry_file_name), 'w')
with open("{}/{}.py".format(train_dir, train_entry_file_name)) as f:
    lines = f.readlines()
    for line in lines:
        # if '#' in line: continue
        new_line = line
        if 'partitions = ' in line and '#' not in line:
            ds = line.split('ds=')
            new_line = '  partitions = ' + '\'' + 'ds=' + eval_parts + '\'\n'
        if 'model_name' in line or 'with AOPClient(' in line:
            new_line = line.replace(model_name, test_model_name)
        if 'user_params' in line:
            new_line = line.replace(train_conf_name, test_conf_name)
        if 'train_from_version' in line:
            new_line = "                   train_from_version='{}',".format(train_from_version) + '\n'
        if 'train_from_model' in line:
            new_line = "                   train_from_model='{}',".format(model_name) + '\n'
        if 'client.add_runconf(' in line:
            new_line = "    client.add_runconf('predict/conf_run_predict.json')" + '\n'
        fw.write(new_line)
fw.close()


# generate conf
train_conf_dir = train_dir
fw_conf = open("{}/{}.json".format(train_conf_dir, test_conf_name), 'w')
import json
from collections import OrderedDict
import ast

predict_ds = eval_parts
with open("{}/{}.json".format(train_conf_dir, train_conf_name)) as f:
    lines = f.readlines()
    swift_flag = False
    for line in lines:
        new_line = line
        if 'train_parts' in line or 'odps_partitions' in line or "\"eval_parts\":" in line:
            partitions = ast.literal_eval('{' + line.strip(',\n').lstrip('  ') + '}')
            for key in partitions:
                partitions[key] = predict_ds
            new_partition = json.dumps(partitions)
            new_line = "      " + new_partition.lstrip('{').strip('}') + ',\n'
        if 'sync_send_swift' in line and not swift_flag:
            swift_flag = True  # skip sync_send_swift
        if swift_flag and 'open' in line:
            new_line = line.replace('true', 'false')
            swift_flag = False
            # continue  # skip sync_send_swift
        if 'run_mode' in line:
            new_line = line.replace('Train', "Predict")
        if 'cotrain_conf' in line:
            print line.strip(',\n').lstrip('  ')
            cotrain_conf = ast.literal_eval('{' + line.strip(',\n').lstrip('  ') + '}')
            print cotrain_conf
            cotrain_conf_str = cotrain_conf['cotrain_conf']
            kv_pairs = OrderedDict()
            kv_pairs['max_predict_steps'] = '1000'
            kv_pairs['predict_postfix'] = test_model_name + '_' + predict_ds
            print kv_pairs
            kv_pairs['predict'] = 'true'
            kv_pairs['cotrain_focus_one'] = task_type
            for kv in cotrain_conf_str.split(','):
                k = kv.split('=')[0]
                v = kv.split('=')[1]
                if k=='gs_init':
                    v = '0'
                if k == 'embedding_checkpoint_dir':
                    continue
                if k == 'warmstart':
                    v = 'false'
                kv_pairs[k] = v
            new_cotrain_conf = []
            for key in kv_pairs:
                new_cotrain_conf.append(key + '=' + kv_pairs[key])
            new_line = "  \"cotrain_conf\": \"" + ','.join(new_cotrain_conf) + "\"," + '\n'
        fw_conf.write(new_line)