"""One immutable job.env, generated cmd.sh; no auto retries or job-local source copies."""
import argparse,hashlib,json,os,shlex,subprocess,time
from pathlib import Path
CASES={'smoke18':['python','-u','/source/experiments/worker_core_v11_20261118/product_http_probe.py','--mechanism','18','--effect-probe'], 'smoke38':['python','-u','/source/experiments/blue_rows14_40_38_20261201/row38_product.py']}
PUBLIC_PROBE=['python','-u','/source/experiments/worker_core_v11_20261118/product_http_probe.py','--full-recovery-trace']
# Reuse one loaded Worker group for compatible mechanisms; visual and B8
# schedulers remain separate deployments. These runs do not grant L3 status.
CASES['public_core']=PUBLIC_PROBE+['--mechanism','18','22','--effect-probe','--effect-raw']
CASES['public_alias']=PUBLIC_PROBE+['--mechanism','15','--effect-probe']
CASES['public_output']=PUBLIC_PROBE+['--mechanism','39','--effect-probe']
CASES['public_matmul']=PUBLIC_PROBE+['--mechanism','39mr','--effect-probe']
CASES['public_quant31']=PUBLIC_PROBE+['--mechanism','31s','31r','--effect-probe']
CASES['public_over4']=PUBLIC_PROBE+['--mechanism','18','--variance18','over4','--effect-probe']
CASES['public_under4']=PUBLIC_PROBE+['--mechanism','18','--variance18','under4','--effect-probe']
CASES['public_batch']=PUBLIC_PROBE+['--mechanism','batch','--batch-canary-negative','--effect-probe']
CASES['public_vision']=PUBLIC_PROBE+['--mechanism','17','--effect-probe']
CASES['effect_visual']=PUBLIC_PROBE+['--mechanism','17','--effect-probe','--effect-raw']
CASES['effect_nonfinite']=PUBLIC_PROBE+['--mechanism','39','--effect-probe','--effect-raw']
CASES['effect_batch']=PUBLIC_PROBE+['--mechanism','batch','--batch-canary-negative','--effect-probe','--effect-raw']
CASES['batch_no_injection']=PUBLIC_PROBE+['--mechanism','batch','--batch-no-injection-contrast']
for _case in ('public_alias','public_matmul','public_quant31','public_over4','public_under4'):
    CASES['effect_'+_case]=CASES[_case]+['--effect-raw']
CASES['public_controls']=PUBLIC_PROBE+['--mechanism','18','--negative-regression']
NATIVE_DIRECTORY='/home/17-fault-c2c3-20261117/r7-native-build-20261123-a1/build'
NATIVE_SHA='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'
CASES['public_native']=PUBLIC_PROBE+['--mechanism','41','26fia','20','--effect-probe',
    '--native-library','/native/libdcat_postwrite.so','--native-sha256',NATIVE_SHA]
CASES['effect_native']=PUBLIC_PROBE+['--mechanism','20','--effect-probe','--effect-raw',
    '--native-library','/native/libdcat_postwrite.so','--native-sha256',NATIVE_SHA]
CASES['effect_native_remaining']=PUBLIC_PROBE+['--mechanism','41','26fia','--effect-probe','--effect-raw',
    '--native-library','/native/libdcat_postwrite.so','--native-sha256',NATIVE_SHA]
CASES['wave_quant']=['python','-u','/source/experiments/q38_a2_full_20261201/wave_quant.py']
CASES['effect_raw_smoke']=['python','-u','/source/experiments/q38_a2_full_20261201/effect_raw_smoke.py']
CASES['wave_approved_act']=CASES['wave_quant']
CASES['wave_vision']=CASES['wave_quant']
CASES['wave_reverse']=CASES['wave_quant']
CASES['wave_module']=CASES['wave_quant']
for _case in ('wave_outputs','wave_visual_more','wave_conv20','wave_sampling','wave_approved_quant','wave_approved_vision','wave_approved_requant','wave_approved_scale'):CASES[_case]=CASES['wave_quant']
for _case in ('wave_vision','wave_visual_more','wave_conv20','wave_approved_vision'):CASES['effect_'+_case]=CASES['wave_quant']
for _case in ('wave_quant','wave_reverse','wave_module','wave_outputs','wave_approved_act','wave_approved_requant','wave_approved_scale','wave_sampling'):
    CASES['effect_'+_case]=CASES['wave_quant']
CASES['missing_rank38']=['python','-u','/source/experiments/blue_rows14_40_38_20261201/missing_rank.py']
CASES['public_query28']=['python','-u','/source/experiments/blue_rows28_6_8_20261201/row28_product.py']
CASES['public_rope6']=['python','-u','/source/experiments/blue_rows28_6_8_20261201/row6_product.py']
CASES['effect_query28']=CASES['public_query28']
CASES['effect_rope6']=CASES['public_rope6']
for _case in ('kv14','kv40'):
    CASES[_case]=['python','-u','/source/experiments/blue_rows14_40_38_20261201/kv_rows_product.py']
CASES['effect_kv14']=CASES['kv14']
CASES['effect_kv40']=CASES['kv40']
CASES['collective38_native']=['python','-u','/source/experiments/blue_rows14_40_38_20261201/row38_native_product.py']
CASES['effect_communication38_native']=CASES['collective38_native']
CASES['missing_rank38_native']=['python','-u','/source/experiments/blue_rows14_40_38_20261201/missing_rank_native.py']
CASES['census']=['python','-u','/source/experiments/worker_core_v11_20261118/external_persistent_census.py']
CASES['wave_persistent21']=['python','-u','/source/experiments/worker_core_v11_20261118/external_persistent_product_probe.py']
CASES['effect_persistent21']=CASES['wave_persistent21']
CASES['effect_communication38']=CASES['smoke38']
CASES['effect_shared_text_smoke']=['python','-u','/source/experiments/q38_a2_full_20261201/shared_profile_probe.py']
SHARED=CASES['effect_shared_text_smoke']
CASES['effect_shared_query28']=SHARED+['--dcat-smoke','--mechanisms','28.fia.query_partition_proxy']
CASES['effect_shared_mantissa3']=SHARED+['--mechanisms','3.act_fn_output_mantissa3_round']
CASES['effect_shared_weight_more']=SHARED+['--mechanisms','external.row2_faulty_requant','external.row2_param_perturb','external.row12_lm_head_weight']
CASES['effect_shared_kv']=SHARED+['--mechanisms']+[
    'external.row14_'+fmt+'_'+gran+'_'+scale for scale in ('post','pre_saturating') for fmt in ('int8','fp8') for gran in ('token','head')
]+['external.row40_in_block','external.row40_cross_block']
CASES['effect_shared_visual']=SHARED+['--profile','vision_deterministic_64_tokens4','--mechanisms',
    'external.conv3d_compute_downcast','17.spatial_padding','external.conv3d_output_gain',
    '20.operator_input_precision_transform','32.conv3d_input_e4m3range_fakequant','external.conv3d_internal_recompute',
    '20.operator_input_precision_transform.bits4','20.operator_input_precision_transform.bits2','20.operator_input_precision_transform.to_fp16']
CASES['effect_shared_communication']=SHARED+['--profile','text_1024_tokens16','--mechanisms','external.row38_entry_int8','external.row38_hccl_int8']
from profile_plan import PROFILES
for _label,_profile in [('text','text_1024_tokens4'),('vision','vision_deterministic_64_tokens4'),('communication','text_1024_tokens16')]:
    _base=SHARED+['--profile',_profile]
    if _label=='text':_base+=['--native-library','/native/libdcat_postwrite.so','--native-sha256',NATIVE_SHA]
    CASES['full_'+_label]=_base+['--mechanisms']+PROFILES[_profile]
    CASES['cross_'+_label]=list(CASES['full_'+_label])
CASES['full_batch']=CASES['effect_batch']
CASES['full_rope8k']=CASES['effect_rope6']
CASES['cross_batch']=CASES['full_batch']
CASES['cross_rope8k']=CASES['full_rope8k']
for _label in ('text','vision','communication'):
    CASES['entry_'+_label]=CASES['full_'+_label]+['--entry-census']
CASES['entry_batch']=PUBLIC_PROBE+['--mechanism','batch','--entry-census']
CASES['entry_rope8k']=CASES['public_rope6']
CASES['entry_text_diagnostic']=CASES['entry_text']+['--sampler-diagnostic']

for _case in ('wave_persistent12','wave_persistent2_requant','wave_persistent2_xor'):CASES[_case]=CASES['wave_persistent21']
for _case in ('wave_persistent2_requant','wave_persistent2_xor','wave_persistent12'):CASES['effect_'+_case]=CASES[_case]

def case_timeout(case):
    if case not in CASES:raise ValueError('UNKNOWN_JOB_CASE')
    if case.startswith('entry_'):return 2400
    full={'full_text':33000,'full_vision':8400,'full_communication':5400,'full_batch':2400,'full_rope8k':3600,
        'cross_text':33000,'cross_vision':8400,'cross_communication':5400,'cross_batch':2400,'cross_rope8k':3600}
    if case in full:return full[case]
    # Declared before launch, including complete A/B/B controls for each item.
    # These are development groups, not a frozen full-profile qualification.
    grouped={'effect_shared_query28':3000,'effect_shared_mantissa3':2400,'effect_shared_weight_more':3600,'effect_shared_kv':7200,
        'effect_shared_visual':7200,'effect_shared_communication':5400}
    if case in grouped:return grouped[case]
    # The eight-variant KV suite took 1362s before unified preflight.
    return 3600 if case in ('effect_shared_text_smoke','effect_communication38','effect_communication38_native','effect_kv14','effect_kv40','effect_rope6') else 3000 if case=='effect_native_remaining' else 2100 if case=='kv14' else 1500


def window_timeout(cases):
    if not 1<=len(cases)<=2 or len(set(cases))!=len(cases):raise ValueError('BOUNDED_JOB_SET_REQUIRED')
    return sum(case_timeout(case) for case in cases)+300


def run_command(case, requested=None, forced_recovery=None):
    command=list(CASES[case])
    grouped=case in ('full_text','full_vision','full_communication','cross_text','cross_vision','cross_communication')
    if forced_recovery is not None:
        if (case!='full_text' or forced_recovery not in
                ('external.row2_faulty_requant','external.row14_int8_token_post','both_persistent')):
            raise ValueError('FORCED_RECOVERY_EXISTING_TEXT_WINDOW_REQUIRED')
        command+=['--forced-recovery-before',forced_recovery]
    if requested is None:return command
    if not grouped:raise ValueError('RUN_ONLY_GROUPED_PROFILE_REQUIRED')
    profile=command[command.index('--profile')+1]
    from shared_profile_sites import selected_run
    selected=selected_run(PROFILES[profile],requested)
    if '--run-only' in command:command=command[:command.index('--run-only')]
    return command+['--run-only']+selected


def read_env(path):
    result={}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        key,sep,value=line.partition('=')
        if not sep or key in result:raise ValueError('JOB_ENV_INVALID')
        parts=shlex.split(value);assert len(parts)==1
        result[key]=parts[0]
    required={'CASE','IMAGE','SOURCE','MODEL','CARDS','TIMEOUT_SECONDS'}
    assert required<=set(result)<=required|{'RUN_ONLY_JSON','FORCED_RECOVERY_BEFORE','INSTALLED_CANDIDATE','DCAT_SMOKE','DCAT_FORMAL_REGISTRY_SHA','DCAT_FORMAL_LARGE'}
    for k in ('INSTALLED_CANDIDATE','DCAT_SMOKE'):
        if k in result and result[k]!='1':raise ValueError('EXPLICIT_INSTALLED_SMOKE_FLAG_REQUIRED')
    if 'DCAT_SMOKE' in result and 'INSTALLED_CANDIDATE' not in result:raise ValueError('DCAT_INSTALLED_WHEELS_REQUIRED')
    if 'DCAT_FORMAL_LARGE' in result and (result['DCAT_FORMAL_LARGE']!='1' or 'DCAT_FORMAL_REGISTRY_SHA' not in result or result['CASE']!='cross_text'):raise ValueError('FORMAL_LARGE_EXACT_CASE_REQUIRED')
    run_command(result['CASE'],json.loads(result['RUN_ONLY_JSON']) if 'RUN_ONLY_JSON' in result else None,
                result.get('FORCED_RECOVERY_BEFORE'))
    if 'DCAT_FORMAL_REGISTRY_SHA' in result:
        if result.get('INSTALLED_CANDIDATE')!='1':raise ValueError('FORMAL_INSTALLED_CANDIDATE_REQUIRED')
        value=result['DCAT_FORMAL_REGISTRY_SHA']
        if len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('FORMAL_REGISTRY_SHA_REQUIRED')
    assert result['CASE'] in CASES and result['CARDS']=='2,5'
    assert result['IMAGE'].startswith('sha256:') and len(result['IMAGE'])==71
    assert 60<=int(result['TIMEOUT_SECONDS'])<=case_timeout(result['CASE'])
    for k in ('SOURCE','MODEL'):assert Path(result[k]).is_absolute() and Path(result[k]).is_dir()
    return result

def execute(job):
    cfg=read_env(job/'job.env');ev=job/'evidence';ev.mkdir(exist_ok=False)
    frozen=(Path(cfg['SOURCE'])/'implementation_manifest.json').is_file()
    pinned_native=frozen or cfg['CASE'].startswith('entry_')
    if cfg['CASE'].startswith(('full_','cross_')) and not frozen:
        raise ValueError('FINAL_PROFILE_FROZEN_IMPLEMENTATION_REQUIRED')
    script='set -euo pipefail\nsource /usr/local/Ascend/cann/set_env.sh\nunset ASCEND_RT_VISIBLE_DEVICES\n'
    if cfg.get('INSTALLED_CANDIDATE')=='1':
        script+='python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-rf /source/installed-candidate/wheels/*.whl\n'
        script+='export PYTHONPATH=/opt/dcat-rf:$PYTHONPATH\nexport DCAT_INSTALLED_SITE=/opt/dcat-rf\n'
        script+='python /source/tools/check_q38_candidate_install.py --site /opt/dcat-rf --candidate /source/installed-candidate --output /evidence/installed-wheel-check.json\n'
    if cfg.get('DCAT_FORMAL_REGISTRY_SHA'):script+='python /source/experiments/q38_a2_full_20261201/formal_probe.py > /evidence/formal-runtime-before-model.json\n'
    if frozen:script+='python /source/experiments/q38_a2_full_20261201/frozen_snapshot.py > /evidence/window-identities.json\n'
    script+='python /source/experiments/q38_a2_full_20261201/image_preflight.py\n'
    script+='torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29451 --nproc-per-node=2 /source/experiments/q38_a2_full_20261201/hccl_check.py\n'
    if cfg['CASE'] in ('smoke38','missing_rank38','effect_communication38','effect_shared_communication','full_communication','cross_communication','entry_communication'):
        if pinned_native:script+='export LD_PRELOAD=/source/native/libhccl_observe.so\n'
        else:
            script+='g++ -std=c++17 -shared -fPIC -O2 -I/usr/local/Ascend/cann/aarch64-linux/include /source/experiments/blue_rows14_40_38_20261201/hccl_observe.cpp -ldl -o /evidence/libhccl_observe.so\n'
            script+='sha256sum /evidence/libhccl_observe.so > /evidence/native-sha.txt\nexport LD_PRELOAD=/evidence/libhccl_observe.so\n'
    if cfg['CASE'] in ('collective38_native','missing_rank38_native','effect_communication38_native','effect_shared_communication','full_communication','cross_communication','entry_communication'):
        binary='/source/native/libblue_hccl_quant.so' if pinned_native else '/evidence/libblue_hccl_quant.so'
        if not pinned_native:script+='python /source/experiments/blue_rows14_40_38_20261201/build_native.py --out /evidence\n'
        script+='export BLUE_NATIVE_LIBRARY='+binary+'\n'
        script+='export BLUE_NATIVE_SHA256=$(sha256sum '+binary+' | cut -d " " -f 1)\n'
        script+='export LD_PRELOAD='+binary+'\n'
    if cfg['CASE'] in ('effect_shared_communication','full_communication','cross_communication','entry_communication'):
        directory='/source/native' if pinned_native else '/evidence'
        script+='export LD_PRELOAD='+directory+'/libhccl_observe.so:'+directory+'/libblue_hccl_quant.so\n'
    command=run_command(cfg['CASE'],json.loads(cfg['RUN_ONLY_JSON']) if 'RUN_ONLY_JSON' in cfg else None,
                        cfg.get('FORCED_RECOVERY_BEFORE'))
    if cfg.get('DCAT_SMOKE')=='1' and cfg['CASE'] in ('full_text','cross_text'):command+=['--dcat-smoke']
    if cfg.get('DCAT_FORMAL_LARGE')=='1':command+=['--formal-large-smoke']
    if pinned_native:command=['/source/native/libdcat_postwrite.so' if x=='/native/libdcat_postwrite.so' else x for x in command]
    script+='exec '+shlex.join(command)+'\n'
    with (job/'cmd.sh').open('x') as f:f.write(script)
    name='dcat-q38-'+job.parent.name+'-'+job.name
    args=['docker','run','--runtime','runc','--name',name,'--label','dcat.task=q38-full','--network','none','--cpus','12','--memory','64g','--shm-size','4g']
    for dev in ('davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc'):args+=['--device','/dev/'+dev]
    for src,dst,mode in [(cfg['SOURCE'],'/source','ro'),(cfg['MODEL'],'/model','ro'),(str(ev),'/evidence','rw'),(str(job/'cmd.sh'),'/cmd.sh','ro'),('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),('/usr/local/dcmi','/usr/local/dcmi','ro'),('/dev/null','/etc/ld.so.preload','ro')]:args+=['-v',src+':'+dst+':'+mode]
    if cfg.get('DCAT_FORMAL_REGISTRY_SHA'):args+=['-v','/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro']
    if cfg['CASE'] in ('public_native','effect_native','effect_native_remaining','full_text','cross_text'):args+=['-v',NATIVE_DIRECTORY+':/native:ro']
    env={'DCAT_JOB_CASE':cfg['CASE'],'PYTHONPATH':'/source/src:/source:/source/experiments/worker_core_v11_20261118:/source/experiments/blue_rows14_40_38_20261201:/source/experiments/q38_a2_full_20261201','PYTHONDONTWRITEBYTECODE':'1','VLLM_WORKER_MULTIPROC_METHOD':'spawn','VLLM_ALLOW_INSECURE_SERIALIZATION':'1','VLLM_HOST_IP':'127.0.0.1','GLOO_SOCKET_IFNAME':'lo','HCCL_CONNECT_TIMEOUT':'120','HCCL_EXEC_TIMEOUT':'120','OMP_NUM_THREADS':'4','TASK_QUEUE_ENABLE':'0','VLLM_SERVER_DEV_MODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','BLUE_HCCL_AUDIT_DIR':'/evidence','DCAT_ROW38_EVIDENCE':'/evidence'}
    if cfg.get('INSTALLED_CANDIDATE')=='1':env['PYTHONPATH']=':'.join(p for p in env['PYTHONPATH'].split(':') if p not in ('/source/src','/source/fault39/src'))
    if cfg.get('DCAT_FORMAL_REGISTRY_SHA'):env['DCAT_FORMAL_REGISTRY_SHA']=cfg['DCAT_FORMAL_REGISTRY_SHA']
    env['PYTHONPATH']+=':/source/experiments/blue_rows28_6_8_20261201'
    if cfg.get('DCAT_SMOKE')=='1':env['DCAT_INSTALLED_SMOKE']='1'
    if cfg['CASE']=='effect_persistent21':env.update(DCAT_JOB_CASE='wave_persistent21',DCAT_EFFECT_RAW='1')
    if cfg['CASE'] in ('effect_wave_persistent2_requant','effect_wave_persistent2_xor','effect_wave_persistent12'):
        env.update(DCAT_JOB_CASE=cfg['CASE'].removeprefix('effect_'),DCAT_EFFECT_RAW='1')
    if cfg['CASE'] in ('effect_communication38','effect_communication38_native'):env['DCAT_EFFECT_RAW']='1'
    if cfg['CASE'] in ('effect_query28','effect_rope6','full_rope8k','cross_rope8k'):env['DCAT_EFFECT_RAW']='1'
    if cfg['CASE'] in ('missing_rank38','missing_rank38_native'):env['BLUE_HCCL_ENTRY_AUDIT']='1'
    if cfg['CASE'] in ('kv14','kv40'):env['BLUE_KV_VARIANT']='row14_suite' if cfg['CASE']=='kv14' else 'row40_suite'
    if cfg['CASE']=='effect_kv14':env.update(BLUE_KV_VARIANT='row14_int8_token_post',DCAT_EFFECT_RAW='1')
    if cfg['CASE']=='effect_kv40':env.update(BLUE_KV_VARIANT='row40_cross_block',DCAT_EFFECT_RAW='1')
    if cfg['CASE']=='public_query28':env['BLUE_ROW28_EVIDENCE']='/evidence'
    if cfg['CASE']=='public_rope6':env['BLUE_ROW6_EVIDENCE']='/evidence'
    for k,v in env.items():args+=['-e',k+'='+v]
    args+=['--entrypoint','bash',cfg['IMAGE'],'/cmd.sh']
    started=time.time();result={'command':args,'started_epoch':started,'job_env_sha256':hashlib.sha256((job/'job.env').read_bytes()).hexdigest()}
    try:
        with (job/'process.log').open('x') as log:result['exit_code']=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=int(cfg['TIMEOUT_SECONDS'])).returncode
    except Exception as e:result['error']=repr(e)
    finally:
        subprocess.run(['docker','stop','--time','15',name],capture_output=True,timeout=40)
        result['seconds']=time.time()-started
        (job/'exit.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args();r=execute(a.job.resolve());print(json.dumps(r));raise SystemExit(r.get('exit_code',1))
