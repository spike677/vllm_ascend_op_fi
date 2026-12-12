import json,sys,hashlib
from prepare import ROOT,plan,upload
from generate_p3_framework_read_rules import IMAGES
from lab_registry import verify
P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
def build(model,profile,name):
    hold=model in ('qwen2','qwen3')
    mode='--blue-holdout' if hold else '--blue-force-trial'
    w={('glm','026'):'w89',('glm','qwen4'):'w94',('v2lite','026'):'w81',('v2lite','qwen4'):'w87',('qwen2','026'):'w89',('qwen3','026'):'w89'}[model,profile]
    f=plan(name,w)
    pred=P/'holdout-qwen2-026-v4.json' if hold else P.parent/f'composition-predictions-v3-20261212/{model}-{profile}.json'
    if model=='qwen3':pred=P/'holdout-qwen3-026-v5.json'
    data=json.loads(pred.read_bytes())
    orig=ROOT/f'.codex-tmp/p3-live-20261210/{w}/originals/{w}'
    cmd=json.loads(f['launch.json'])
    assert IMAGES[profile] in cmd
    if hold:
        assert hashlib.sha256(pred.read_bytes()).hexdigest()==('fbfbb49ec311c4d34c1bf5b81212957c1cb6a314b60c365605dcdc7e3262750a' if model=='qwen3' else '999c72ef0c78e6b3751faf449ff1cb25d7b784e18895fe4ecfd4ca479c9a90ed')
        cmd[cmd.index('/home/worker-positive-20261117/models/GLM-4-9B-0414:/model:ro')]=data['model']+':/model:ro'
        rows=data['rows'];config=data['config_sha256']
        f['model-selection.json']=json.dumps(dict(config_sha256=config,model=model)).encode()
    else:
        # Stratify across rotary, KV, attention, text projections, weights, quant, sampling and vision.
        samples={'rope.position_row_swap','rope.position_clip','projection.input_buffer_swap','attention.destination_misdirect',
          'vision.spatial_padding','sampling.noise_bias','kv.key_quant.int4.token_pre','kv.key_quant.fp8_coarse.head_pre'}
        if model=='glm':
            samples.update(['quant.saturation','quant.rounding_bias','matmul.accumulation_range','weight.scale_corruption',
                            'quant.activation_requant','weight.zero','weight.sign_corruption','weight.requant_bias'])
        else:
            samples.update(['kv.key_quant.int4.head_post','attention.alias_write_loss','projection.nonfinite',
                            'attention.denominator_proxy','kv.misdirect.in_block','kv.tail_corruption','kv.zero','kv.nan'])
        rows=[r for r in data['rows'] if r['state']=='EXPECTED_CLOSED' and r['public_name'] in samples]
        rows.sort(key=lambda r:r['role']=='attention.output_projection')
        config=data['identity']['model_config_sha256']
        f['model-selection.json']=(orig/'model-selection.json').read_bytes()
        assert json.loads(f['model-selection.json'])['config_sha256']==config
    # V2-Lite uses MLA. Do not install the standard full-attention pager.
    if model=='v2lite':
        f['launch.sh']=f['launch.sh'].replace(b'export DCAT_B3_KV_ENGINE=1\n',b'')
    if (orig/'validation-before-model-tokenizer.json').exists():
        f['validation.json']=(orig/'validation-before-model-tokenizer.json').read_bytes()
        f['rope8k-tokenize-request.json']=(orig/'rope8k-tokenize-request.json').read_bytes()
    else:
        from p3_request_originals import validation_files
        templates=validation_files(ROOT/'tools')
        v=json.loads(f['validation.json'])
        v['profiles']['8k']=json.loads(templates['validation.json'])['profiles']['8k']
        v['profiles']['8k']['recovery_check']='engineering_observed_clean'
        v['recipes']['b3.row6.position_clip']='8k'
        f['validation.json']=json.dumps(v).encode()
        f['rope8k-tokenize-request.json']=templates['rope8k-tokenize-request.json'].encode()
    if model=='qwen3':
        v=json.loads(f['validation.json'])
        v['recipes']['b3.row40.kv_misdirect.cross_block']='8k'
        assert v['profiles']['8k']['recovery_check']=='engineering_observed_clean'
        f['validation.json']=json.dumps(v).encode()
        port='19672' if name.endswith('-native') else '19671'
        cmd[cmd.index('--port')+1]=port
        f['launch.sh']=f['launch.sh'].replace(b'DCAT_B3_PORT=19632',b'DCAT_B3_PORT='+port.encode())
        assert port.encode() in f['launch.sh']
        f['fia_reader.py']=(ROOT/'tools/weekend_lab/fia_reader.py').read_bytes()
    f['launch.sh']=f['launch.sh'].replace(b'--blue-state-trial',mode.encode())
    f['launch.json']=json.dumps(cmd,indent=2).encode()
    job=dict(mode=mode,model=model,image=IMAGES[profile],config_sha256=config,rows=rows,
        frozen_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),qualification_granted=False)
    if hold:
        job['source']=data['model_source']
        if name.endswith('-native'):
            from p3_role_profiles import HCCL_RELATIVE,HCCL_SHA
            path='/home/dcat-q38-full-20261201/'+HCCL_RELATIVE
            cmd[2:2]=['-v',path.rsplit('/',1)[0]+':/native-hccl:ro']
            f['launch.json']=json.dumps(cmd,indent=2).encode()
            exports='export DCAT_B3_HCCL_LIBRARY=/native-hccl/libb3_hccl_quant.so DCAT_B3_HCCL_SHA256='+HCCL_SHA+'\nexport LD_PRELOAD=/native-hccl/libb3_hccl_quant.so DCAT_B3_HCCL_AUDIT_DIR=/evidence DCAT_B3_HCCL_ENTRY_AUDIT=1\n'
            f['launch.sh']=f['launch.sh'].replace(b'exec python -P -m blue_server',exports.encode()+b'exec python -P -m blue_server')
            job['only_native']=True
        else:job['skip_native']=True
    verify(mode,job,config,IMAGES[profile])
    f['plan.json']=json.dumps(job).encode()
    return f
if __name__=='__main__':
    model,profile,action=sys.argv[1:]
    name=f'dcat-blue-{model}-{profile}-1212-t1'
    if model=='qwen3':
        name=name.replace('1212-t1','1212-v5')
        if action=='--blue-holdout-native':
            name+='-native'
            action='--blue-holdout'
    f=build(model,profile,name)
    print(name,len(json.loads(f['plan.json'])['rows']))
    if action==json.loads(f['plan.json'])['mode']:upload(name,f)
    elif action!='--check':raise SystemExit('explicit mode required')
