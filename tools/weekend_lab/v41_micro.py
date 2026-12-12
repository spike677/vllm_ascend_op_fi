"""V4.1 synthetic TP2 feasibility, true operator shapes but remapped layers. No product hooks."""
import sys, json, hashlib, subprocess, pathlib, re
from prepare import D,ROOT,upload,remote
from image_stage import P, identity
from archive import BASE

KEEP=(0,2,20,21)
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(d):return (json.dumps(d,sort_keys=True,separators=(',',':'))+'\n').encode()


def projected():
    item=json.loads((P.parent/'composition-predictions-v3-20261212/deepseek_v41-026.json').read_bytes())['identity']['artifact_metadata']['w4a8']
    raw={}
    for e in item['evidence']:
        p=pathlib.Path(e['path'])
        b=p.read_bytes()
        assert sha(b)==e['sha256']
        raw[p.name]=json.loads(b)
    cfg=raw['config.json']
    c=cfg['text_config']
    q=raw['quant_model_description.json']
    assert cfg==item['config']
    roles={i:j for j,i in enumerate(KEEP)}
    n=c['n_routed_experts']
    assert n==384 and c['hidden_size']==5120 and c['moe_intermediate_size']==2304
    assert not set(c['engram_layer_ids']).intersection(KEEP)
    cut=max(c['kv_source_layer_ids'])
    assert cut==20 and cut+1 in KEEP
    for i in range(cut+2):
        assert all(q[f'layers.{i}.ffn.experts.{j}.w{k}.weight']=='W4A8_DYNAMIC'
                   for j in range(n) for k in (1,2,3))
    per_layer=n*3*c['hidden_size']*c['moe_intermediate_size']//4
    assert per_layer*(cut+2)>32*2**30 and 4*per_layer<16*2**30
    host_tables=sum(c['engram_num_embeddings'])*(c['engram_head_dim']+4*(c['engram_head_dim']//32))
    c['num_hidden_layers']=len(KEEP)
    c['compress_ratios']=[c['compress_ratios'][i] for i in KEEP]
    for key in ('index_source_layer_ids','kv_source_layer_ids'):
        c[key]=[roles[i] for i in c[key] if i in roles]
    c['candidate_source_layer_id']=roles[c['candidate_source_layer_id']]
    assert c['compress_ratios']==[0,2,1,1] and c['kv_source_layer_ids']==c['index_source_layer_ids']==[1,2]
    assert c['candidate_source_layer_id']==2
    c['engram_layer_ids']=[];c['engram_num_embeddings']=[]
    c['num_nextn_predict_layers']=0
    c['dspark_target_layer_ids']=[]
    cfg.pop('engram_rotation_config',None)
    projected_q={}
    for k,v in q.items():
        if k.startswith('mtp.'):continue
        m=re.match(r'layers\.(\d+)\.(.+)',k)
        if m:
            i=int(m.group(1))
            if i not in roles:continue
            k='layers.'+str(roles[i])+'.'+m.group(2)
        if k=='optional':continue
        assert k not in projected_q
        projected_q[k]=v
    for i in range(4):
        assert (f'layers.{i}.attn.compressor.wkv.weight' in projected_q)==(i in (1,2))
        assert (f'layers.{i}.attn.indexer.wk.weight' in projected_q)==(i in (1,2))
        assert sum(k.startswith(f'layers.{i}.ffn.experts.') and k.endswith('.weight') for k in projected_q)==3*n
    files={'config.json':pack(cfg),'quant_model_description.json':pack(projected_q)}
    evidence=dict(sources={pathlib.Path(e['path']).name:e['sha256'] for e in item['evidence']},
                    projected={k:sha(v) for k,v in files.items()},original_layer_ids=KEEP,
                    kv_and_index_sources=[1,2],candidate=2,compression=[0,2,1,1],
                    bytes_per_rank_experts_per_layer=per_layer,bytes_per_rank_original_prefix=(cut+2)*per_layer,
                    bytes_per_rank_projected_experts=len(KEEP)*per_layer,
                    approximate_original_host_engram_bytes=host_tables,
                    excluded=['Engram','DSpark','vision inputs','original CED distances','actual weights','TP8/EP8'],
                    qualification_granted=False)
    return files,evidence


def prepare(attempt,start):
    assert attempt in ('r1','r2')
    name='dcat-blue-v41-1212-micro-'+attempt
    files,proof=projected()
    pin=identity('v1b')
    proof['image']=pin['config_id']
    stack=json.loads((P/'v0.32.0rc1-2bb711fb505c-s12-r1.json').read_bytes())
    assert stack['image_id']==pin['config_id'] and stack['status']=='PASSED'
    orig=BASE/'dcat-blue-v1b-qwen25-1212-r2'
    cmd=json.loads((orig/'launch.json').read_bytes())
    cmd=[s.replace(orig.name,name) for s in cmd]
    for v in list(cmd):
        if v.endswith((':/base:ro',':/candidate:ro',':/model:ro')):
            i=cmd.index(v);assert cmd[i-1]=='-v';del cmd[i-1:i+1]
    assert cmd[cmd.index('--entrypoint')+2]==pin['config_id']
    assert [cmd[i+1] for i,x in enumerate(cmd) if x=='--device' and cmd[i+1][-1].isdigit()]==['/dev/davinci2','/dev/davinci5']
    cmd=cmd[:cmd.index('--model')]+['--model','/evidence','--served-model-name','micro41','--host','127.0.0.1',
        '--port',str(19674+int(attempt[-1])),'--tensor-parallel-size','2','--enable-expert-parallel',
        '--distributed-executor-backend','mp','--dtype','bfloat16','--load-format','dummy',
        '--skip-tokenizer-init','--quantization','ascend','--language-model-only',
        '--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--block-size','128',
        '--max-model-len','2048','--max-num-seqs','1','--max-num-batched-tokens','2048',
        '--gpu-memory-utilization','0.87','--seed','42']
    if attempt=='r2':
        # SWA replay advanced indexing exhausted the remaining memory in r1.
        cmd[cmd.index('--gpu-memory-utilization')+1]='0.64'
        proof['retry']={'from':'r1','reason':'SWA replay OOM at dsa_v41.py:712',
                        'gpu_memory_utilization':[0.87,0.64]}
    template=(orig/'launch.sh').read_text()
    shell=template.split('export DCAT_B3_AUTHORITY')[0].replace('VLLM_SERVER_DEV_MODE=1','VLLM_SERVER_DEV_MODE=0')
    assert 'VLLM_USE_V2_MODEL_RUNNER=0' in shell
    shell+='export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}\ncd /tmp\nexec python -P -m vllm.entrypoints.openai.api_server "$@"\n'
    script=(D/'run_window.py').read_text()
    check="""def run():
    import math
    models=call('/v1/models')
    save('models',models)
    assert models['data'][0]['id']=='micro41'
    for n in (64,1184):
        save('state',dict(phase='prefill_and_decode',tokens=n))
        req=dict(prompt=[30+i%170 for i in range(n)],model='micro41',max_tokens=4,seed=42,temperature=0,
                 return_token_ids=True,ignore_eos=True)
        save('request-'+str(n),req)
        res=call('/v1/completions',req,600)
        save('response-'+str(n),res)
        assert res['usage']['completion_tokens']==4 and res['usage']['prompt_tokens']==n
        assert len(res['choices'][0]['token_ids'])==4
        call('/health')
    Path('live-memory.txt').write_bytes(sp.check_output(['npu-smi','info']))
"""
    script=script[:script.index('def run():')]+check+'\n'+script[script.index('def main():'):]
    compile(script,'run_window.py','exec')
    bundle=dict(files)
    bundle.update({'launch.json':pack(cmd),'launch.sh':shell.encode(),'run_window.py':script.encode(),'projection.json':pack(proof)})
    (P/('v41-micro-'+attempt+'-plan.json')).write_bytes((json.dumps(proof,indent=2)+'\n').encode())
    print(name,proof['bytes_per_rank_projected_experts'],len(files['quant_model_description.json']))
    if not start:return
    upload(name,{k:v for k,v in bundle.items() if k!='quant_model_description.json'},stage=True)
    base='/home/dcat-q38-full-20261201/'+name
    tmp=ROOT/'.codex-tmp'/name
    tmp.mkdir(exist_ok=False)
    for k in ('quant_model_description.json','input.json'):
        raw=bundle[k] if k in bundle else pack({n:sha(b) for n,b in bundle.items()})
        (tmp/k).write_bytes(raw)
        subprocess.run(['scp','-q',str(tmp/k),'npu-dual:'+base+'/'+k],check=True)
    print(remote(f"""import os,subprocess,json,hashlib
os.chdir('{base}')
assert hashlib.sha256(open('input.json','rb').read()).hexdigest()=='{sha(raw)}'
print(subprocess.Popen(['python3','run_window.py'],stdin=subprocess.DEVNULL,stdout=open('controller.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':prepare(sys.argv[1],sys.argv[2:]==['--start'])
