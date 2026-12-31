"""Replay msProbe statistics in recorded order. Run with CPU torch and no device access."""
from pathlib import Path
import io,sys,tarfile,json,hashlib,re
import torch
torch.set_num_threads(2)
base=Path(__file__).resolve().parent
M='Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0'
F='Functional.conv3d.0.forward'
V='Module.visual.blocks.0.norm1.LayerNorm.forward.0'
D='Module.language_model.model.layers.0.'
L=D+'Qwen4ExpDecoderLayer.forward.0'
Q=D+'linear_attn.in_proj_ba.AscendMergedColumnParallelLinear.forward.0'
K=D+'linear_attn.in_proj_qkvz.AscendMergedColumnParallelLinear.forward.0'
wanted=[M,F,V,L,Q,K]
earlier=['Functional.interpolate.0.forward','Module.input_norm.FusedMMInputNorm.forward.0','Module.visual.input_norm.IdentityInputNorm.forward.0']
def digest(x):return hashlib.sha256(x).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(tag):
    raw=base/(tag+'.tar.gz')
    model=json.loads((base/'decoder.json').read_bytes())
    assert not model['has_input_layernorm'] and 'attn_hyper_connection' in model['members']
    meta={}
    steps={}
    totals={}
    with tarfile.open(raw,'r|gz') as arc:
        for m in arc:
            assert m.isdir() or m.isfile()
            if not m.isfile():continue
            assert m.name.startswith(tag+'/') and '..' not in Path(m.name).parts
            name=m.name[len(tag)+1:]
            found=re.fullmatch(r'dump/step(\d+)/rank(\d+)/(.*)',name)
            if found:
                step,rank,k=found.groups()
                stage=steps.setdefault((int(step),int(rank)),{})
                if k in ('dump.json','construct.json','stack.json'):
                    buf=arc.extractfile(m).read()
                    assert k not in stage
                    if k=='dump.json':
                        doc=json.loads(buf)
                        assert doc['level']=='mix' and doc['task']=='statistics'
                        stage['data']=doc['data']
                    else:
                        assert len(json.loads(buf))>0,k
                        if k=='stack.json':
                            line_numbers=re.findall(re.escape(model['path'])+r', line (\d+)',buf.decode())
                            assert any(model['lines'][0]<=int(n)<=model['lines'][1] for n in line_numbers),(tag,step,rank)
                    stage[k]=digest(buf)
                    totals[name]=stage[k]
                if k.endswith('.pt'):
                    assert Path(k).name not in stage
                    buf=arc.extractfile(m).read()
                    totals[name]=digest(buf)
                    if any(s in k for s in wanted+earlier) and (M in k or '.parameters.' not in k):
                        stage[Path(k).name]=buf
            elif '/' not in name and name.endswith('.json'):
                buf=arc.extractfile(m).read()
                totals[name]=digest(buf)
                meta[name]=json.loads(buf)
            elif name=='wheel.sha256':
                meta['wheel']=arc.extractfile(m).read().decode().strip()
    assert meta['dump_config.json']['extra_info']
    assert meta['cleanup.json']['idle'] and meta['cleanup.json']['container_absent']
    assert meta['shutdown.json']['port_closed'] and meta['shutdown.json']['socket_absent']
    for (step,rank),g in steps.items():
        assert {'dump.json','construct.json','stack.json','data'}<=set(g)
        assert all(k in g['data'] for k in wanted),(step,rank,list(set(wanted)-set(g['data'])))
    return steps,meta,dict(archive=raw.name,sha256=sha(raw),files=totals,bytes=raw.stat().st_size,wheel=meta['wheel'])

def paths(x):
    if isinstance(x,dict):
        if x.get('data_name'):yield Path(x['data_name']).name
        else:
            for u in x.values():yield from paths(u)
    elif isinstance(x,list):
        for v in x:yield from paths(v)

def eq_data(a,b,k):
    if a['data'][k]!=b['data'][k]:return False
    for key in paths(a['data'][k]):
        assert key in a and key in b,key
        x,y=[torch.load(io.BytesIO(s[key]),map_location='cpu',weights_only=True)for s in [a,b]]
        if x.dtype!=y.dtype or x.shape!=y.shape:return False
        if not torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8)):return False
    return True

def first(a,b,prefix,stats_only=False):
    left=[k for k in a['data'] if k.startswith(prefix)]
    right=[k for k in b['data'] if k.startswith(prefix)]
    for i,(x,y) in enumerate(zip(left,right)):
        if x!=y:raise AssertionError(('ordering',prefix,i,x,y))
        # Scalar arguments, tensor metadata, statistics, parameters and outputs all count.
        if a['data'][x]!=b['data'][y] or (not stats_only and not eq_data(a,b,x)):
            return dict(name=x,ordinal=i+1,earlier=left[:i],baseline_count=len(left),fault_count=len(right))
    raise AssertionError(('missing difference',prefix,len(left),len(right)))

def tensor(stage,name,side,idx):
    data=stage['data'][name][side][idx]
    data_name=Path(data['data_name']).name
    x=torch.load(io.BytesIO(stage[data_name]),map_location='cpu',weights_only=True)
    assert list(x.shape)==data['shape'] and str(x.dtype)==data['dtype'] and torch.isfinite(x).all(),data_name
    return x

def diff(a,b):
    assert a.shape==b.shape
    e=(a.float()-b.float()).abs()
    return dict(shape=list(a.shape),baseline=str(a.dtype),other=str(b.dtype),
                elements=a.numel(),changed=int(torch.count_nonzero(e)),max_abs=float(e.max()),
                mean_abs=float(e.double().mean()),same_bytes=a.dtype==b.dtype and
                torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))

def compare(b,f,r,number,rank):
    first_module=first(b,f,'Module.')
    first_functional=first(b,f,'Functional.')
    assert first_module['name']==M and first_functional['name']==F,(first_module,first_functional)
    first_stats=[first(b,f,p,True)['name'] for p in ['Module.','Functional.']]
    prior=first_module['earlier']+first_functional['earlier']
    assert set(prior)==set(earlier),prior
    coverage={k:len(list(paths(b['data'][k]))) for k in prior}
    assert not any(a.startswith(D+'input_layernorm.') for a in b['data'])
    nodes={'Module.input':(M,'input_args',0),'Module.output':(M,'output',0),
           'Module.weight':(M,'parameters','weight'),'Module.bias':(M,'parameters','bias'),
           'Functional.input':(F,'input_args',0),'Functional.weight':(F,'input_args',1),
           'Functional.bias':(F,'input_args',2),'Functional.output':(F,'output',0),
           'norm1.input':(V,'input_args',0),'norm1.output':(V,'output',0),
           'decoder.hidden_states':(L,'input_kwargs','hidden_states'),
           'in_proj_ba.input':(Q,'input_args',0),'in_proj_qkvz.input':(K,'input_args',0)}
    record={}
    for name,loc in nodes.items():
        a=tensor(b,*loc)
        x=tensor(f,*loc)
        y=tensor(r,*loc)
        stats=record[name]=dict(BF=diff(a,x),BR=diff(a,y))
        change=name not in ('Module.input','Module.weight','Module.bias')
        if number==32 and name in ('Functional.weight','Functional.bias'):change=False
        if change:assert stats['BF']['changed']>0,(number,name,stats)
        else:assert stats['BF']['same_bytes'],(number,name,stats)
        if name.startswith(('Module.','Functional.')):assert stats['BR']['same_bytes'],(name,stats)
    for stage in (b,f,r):
        result=tensor(stage,F,'output',0)
        actual=tensor(stage,M,'output',0)
        assert torch.equal(result.to(actual.dtype),actual)
    assert all(b['data'][k]==r['data'][k] for k in (M,F))
    assert b['data'][M]['input_args']==f['data'][M]['input_args']
    assert b['data'][F]['input_kwargs']==f['data'][F]['input_kwargs']
    return dict(row=number,rank=rank,first_module=first_module,first_functional=first_functional,
                tensor=record,stats_first=first_stats,earlier_tensors=coverage,output_cast_proven=True,full_target_stats_restored=True)

def control(meta,label):
    start,query,stop=[meta[label+'-'+k+'.json'] for k in ('enable','status','disable')]
    assert all(d['exit_code']==0 and len(d['ranks'])==2 for d in (start,query,stop))
    for change in (start,stop):
        calls=change['evidence']['calls']
        for method,values in [('reset_prefix_cache',[True]),('reset_encoder_cache',[None])]:
            assert any(c['method']==method and c['results']==values for c in calls)
        assert all(not any(rank['encoder']['caches'].values()) for rank in change['ranks'])
    assert stop['recovery_proven']
    assert all(r['idle_audit'] and r['restored'] and r['bytes_verified'] and
               all(r[k]==0 for k in ('hooks','bindings','owners','leases')) for r in stop['ranks'])
    reports=[r['value']['report'] for r in query['ranks']]
    assert all(r['readers'] and r['reader']=='visual.position_add' and r['attempts']['hits']>0
               and r['attempts']['failed']==r['rejected']==0 for r in reports)
    return dict(operation=label,hits=[r['attempts']['hits'] for r in reports],
                hooks=[r['hooks'] for r in stop['ranks']],encoder_prefix_reset=True,restored=True)

def main():
    if not __debug__:raise RuntimeError('requires enabled assertions')
    config=json.loads((base/'runs.json').read_bytes())
    pilot='--pilot' in sys.argv
    tag=config['primary']
    steps,meta,raw=read(tag)
    assert meta['wheel']==config['wheel']
    assert set(steps)=={(i,r)for r in range(2) for i in range(5)},list(steps)
    checks=[]
    results=[]
    assert meta['request0.json']['max_tokens']==1 and meta['request0.json']['temperature']==0
    assert meta['request0.json']['messages'][0]['content'][0]['image_url']['url'].startswith('data:image/png;base64,')
    for key in ('0-vision.compute_precision-B','0-vision.compute_precision-F','0-vision.compute_precision-R',
                '1-vision.input_quant-F','1-vision.input_quant-R'):
        d=meta[key+'.json']
        assert d['http']==200 and d['path']=='/v1/chat/completions' and d['usage']['completion_tokens']==1
    for num,label,fi,ri in [(16,'0-vision.compute_precision',1,2),(32,'1-vision.input_quant',3,4)]:
        checks.append(control(meta,label))
        for rank in range(2):
            result=compare(steps[0,rank],steps[fi,rank],steps[ri,rank],num,rank)
            result['steps']=[0,fi,ri]
            if not pilot:
                assert result['stats_first']==[M,F],(num,result['stats_first'])
                assert all(result['earlier_tensors'].values()),result['earlier_tensors']
            results.append(result)
            print(result['stats_first'],result['earlier_tensors'])
            print(num,rank,[result['tensor'][p]['BF']['changed'] for p in ('Functional.input','Functional.weight','Functional.bias','Module.output','norm1.input','decoder.hidden_states')],flush=True)
    receipts=[raw]
    cold=[]
    for item in config.get('first_prefill',[]):
        extra,logs,receipt=read(item['tag'])
        assert logs['wheel']==meta['wheel']
        receipts.append(receipt)
        check=control(logs,item['label'])
        assert set(extra)=={(0,0),(0,1),(1,0),(1,1)}
        assert item['label']+'-B.json' not in logs
        assert receipt['files']['request0.json']==raw['files']['request0.json']
        for rank in range(2):
            fact=compare(steps[0,rank],extra[0,rank],extra[1,rank],item['row'],rank)
            if not pilot:
                assert fact['stats_first']==[M,F]
            cold.append(dict(archive=receipt['archive'],control=check,result=fact,global_steps=[0,0,1]))
    supplemental=[]
    for other in config.get('other_images',[]):
        extra,logs,receipt=read(other)
        assert logs['wheel']==meta['wheel'] and receipt['files']['request0.json']!=raw['files']['request0.json']
        receipts.append(receipt)
        for number,label,a,z in [(16,'0-vision.compute_precision',1,2),(32,'1-vision.input_quant',3,4)]:
            check=control(logs,label)
            for rank in range(2):
                result=compare(extra[0,rank],extra[a,rank],extra[z,rank],number,rank)
                supplemental.append(dict(archive=receipt['archive'],control=check,result=result,global_steps=[0,a,z]))
        del extra
    clean_only=[]
    if 'clean_first' in config:
        extra,logs,receipt=read(config['clean_first'])
        assert logs['wheel']==meta['wheel'] and receipt['files']['request0.json']==raw['files']['request0.json']
        assert set(extra)=={(0,0),(0,1)}
        receipts.append(receipt)
        for i in range(2):
            key='cold-'+str(i)
            on,status,off=[logs[key+'-'+k+'.json']for k in ('enable','status','disable')]
            assert all(r['value']['report']['attempts']['hits']==0 for r in status['ranks'])
            assert off['recovery_proven'] and all(r['hooks']==0 and r['idle_audit'] for r in off['ranks'])
        for rank in range(2):
            for key in earlier+[M,F]:
                assert eq_data(steps[0,rank],extra[0,rank],key),(rank,key)
            downstream={}
            for prefix in ('Module.','Functional.'):
                a=steps[0,rank]['data']
                b=extra[0,rank]['data']
                downstream[prefix]=next((k for k in a if k.startswith(prefix) and a[k]!=b.get(k)),None)
            clean_only.append(dict(first_later_stats=downstream,rank=rank,archive=receipt['archive'],step=0,prior_hits=0,
                                   earlier_and_target_equal=True,hooks=0))
    summary=dict(other_images=supplemental,clean_before_first_request=clean_only,verification='PASS',wheel=meta['wheel'],task='statistics',level='mix',archives=receipts,checks=checks,results=results,cold=cold)
    file=base/('pilot-'+tag+'.json' if pilot else 'measurement.json')
    buf=(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
    if file.exists() and not pilot:
        assert file.read_bytes()==buf
    else:
        file.write_bytes(buf)
    print('PASS',sha(file))
if __name__=='__main__':main()
