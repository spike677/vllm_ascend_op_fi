"""Read-only observation for a sealed, local TP service. No model write logic."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading

ROOT = Path('/evidence/scale-observation')
MARK = ROOT / 'phase'
PHASES = ('baseline','active','restored')


def require(ok, code):
    if not ok:
        raise RuntimeError('OBSERVE_SCALE_' + code)


def probe(path):
    # These read-only mounts contain the approved debugger and its dependencies.
    # They have no product modules. Installed framework packages take precedence.
    sys.path.extend(['/msprobe_packages','/observerdeps'])
    import msprobe
    from msprobe.pytorch import PrecisionDebugger
    from msprobe.pytorch.dump.module_dump import module_processor
    # The historical inference observer preserves the callable identity.
    # Only the checkpoint/backward safety wrapper is unnecessary in eager
    # inference. Both module hooks and API hooks remain enabled.
    require(callable(module_processor.wrap_forward_with_hook_safety), 'MODULE_HOOK')
    module_processor.wrap_forward_with_hook_safety=lambda module: None
    require(Path(msprobe.__file__).resolve().is_relative_to('/msprobe_packages/msprobe'), 'ORIGIN')
    cfg=dict(task='statistics',level='mix',rank=[],step=[],async_dump=False,
             dump_path=str(path/'observation'),statistics=dict(scope=[],list=[],data_mode=['all'],
                                                           summary_mode='statistics',tensor_list=[]))
    config=path/'config.json'
    config.write_text(json.dumps(cfg))
    config.chmod(0o600)
    return PrecisionDebugger(config_path=str(config))


def check():
    import torch
    path=ROOT/'selfcheck'
    path.mkdir(parents=True)
    dbg=probe(path)
    class Arithmetic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.echo=torch.nn.Identity()
        def forward(self,x):
            return self.echo(torch.add(x,2.0))
    model=Arithmetic().eval()
    x=torch.tensor([1.,2.])
    with torch.inference_mode():
        dbg.start(model=model,rank_id=0)
        y=model(x)
        dbg.stop()
        dbg.step()
    folder=path/'observation'/'step0'/'rank0'
    parts={k:json.loads((folder/(k+'.json')).read_bytes()) for k in ('dump','stack','construct')}
    d=parts['dump']
    require(y.tolist()==[3.,4.] and d['task']=='statistics' and d['level']=='mix'
            and any('add.' in key and any(t.get('Min')==3 and t.get('Max')==4
                    for t in event.get('output',[])) for key,event in d['data'].items())
            and any(k.startswith('Module.') for k in d['data']) and not list(path.rglob('*.pt')),
            'STATISTICS_SELFTEST')


def install(runner,identity,cache,ops):
    import torch
    from fault_injection.b3.readonly_v2_rows import request_rows
    rank=identity['rank']
    require(identity['tp']==[0,1] and rank in (0,1) and identity['runtime']['dp']==1
            and identity['profile']=='q4-tp2' and cache.model is runner.model,'TOPOLOGY')
    path=ROOT/('worker-'+str(rank))
    path.mkdir(parents=True,mode=0o700)
    manifest={}
    weights={}
    for (role,layer),pin in cache.pins.items():
        if role not in ('qkv','qsa_index') or pin.split is not None:
            continue
        w=pin.methods[0].weight
        key=w.data_ptr()
        require(key not in weights and w.dtype==torch.int8, 'WEIGHT_OWNER')
        weights[key]=(layer,role)
        manifest[pin.path]=dict(layer=layer,role=role,shape=list(w.shape),
                                format=ops.get_npu_format(w))
    require(weights and len(weights)==len(manifest), 'DECLARATION')
    clone=torch.Tensor.clone
    debugger=probe(path)
    execute=runner.execute_model
    native_dq,native_qmm,prepare=ops.npu_dynamic_quant,ops.npu_quant_matmul,runner.prepare_inputs
    require(not any(hasattr(f,'_d032_v2') for f in (native_dq,native_qmm,prepare)),'ORDER')
    header=dict(rank=rank,tp=identity['tp'],boot=identity['boot'],manifest=cache.digest,
                reader=manifest,task='statistics',level='mix',worker=os.getpid(),stores_weights=False,
                private='activation edges only',module_hooks=True,checkpoint_wrapper=False,
                installed_before_session=True)
    (path/'identity.json').write_text(json.dumps(header,sort_keys=True))
    state=dict(frame=None,step=0)
    def active():
        f=state['frame']
        return f is not None and f['thread']==threading.get_ident()

    @wraps(prepare)
    def observe_batch(*args,**kwargs):
        batch=prepare(*args,**kwargs)
        if not MARK.is_file():
            return batch
        require(state['frame'] is None and state['step']<64, 'FRAME')
        stage=MARK.read_text().strip()
        require(stage in PHASES, 'PHASE')
        rows=request_rows(runner,batch)
        require(rows['token_row_status']=='OBSERVED' and 0<batch.num_tokens<=512,'AXIS')
        p=batch.positions[:batch.num_tokens].detach().cpu().tolist()
        require(len(p)==batch.num_tokens and all(type(x) is int and x>=0 for x in p),'POSITION')
        state['frame']=dict(step=state['step'],phase=stage,thread=threading.get_ident(),
                            rows=rows,positions=p,seen=set(),packets={},record=[],count=0,values={})
        debugger.start(model=runner.model,rank_id=rank)
        return batch

    @wraps(execute)
    def observe_step(*args,**kwargs):
        result=execute(*args,**kwargs)
        if active():
            debugger.stop()
            debugger.step()
            f=state['frame']
            require(f['seen']==set(weights.values()), 'INCOMPLETE_READERS')
            # Separate private operands are not part of the msProbe statistics.
            data=path/'private'
            data.mkdir(exist_ok=True,mode=0o700)
            file=data/('step'+str(f['step'])+'.pt')
            cpu={k:v.detach().cpu() for k,v in f['values'].items()}
            with file.open('xb') as fp:
                torch.save(cpu,fp)
            record={k:v for k,v in f.items() if k not in ('packets','thread','seen','values')}
            record['operands_sha256']=sha256(file.read_bytes()).hexdigest()
            with (path/'frames.jsonl').open('a',encoding='utf-8') as fp:
                print(json.dumps(record,sort_keys=True),file=fp)
            state['step']+=1
            state['frame']=None
        return result

    @wraps(native_dq)
    def observe_dq(*args,**kwargs):
        out=native_dq(*args,**kwargs)
        if active() and isinstance(out,(tuple,list)) and len(out)==2:
            q,s=out
            if q.ndim==2 and q.dtype==torch.int8 and q.shape[1]==cache.geometry['hidden_size']:
                f=state['frame']
                require(len(f['packets'])<256 and len(q)<=1024,'LIMIT')
                f['count']+=1
                # Match the real returned storage, not a recalculated quantizer.
                f['packets'][q.data_ptr()]=(q,s,f['count'])
        return out

    @wraps(native_qmm)
    def observe_qmm(*args,**kwargs):
        if not active():
            return native_qmm(*args,**kwargs)
        w=args[1] if len(args)>1 else kwargs['x2']
        which=weights.get(w.data_ptr())
        if which is None:
            return native_qmm(*args,**kwargs)
        layer,role=which
        f=state['frame']
        q=args[0] if args else kwargs['x1']
        scale=kwargs['pertoken_scale']
        require(which not in f['seen'] and q.data_ptr() in f['packets'],'EDGE')
        q0,s0,source=f['packets'][q.data_ptr()]
        n=len(f['positions'])
        require(n<=len(q)<=len(q0) and scale.numel()==len(q) and s0.numel()==len(q0),'READ_LAYOUT')
        # Private cross-check. Keep output and actual arguments separate
        # even when they alias. Never serialize weights.
        fields={'dqcode':clone(q0),'dqscale':clone(s0),
                'qmmcode':clone(q),'qmmscale':clone(scale)}
        out=native_qmm(*args,**kwargs)
        fields['result']=clone(out)
        tag='edge'+str(len(f['seen']))
        for label,v in fields.items():
            f['values'][tag+label]=v
        f['seen'].add(which)
        f['record'].append(dict(layer=layer,role=role,producer=source,name=tag,
                               rows=len(q),scale_alias=scale.data_ptr()==s0.data_ptr()))
        return out

    runner.execute_model=observe_step
    runner.prepare_inputs=observe_batch
    ops.npu_dynamic_quant=observe_dq
    ops.npu_quant_matmul=observe_qmm
    return header
