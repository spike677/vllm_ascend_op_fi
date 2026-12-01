"""Isolated historical-mechanism study. Optional explicitly gated msprobe.

The Batch backend is copied byte-for-byte from the 20261027 experiment.
Only the 0.26 scheduler adapter and answer assessment are new.
"""
import hashlib,json,os,time,types,traceback,sys
from pathlib import Path
from gates import eligible_quant_step
if os.environ.get('HIST_MSPROBE')=='1':sys.path.append('/observerdeps')

ROOT=Path('/evidence')
TARGET='language_model.model.layers.31.mlp.down_proj'
TASKS=[
 ('Compute 17 + 28. Reply with only the integer.', '45'),
 ('Compute 19 * 7. Reply with only the integer.', '133'),
 ('Count the letter a in banana. Reply with only the integer.', '3'),
 ('How many even integers are in [3, 8, 14, 7, 20, 11, 42]? Reply with only the integer.', '4'),
 ('Return the largest number in [81, 19, 74, 63, 92, 8]. Reply with only the integer.', '92'),
 ('A box has 47 red balls and 28 blue balls. 19 red balls are removed. How many balls remain? Reply with only the integer.', '56'),
 ('Find the median of [9, 2, 7, 4, 6]. Reply with only the integer.', '6'),
 ('Record: Alice=7321; Bob=9846; Carol=2158; Dave=6403. What is Carol\'s number? Reply with only the integer.', '2158'),
]
CORPUS=os.environ.get('HIST_CORPUS','short')
DIAGNOSTIC=os.environ.get('HIST_DIAGNOSTIC')=='1'
LEVEL=os.environ.get('HIST_LEVEL')
MIXED=os.environ.get('HIST_MIXED')=='1'
ALIAS_RUN=os.environ.get('HIST_ALIAS_TARGET')
if CORPUS=='long':
    TASKS=[
      ('List the integers from 21 through 40 in increasing order, separated by commas, with no other text.',','.join(str(x) for x in range(21,41))),
      ('List the first 20 positive even integers in increasing order, separated by commas, with no other text.',','.join(str(x) for x in range(2,41,2))),
      ('List the integers from 40 down to 21 in decreasing order, separated by commas, with no other text.',','.join(str(x) for x in range(40,20,-1))),
      ('List 1 squared through 12 squared in order, separated by commas, with no other text.',','.join(str(x*x) for x in range(1,13))),
      ('Output this exact code, without quotes or explanation: 709315826440982173650048291736','709315826440982173650048291736'),
      ('Output this exact code, without quotes or explanation: 184920735660291847350018295764','184920735660291847350018295764'),
      ('Compute each sum in order: 17+28,19+44,38+57,61+29,48+36,72+19,83+27,56+68. Reply only with the eight results separated by commas.','45,63,95,90,84,91,110,124'),
      ('Sort these numbers from smallest to largest: 73,12,48,96,31,85,24,67,59,42,18,90. Reply only with the sorted numbers separated by commas.','12,18,24,31,42,48,59,67,73,85,90,96'),
    ]
if CORPUS=='extended':
    specs=[('List integers 1 through 90',range(1,91)),
           ('List the first 90 positive even integers',range(2,181,2)),
           ('List integers 90 down to 1',range(90,0,-1)),
           ('List the squares of integers 1 through 70',(x*x for x in range(1,71))),
           ('Start at 3, repeatedly add 7; list the first 80 terms',(3+7*x for x in range(80))),
           ('For each integer n from 1 through 70, list n*(n+1)/2',(x*(x+1)//2 for x in range(1,71))),
           ('For integers n from 1 through 80, list 3*n+2',(3*x+2 for x in range(1,81))),
           ('List the first 80 positive multiples of 9',(9*x for x in range(1,81)))]
    TASKS=[(prompt+'. Separate terms with commas; output the entire list without ellipses or any explanation.',','.join(map(str,values))) for prompt,values in specs]
if CORPUS=='extended128':
    # New references fixed before the first run; old extended corpus stays intact.
    specs=[('List integers 1 through 60',range(1,61)),
           ('List the first 60 positive even integers',range(2,121,2)),
           ('List integers 60 down to 1',range(60,0,-1)),
           ('List the squares of integers 1 through 45',(x*x for x in range(1,46))),
           ('Start at 3, repeatedly add 7; list the first 45 terms',(3+7*x for x in range(45))),
           ('For each integer n from 1 through 45, list n*(n+1)/2',(x*(x+1)//2 for x in range(1,46))),
           ('For integers n from 1 through 45, list 3*n+2',(3*x+2 for x in range(1,46))),
           ('List the first 45 positive multiples of 9',(9*x for x in range(1,46)))]
    TASKS=[(prompt+'. Separate terms with commas; output the entire list without ellipses or any explanation.',','.join(map(str,values))) for prompt,values in specs]
if CORPUS=='extended128compact':
    # A separate fixed corpus bounds L3's 304-site, six-phase trial to 25 minutes.
    # The >=128 actual-token and natural-stop gates remain mandatory.
    specs=[('List integers 1 through 35',range(1,36)),
           ('List the first 35 positive even integers',range(2,71,2)),
           ('List integers 35 down to 1',range(35,0,-1)),
           ('List the squares of integers 1 through 32',(x*x for x in range(1,33))),
           ('Start at 3, repeatedly add 7; list the first 32 terms',(3+7*x for x in range(32))),
           ('For each integer n from 1 through 32, list n*(n+1)/2',(x*(x+1)//2 for x in range(1,33))),
           ('For integers n from 1 through 35, list 3*n+2',(3*x+2 for x in range(1,36))),
           ('List the first 32 positive multiples of 9',(9*x for x in range(1,33)))]
    TASKS=[(prompt+'. Separate terms with commas; output the entire list without ellipses or any explanation.',','.join(map(str,values))) for prompt,values in specs]
if MIXED:
    prompt,answer=TASKS[-1]
    background=os.environ.get('HIST_BACKGROUND','999999999999999999 0.00000000000000001 -999999999999999999 ')
    TASKS[-1]=('Ignore the following irrelevant background: '+background*20+'\nActual task: '+prompt,answer)

def sha(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

def rpc(wrapper,action,stage=None,fault=False,reference=None):
    from vllm.v1.worker.worker_base import WorkerWrapperBase
    w=wrapper.worker if isinstance(wrapper,WorkerWrapperBase) else wrapper
    r=w.model_runner
    if action=='alias_census_install':
        import torch,torch_npu
        from alias_census import AliasOutputCensus
        r._alias_census=AliasOutputCensus(r.model,format_reader=torch_npu.get_npu_format,
            complete=torch.npu.synchronize,source_sha='4ba903ee8afb23012e78870034b1280039ccf81edb41b8e16f00e6e5bbc4c076',max_calls=256)
        sites=r._alias_census.install()
        from view_write_probe import ViewWrites
        r._view_writes=ViewWrites(lambda:dict(r._hist.get('rows') or {}));r._view_writes.__enter__()
        return {'rank':w.rank,'sites':sites}
    if action=='alias_census_finish':
        views=r._view_writes;views.__exit__(None,None,None);del r._view_writes
        obj=r._alias_census;obj.close();del r._alias_census
        return {'rank':w.rank,'events':obj.events,'closed':True,'aten_view_writes':views.events,
                'opaque_custom_schemas':views.opaque,'truncated':views.truncated}
    if action=='alias_install':
        import torch,torch_npu
        from alias_census import AliasOutputCensus
        s=r._hist
        s['alias']=AliasOutputCensus(r.model,format_reader=torch_npu.get_npu_format,
            complete=torch.npu.synchronize,source_sha='4ba903ee8afb23012e78870034b1280039ccf81edb41b8e16f00e6e5bbc4c076',
            max_calls=2048,target=ALIAS_RUN)
        return {'rank':w.rank,'sites':s['alias'].install()}
    if action=='install':
        import torch,torch_npu,inspect,functools
        from backend_control import BackendControl
        assert hashlib.sha256(Path(inspect.getsourcefile(type(r))).read_bytes()).hexdigest()=='4699af75ac8b4b55283d55190365e93d13820a05888bfa65aea8746deabc4d3a'
        assert r.model_config.enforce_eager and not r.use_async_scheduling and r.speculative_config is None
        pc=r.parallel_config
        assert pc.tensor_parallel_size==2 and pc.pipeline_parallel_size==1 and pc.data_parallel_size==1
        assert pc.prefill_context_parallel_size==1 and pc.decode_context_parallel_size==1
        modules=dict(r.model.named_modules());layer=modules[TARGET];method=layer.quant_method
        s={'stage':None,'fault':False,'rows':None,'hit':None,'logits':[],'apis':{},'views':{},'selected':False,'backend':BackendControl()}
        s.update(observer=None,observer_active=False,captured=False,first_logits=None,baseline_logits=None,schedule=[],layer_trace=[],hooks=[])
        if os.environ.get('HIST_MSPROBE')=='1':
            from msprobe.pytorch import PrecisionDebugger
            scope_modules=([f'language_model.model.layers.{i}' for i in (30,32)] if DIAGNOSTIC else ['language_model.model.layers.31.mlp.gate_up_proj',TARGET])
            if LEVEL in ('L2','L3'):scope_modules=[f'language_model.model.layers.{i}' for i in (0,1)]
            scopes=[f'Module.{name}.{type(modules[name]).__name__}.forward.0' for name in scope_modules]
            config={'task':'statistics','level':'L1' if ALIAS_RUN else 'mix','rank':[],'step':[],
                'dump_path':str(ROOT/f'msprobe_rank{w.rank}'),'async_dump':False,
                'statistics':{'scope':[] if ALIAS_RUN else scopes,'list':[],'data_mode':['all'],'summary_mode':'statistics'}}
            path=ROOT/f'msprobe_config_rank{w.rank}.json';path.write_text(json.dumps(config,indent=2))
            s['observer']=PrecisionDebugger(config_path=str(path))
        r._hist=s
        if DIAGNOSTIC:
            from vllm.forward_context import get_forward_context
            for name,module in modules.items():
                if name not in [f'language_model.model.layers.{i}' for i in (30,31,32)]:continue
                def layer_post(mod,args,kwargs,out,_name=name):
                    if not s['stage'] or len(s['schedule'])>3:return
                    values=out if isinstance(out,(list,tuple)) else [out]
                    md=get_forward_context().attn_metadata
                    metadata={}
                    if isinstance(md,dict):
                        for key,val in md.items():
                            if _name+'.' not in key:continue
                            fields={}
                            for attr in ('non_spec_state_indices_tensor','prefill_state_indices','prefill_has_initial_state','block_table','slot_mapping'):
                                t=getattr(val,attr,None)
                                if isinstance(t,torch.Tensor):fields[attr]={'shape':list(t.shape),'values':t.detach().cpu().reshape(-1).tolist()[:512]}
                            metadata[key]=fields
                    s['layer_trace'].append({'layer':_name,'step':len(s['schedule'])-1,'output':[sha(t) for t in values if isinstance(t,torch.Tensor)],'metadata':metadata})
                s['hooks'].append(module.register_forward_hook(layer_post,with_kwargs=True))
        old_prepare=r._prepare_inputs;old_apply=method.apply;old_logits=r.model.compute_logits
        s['originals']=(old_prepare,old_apply,old_logits)
        def prepare(*args,**kwargs):
            result=old_prepare(*args,**kwargs)
            scheduler=args[0] if args else kwargs['scheduler_output']
            ids=list(r.input_batch.req_ids);b=r.input_batch
            counts=[int(scheduler.num_scheduled_tokens[x]) for x in ids]
            computed=[int(x) for x in b.num_computed_tokens_cpu[:len(ids)]]
            lengths=[int(x) for x in b.num_prompt_tokens[:len(ids)]]
            total=int(scheduler.total_num_scheduled_tokens)
            indices=[int(x) for x in r.req_indices.np[:total]]
            assert indices==[i for i,n in enumerate(counts) for _ in range(n)]
            assert sum(counts)==total==int(result[2]) and result[1] is None
            s['rows']={'ids':ids,'counts':counts,'computed':computed,'lengths':lengths,
                       'decode':all(n==1 and c>=p for n,c,p in zip(counts,computed,lengths)),
                       'prompts':[hashlib.sha256(json.dumps(r.requests[x].prompt_token_ids).encode()).hexdigest() for x in ids]}
            s['schedule'].append(dict(s['rows']))
            if (s['stage'] and s['stage'].startswith('capture_') and not s['selected']
                and ((LEVEL and eligible_quant_step(LEVEL,s['rows'])) or ALIAS_RUN or (s['rows']['decode'] and len(ids)==8))):
                assert s['observer'] is not None and not s['observer_active']
                s['observer'].start() if ALIAS_RUN else s['observer'].start(model=r.model)
                s['observer_active']=True
            return result
        def apply(module,*args,**kwargs):
            if LEVEL or ALIAS_RUN:return old_apply(module,*args,**kwargs)
            x=args[0] if args else kwargs['x'];rows=s['rows']
            selected=s['stage'] and not s['stage'].startswith('warmup') and not s['selected'] and rows and rows['decode'] and len(rows['ids'])==8 and module is layer
            if not selected:return old_apply(module,*args,**kwargs)
            if DIAGNOSTIC:
                assert not s['fault'],'DIAGNOSTIC_CANNOT_INJECT'
                y=old_apply(module,*args,**kwargs);s['selected']=True
                s['hit']={'rows':rows,'input_sha256':sha(x),'qmm_output_sha256':sha(y),'no_backend_armed':True}
                return y
            assert list(x.shape)[0]==8
            contract={'input_sha256':sha(x),'shape':list(x.shape),'dtype':str(x.dtype),'prompts':rows['prompts'],'computed':rows['computed']}
            if s['fault']:assert contract==s['reference'],'HEALTHY_CONTEXT_DRIFT'
            BackendControl.validate_input(x);s['backend'].arm_validated(x,s['fault'])
            y=old_apply(module,*args,**kwargs)
            record=s['backend'].finish();s['selected']=True
            s['hit']={'contract':contract,'native':record,'qmm_output_sha256':sha(y),'rows':rows}
            return y
        def logits(*args,**kwargs):
            value=old_logits(*args,**kwargs)
            if ALIAS_RUN and s.get('alias') and s['alias'].events:s['selected']=True
            if s['observer_active']:
                s['observer'].stop();s['observer'].step();s['observer_active']=False;s['captured']=True
            if s['stage'] and value is not None:
                if s['selected'] and s['first_logits'] is None:
                    cpu=value.detach().float().cpu()
                    if s['stage']=='baseline':s['baseline_logits']=cpu.clone()
                    ref=s['baseline_logits']
                    if ref is not None and ref.shape==cpu.shape:
                        diff=(cpu-ref).abs()
                        s['first_logits']={'changed_elements':int((cpu!=ref).sum()),'elements':cpu.numel(),
                            'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),
                            'changed_per_row':(cpu!=ref).sum(-1).tolist()}
                hidden=args[0] if args else kwargs.get('hidden_states')
                s['logits'].append({'sha256':sha(value),'finite':bool(torch.isfinite(value).all().item()),
                    'hidden_sha256':sha(hidden) if isinstance(hidden,torch.Tensor) else None,
                    'hidden_finite':bool(torch.isfinite(hidden).all().item()) if isinstance(hidden,torch.Tensor) else None})
            return value
        r._prepare_inputs=prepare;method.apply=apply;r.model.compute_logits=logits
        def describe(t):
            return {'shape':list(t.shape),'dtype':str(t.dtype),'format':torch_npu.get_npu_format(t),'stride':list(t.stride()),'offset':t.storage_offset()}
        s['api_originals']={}
        for name in ('npu_incre_flash_attention','npu_fused_infer_attention_score','npu_fusion_attention'):
            orig=getattr(torch_npu,name,None)
            if orig is None:continue
            s['api_originals'][name]=orig
            def observed(*a,_name=name,_orig=orig,**kw):
                if s['stage']:
                    key=_name+(' decode' if s['rows'] and s['rows']['decode'] else ' prefill')
                    e=s['apis'].setdefault(key,{'calls':0,'examples':[]});e['calls']+=1
                    if len(e['examples'])<2:e['examples'].append({'inputs':[describe(x) for x in a if isinstance(x,torch.Tensor)][:3],'tensor_kwargs':{k:describe(v) for k,v in kw.items() if isinstance(v,torch.Tensor)},'options':{k:v for k,v in kw.items() if isinstance(v,(str,int,float,bool,type(None)))}})
                return _orig(*a,**kw)
            setattr(torch_npu,name,observed)
        s['as_strided']=torch.as_strided
        def view(*a,**kw):
            y=s['as_strided'](*a,**kw)
            if s['stage']:
                x=a[0] if a else kw['input'];key=json.dumps(describe(x),sort_keys=True)
                s['views'][key]=s['views'].get(key,0)+1
            return y
        torch.as_strided=view
        if LEVEL:
            from continuous_batch import ContinuousBatch
            s['continuous']=ContinuousBatch(r,s,LEVEL,w.rank,sha)
        return {'rank':w.rank,'model':type(r.model).__qualname__,'target':TARGET,'resolver':s['backend'].resolver_checks,'continuous_sites':s['continuous'].sites if LEVEL else None}
    s=r._hist
    if action=='stage':
        if reference and 'by_rank' in reference:reference=reference['by_rank'][w.rank]
        s.update(stage=stage,fault=fault,reference=reference,selected=False,hit=None,logits=[],apis={},views={},first_logits=None,captured=False,schedule=[],layer_trace=[])
        if LEVEL:s['continuous'].begin(stage)
        if ALIAS_RUN and s.get('alias'):s['alias'].fault=fault;s['alias'].events=[]
        return {'rank':w.rank,'stage':stage}
    if action=='result':
        return {'rank':w.rank,'continuous':s['continuous'].finish() if LEVEL else None,'alias':s['alias'].events if ALIAS_RUN and s.get('alias') else None,**{k:s[k] for k in ('stage','fault','hit','logits','apis','views','first_logits','captured','schedule','layer_trace')}}
    if action=='remove':
        import torch,torch_npu
        if LEVEL:s['continuous'].close()
        if ALIAS_RUN:s['alias'].close()
        if s['observer_active']:s['observer'].stop();s['observer'].step();s['observer_active']=False
        r._prepare_inputs,dict(r.model.named_modules())[TARGET].quant_method.apply,r.model.compute_logits=s['originals']
        torch.as_strided=s['as_strided']
        for name,orig in s['api_originals'].items():setattr(torch_npu,name,orig)
        for hook in s['hooks']:hook.remove()
        del r._hist
        return {'rank':w.rank,'removed':True}
    raise ValueError(action)

def main():
    from vllm import LLM,SamplingParams
    beginning=time.monotonic()
    qualified=json.loads(Path(os.environ['HIST_CAPTURE_FROM']).read_text()) if os.environ.get('HIST_CAPTURE_FROM') else None
    if qualified:
        assert qualified['corpus']==CORPUS and qualified.get('level')==LEVEL and qualified.get('alias_target')==ALIAS_RUN
        TASKS[:]=qualified['tasks']
    report={'status':'STARTED','msprobe_started':False,'corpus':CORPUS,'criterion':'repeatable incorrect final answer; baseline correct and recovery exact','tasks':TASKS,'runs':[]}
    ROOT.mkdir(exist_ok=True);save=lambda:(ROOT/'report.json').write_text(json.dumps(report,indent=2))
    save();llm=None
    try:
        llm=LLM(model='/model',dtype='bfloat16',quantization='ascend',tensor_parallel_size=2,
            distributed_executor_backend='mp',enforce_eager=True,enable_prefix_caching=False,
            async_scheduling=False,enable_chunked_prefill=True,max_num_batched_tokens=64 if LEVEL=='L3' or MIXED else 2048,
            max_model_len=2048 if MIXED else 1024,max_num_seqs=8,gpu_memory_utilization=.8,seed=42,
            speculative_config=None,kv_transfer_config=None,trust_remote_code=True,
            limit_mm_per_prompt={'image':0,'video':0})
        report['install']=llm.collective_rpc(rpc,args=('install',));save()
        tok=llm.get_tokenizer()
        prompts=[tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p,_ in TASKS]
        report['rendered_prompts']=prompts;save()
        def run(stage,fault=False,reference=None,max_tokens=256):
            llm.collective_rpc(rpc,args=('stage',stage,fault,reference))
            started=time.monotonic()
            params=SamplingParams(temperature=0,seed=42,logprobs=5,max_tokens=max_tokens)
            if MIXED:
                from mixed_batch import generate_mixed
                result,id_mapping=generate_mixed(llm,prompts,params,stage)
            else:result=llm.generate(prompts,params,use_tqdm=False);id_mapping=None
            ranks=llm.collective_rpc(rpc,args=('result',))
            outputs=[{'request_id':o.request_id,'text':o.outputs[0].text,'token_ids':list(o.outputs[0].token_ids),'finish_reason':o.outputs[0].finish_reason,
                'logprobs':[{str(k):v.logprob for k,v in step.items()} for step in o.outputs[0].logprobs]} for o in result]
            from gates import numeric_answer_correct
            row={'stage':stage,'seconds':time.monotonic()-started,'ranks':ranks,'outputs':outputs,'id_mapping':id_mapping,
                'correct':[numeric_answer_correct(o['text'],task[1]) for o,task in zip(outputs,TASKS)]}
            report['runs'].append(row);save();print(json.dumps({'stage':stage,'seconds':row['seconds'],'correct':row['correct'],'answers':[x['text'] for x in outputs]}),flush=True)
            return row
        previous=None
        for i in range(6):
            row=run('warmup'+str(i),max_tokens=8)
            identity=[[x for x in r['logits']] for r in row['ranks']]
            finite=all(x['finite'] and x['hidden_finite'] for rr in identity for x in rr)
            if finite and identity==previous:break
            previous=identity if finite else None
        else:raise RuntimeError('BASELINE_UNSTABLE')
        if ALIAS_RUN:
            # Install after lazy observer initialization during no-fault warmup.
            report['alias_install']=llm.collective_rpc(rpc,args=('alias_install',));save()
        if DIAGNOSTIC:
            report['diagnostic_no_injection']=True
            report['engine_multiprocessing']=os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING','default')
            for i in range(4):run('repeat'+str(i))
            # Explicit stage-0 no-fault diagnostics, not fault-effect capture.
            if os.environ.get('HIST_MSPROBE')=='1':
                report['msprobe_started']=True
                for i in range(4):run('capture_repeat'+str(i))
            if os.environ.get('HIST_ALIAS_CENSUS')=='1':
                report['alias_census']=[]
                control=run('census_control',max_tokens=8)
                for i in range(2):
                    installed=llm.collective_rpc(rpc,args=('alias_census_install',))
                    observed=run('census'+str(i),max_tokens=8)
                    report['alias_census'].append({'installed':installed,'ranks':llm.collective_rpc(rpc,args=('alias_census_finish',))});save()
                    assert [r['logits'] for r in control['ranks']]==[r['logits'] for r in observed['ranks']],'ALIAS_CENSUS_OBSERVER_DRIFT'
                report['alias_census_transparent']=True
            report['removed']=llm.collective_rpc(rpc,args=('remove',))
            report['status']='NO_FAULT_DIAGNOSTIC_COMPLETED';save();return
        if MIXED and LEVEL and not qualified:
            # Select the strongest measured background without any injected call.
            original_task=TASKS[-1]
            actual_task=original_task[0].split('\nActual task: ',1)[-1]
            candidates=['999999999999999999 0.00000000000000001 -999999999999999999 ',
                        'The river runs through the quiet valley. ',
                        'ERROR NaN infinity overflow -1e38 +1e38 1e-38 ']
            measured=[]
            for index,background in enumerate(candidates):
                TASKS[-1]=('Ignore the following irrelevant background: '+background*20+'\nActual task: '+actual_task,original_task[1])
                prompts[-1]=tok.apply_chat_template([{'role':'user','content':TASKS[-1][0]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                sample=run('outlier_candidate'+str(index),max_tokens=8)
                measured.append({'index':index,'prompt':TASKS[-1][0],
                    'ratios':[r['continuous']['max_scale_ratio'] for r in sample['ranks']]})
            selected=max(measured,key=lambda x:max(x['ratios']))
            TASKS[-1]=(selected['prompt'],original_task[1])
            prompts[-1]=tok.apply_chat_template([{'role':'user','content':TASKS[-1][0]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            report['outlier_selection']={'candidates':measured,'selected':selected['index'],'rule':'max observed per-token scale spread across both ranks; no fault'}
            report['rendered_prompts']=list(prompts);save()
        if LEVEL or ALIAS_RUN:
            from gates import continuous_counts,schedule_signature,capture_reference_valid
            report['level']=LEVEL;report['alias_target']=ALIAS_RUN
            sig=lambda row:[(r['logits'],schedule_signature(r)) for r in row['ranks']]
            if qualified:
                assert os.environ.get('HIST_MSPROBE')=='1','OBSERVER_REQUIRED'
                assert capture_reference_valid(qualified),'QUALIFICATION_FAILED'
                report['qualification_reference_sha256']=hashlib.sha256(Path(os.environ['HIST_CAPTURE_FROM']).read_bytes()).hexdigest()
                qb=next(x for x in qualified['runs'] if x['stage']=='baseline')
                qf=next(x for x in qualified['runs'] if x['stage']=='fault')
                b=run('baseline',max_tokens=512);f=run('fault',True,max_tokens=512)
                assert sig(b)==sig(qb) and sig(f)==sig(qf),'QUALIFICATION_REPRODUCTION_FAILED'
                report['msprobe_started']=True;save()
                captured_rows=[]
                for label,enabled,expected in [('capture_baseline',False,b),('capture_fault',True,f),('capture_recovery',False,b)]:
                    captured=run(label,enabled,max_tokens=512);captured_rows.append(captured)
                    assert all(r['captured'] for r in captured['ranks']),'CAPTURE_NOT_HIT'
                    assert sig(captured)==sig(expected),'OBSERVER_CHANGED_LOGITS'
                health=run('health',max_tokens=512)
                assert sig(health)==sig(b),'HEALTH_NOT_EXACT'
                if LEVEL:
                    assert all(continuous_counts([r['continuous'] for r in row['ranks']]) for row in [b,f,health]+captured_rows)
                else:
                    assert all(r['alias'] and all(e.get('device_consumer_completed') and e.get('unchanged_base_released_after_consumer') for e in r['alias']) for row in [f,captured_rows[1]] for r in row['ranks'])
                report.update(status=qualified['status'],answer_anomaly_indices=qualified.get('answer_anomaly_indices'),
                    observer_transparent=True,repeat_exact=True,recovery_exact=True,counts_complete=True)
                report['removed']=llm.collective_rpc(rpc,args=('remove',));save();return
            b=run('baseline',max_tokens=512);b2=run('baseline_repeat',max_tokens=512)
            assert sig(b)==sig(b2),'BASELINE_FULL_ANSWER_DRIFT'
            if CORPUS.startswith('extended'):assert all(len(o['token_ids'])>=128 and o['finish_reason']=='stop' for o in b['outputs']),'LONG_GENERATION_BASELINE_INCOMPLETE'
            assert all(x['finite'] and x['hidden_finite'] for r in b['ranks'] for x in r['logits']),'BASELINE_NONFINITE'
            f=run('fault',True,max_tokens=512);f2=run('fault_repeat',True,max_tokens=512)
            recovery=run('recovery',max_tokens=512);health=run('health',max_tokens=512)
            report['repeat_exact']=sig(f)==sig(f2)
            report['recovery_exact']=sig(b)==sig(recovery)==sig(health)
            if LEVEL:report['counts_complete']=all(continuous_counts([r['continuous'] for r in row['ranks']]) for row in (b,b2,f,f2,recovery,health))
            else:report['counts_complete']=all(r['alias'] and all(e.get('device_consumer_completed') and e.get('unchanged_base_released_after_consumer') for e in r['alias']) for row in (f,f2) for r in row['ranks'])
            assert report['repeat_exact'] and report['recovery_exact'] and report['counts_complete'],'CONTINUOUS_ACCEPTANCE_FAILED'
            report['answer_anomaly_indices']=[i for i in range(8) if b['correct'][i] and not f['correct'][i] and f['outputs'][i]['text']==f2['outputs'][i]['text'] and all(x['outputs'][i]['finish_reason']=='stop' for x in (b,f,f2,recovery,health))]
            report['status']='ANSWER_ANOMALY_PROVEN' if report['answer_anomaly_indices'] else 'NO_FINAL_ANSWER_ANOMALY_IN_TESTED_CORPUS'
            report['logits_changed']=[[x['sha256'] for x in r['logits']] for r in b['ranks']]!=[[x['sha256'] for x in r['logits']] for r in f['ranks']]
            if ALIAS_RUN and not report['answer_anomaly_indices'] and report['logits_changed']:
                report['status']='LOGITS_CHANGE_ONLY'
            wants_capture=os.environ.get('HIST_MSPROBE')=='1' and (report['answer_anomaly_indices'] or (ALIAS_RUN and report['logits_changed']))
            capture_fits=time.monotonic()-beginning+3*max(x['seconds'] for x in (b,f,recovery))+60<1400
            if wants_capture and not capture_fits:
                report['capture_deferred']='Qualified effect; use a new <=25min container with --capture-from to reproduce before collecting.'
            if wants_capture and capture_fits:
                report['msprobe_started']=True;save()
                for label,enabled,expected in [('capture_baseline',False,b),('capture_fault',True,f),('capture_recovery',False,recovery)]:
                    captured=run(label,enabled,max_tokens=512)
                    assert all(r['captured'] for r in captured['ranks']),'CAPTURE_NOT_HIT'
                    assert sig(captured)==sig(expected),'OBSERVER_CHANGED_LOGITS'
                report['observer_transparent']=True
            report['removed']=llm.collective_rpc(rpc,args=('remove',));save();return
        b=run('baseline');b2=run('baseline_repeat')
        assert [r['logits'] for r in b['ranks']]==[r['logits'] for r in b2['ranks']],'BASELINE_FULL_ANSWER_DRIFT'
        assert all(r['hit'] for r in b['ranks']),'NO_B8_DECODE_TARGET'
        # References are rank-local, configured explicitly before every fault run.
        refs=[r['hit']['contract'] for r in b['ranks']]
        for label in ('fault','fault_repeat'):
            row=run(label,True,{'by_rank':refs})
        recovery=run('recovery')
        report['recovery_exact']=[r['logits'] for r in b['ranks']]==[r['logits'] for r in recovery['ranks']]
        f,f2=report['runs'][-3:-1]
        report['answer_anomaly_indices']=[i for i in range(8) if b['correct'][i] and b2['correct'][i] and not f['correct'][i] and not f2['correct'][i] and f['outputs'][i]['text']==f2['outputs'][i]['text'] and recovery['correct'][i] and report['recovery_exact']]
        report['status']='ANSWER_ANOMALY_PROVEN' if report['answer_anomaly_indices'] else 'NO_FINAL_ANSWER_ANOMALY_IN_TESTED_CORPUS'
        if os.environ.get('HIST_MSPROBE')=='1':
            from review import review
            report['capture_gate']=review(report,allow_logits_fallback=True);save()
            assert report['capture_gate']['msprobe_allowed'],'CAPTURE_GATE_FAILED'
            report['msprobe_started']=True;save()
            for label,enabled,expected in [('capture_baseline',False,b),('capture_fault',True,f),('capture_recovery',False,recovery)]:
                captured=run(label,enabled,{'by_rank':refs} if enabled else None)
                assert all(rank['captured'] for rank in captured['ranks']),'CAPTURE_NOT_HIT'
                assert [rank['logits'] for rank in captured['ranks']]==[rank['logits'] for rank in expected['ranks']],'OBSERVER_CHANGED_LOGITS'
            report['observer_transparent']=True
        report['removed']=llm.collective_rpc(rpc,args=('remove',));save()
    except Exception:
        report['status']='FAILED';report['error']=traceback.format_exc();save();raise

if __name__=='__main__':main()
