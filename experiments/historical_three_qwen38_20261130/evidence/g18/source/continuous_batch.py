"""Experimental continuous arming of the unchanged historical Native backend."""
import gzip,hashlib,json,pathlib,inspect,traceback
from gates import eligible_quant_step

class ContinuousBatch:
    def __init__(self,runner,state,level,rank,sha):
        self.runner=runner;self.state=state;self.level=level;self.rank=rank;self.sha=sha
        self.methods=[];self.sites=[];self.log=None;self.counts={};self.stage=None
        import torch_npu
        self.api=torch_npu;self.current=None
        assert level in ('L1','L2','L3')
        for name,module in runner.model.named_modules():
            method=getattr(module,'quant_method',None)
            scheme=getattr(method,'quant_method',None)
            if method is None or 'w8a8_dynamic' not in type(scheme).__module__:continue
            assert hashlib.sha256(pathlib.Path(inspect.getsourcefile(type(scheme))).read_bytes()).hexdigest()=='ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de','SCHEME_SOURCE_DRIFT'
            if level=='L1' and name!='language_model.model.layers.31.mlp.down_proj':continue
            if level=='L2' and not name.endswith('.mlp.down_proj'):continue
            original=method.apply
            def apply(mod,*args,_name=name,_original=original,**kwargs):
                rows=state['rows'];active=self.stage and not self.stage.startswith('warmup')
                if not active or rows is None:return _original(mod,*args,**kwargs)
                if not eligible_quant_step(level,rows):
                    if self.stage.startswith('outlier_candidate'):
                        x=args[0] if args else kwargs['x']
                        scales=x.detach().float().abs().amax(-1).cpu()/127
                        event={'site':_name,'rows':rows,'per_token_scales':scales.tolist(),'read_only_scale_census':True}
                        spread=float(scales.max()/scales.min())
                        if spread>self.counts['max_scale_ratio']:
                            self.counts['max_scale_ratio']=spread;self.counts['outlier_example']=event
                        self.log.write(json.dumps(event)+'\n')
                    return _original(mod,*args,**kwargs)
                x=args[0] if args else kwargs['x'];self.counts['eligible']+=1
                try:
                    state['backend'].validate_input(x)
                    # Native ABI is deliberately unchanged: never split a call to evade its limits.
                    assert x.shape[0]<=64 and x.numel()<=1048576,'HISTORICAL_NATIVE_INPUT_LIMIT'
                    input_sha=sha(x)
                    assert self.current is None,'NESTED_QUANT_CALL'
                    self.current=[]
                    state['backend'].arm_validated(x,state['fault'])
                    previous_qmm=self.api.npu_quant_matmul
                    def observed_qmm(*qa,**qk):
                        q=qa[0] if qa else qk.get('x1',qk.get('x'))
                        event={'quantized_input_sha256':sha(q)}
                        self.current.append(event)
                        result=previous_qmm(*qa,**qk)
                        event['qmm_result_sha256']=sha(result)
                        return result
                    self.api.npu_quant_matmul=observed_qmm
                    try:y=_original(mod,*args,**kwargs)
                    finally:
                        if self.api.npu_quant_matmul is observed_qmm:self.api.npu_quant_matmul=previous_qmm
                    native=state['backend'].finish()
                    assert native['prepare_hits']==native['execute_hits']==1
                    assert native['fault_executions']==int(state['fault'])
                    assert native['prepare_errors']==native['execution_errors']==0
                    output_sha=sha(y)
                    assert len(self.current)==1,('EXACTLY_ONE_QMM_REQUIRED',len(self.current),repr(self.api.npu_quant_matmul))
                    self.counts['native_hits']+=1;self.counts['qmm_consumed']+=1
                    event={'ordinal':self.counts['eligible'],'site':_name,'shape':list(x.shape),
                           'rows':rows,'input_sha256':input_sha,'qmm_output_sha256':output_sha,'native':native,'actual_qmm':self.current}
                    if not state['selected']:
                        state['selected']=True;state['hit']=event
                    if not state['fault']:
                        scales=x.detach().float().abs().amax(-1).cpu()/127
                        event['per_token_scales']=scales.tolist()
                        spread=float(scales.max()/scales.min())
                        if spread>self.counts['max_scale_ratio']:
                            self.counts['max_scale_ratio']=spread;self.counts['outlier_example']=event
                    self.log.write(json.dumps(event)+'\n')
                    return y
                except Exception:
                    self.counts['failed']+=1
                    failure={'counts':self.counts,'stage':self.stage,'site':_name,'rows':rows,
                        'shape':list(x.shape) if hasattr(x,'shape') else None,'qmm_events':self.current,'error':traceback.format_exc()}
                    (pathlib.Path('/evidence')/f'calls-failure-rank{self.rank}-{self.stage}.json').write_text(json.dumps(failure,indent=2))
                    if self.log is not None:self.log.flush()
                    raise
                finally:self.current=None
            method.apply=apply;self.methods.append((method,original));self.sites.append(name)
        assert self.methods,'NO_DYNAMIC_QUANT_TARGETS'

    def begin(self,stage):
        self.finish();self.stage=stage
        self.counts=dict(rank=self.rank,eligible=0,native_hits=0,qmm_consumed=0,failed=0,max_scale_ratio=0)
        self.path=pathlib.Path('/evidence')/f'calls-rank{self.rank}-{stage}.jsonl.gz'
        self.log=gzip.open(self.path,'wt',encoding='utf-8')

    def finish(self):
        if self.log is not None:self.log.close();self.log=None
        if self.stage is None:return None
        return {**self.counts,'path':self.path.name,'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest()}

    def close(self):
        self.finish()
        for method,original in self.methods:method.apply=original
        self.methods.clear()
