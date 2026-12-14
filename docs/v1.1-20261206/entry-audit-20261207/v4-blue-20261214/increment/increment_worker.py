"""Single-position development RPC for a private, isolated, single-request server."""
import hashlib,os,secrets,re
from pathlib import Path
import torch,torch_npu
from control import first_failure
from rules17 import require,plan,resolve
from position_worker import Step
from more_probe import More
from vllm.distributed.parallel_state import get_tp_group

def discover(runner):
    model=runner.model
    cfg=runner.vllm_config.model_config.hf_text_config
    ratios=cfg.compress_ratios
    facts=[]
    for name,m in model.named_modules():
        match=re.search(r'(?:^|\.)layers\.(\d+)\.(.+)$',name)
        if name.split('.')[-1]=='lm_head':role,idx,kind='head',-1,'global'
        elif match:
            idx=int(match[1])
            role={'input_layernorm':'norm','mlp':'mlp','self_attn.wo_b':'output',
                  'self_attn.indexer.wq_b':'indexer','mlp.shared_experts.down_proj':'shared'}.get(match[2])
            if not role:continue
            kind='compressed' if ratios[idx] else 'plain'
            if role=='shared':
                parent=model.get_submodule(name.rsplit('.shared_experts.',1)[0])
                if getattr(parent,'hash',None) is not False or parent.gate.tid2eid is not None:continue
                kind='nonhash'
        else:continue
        w=getattr(m,'weight',None)
        if role=='mlp':w=None
        facts.append(dict(site=name,layer=idx,component=role,kind=kind,cls=type(m).__name__,
              module=type(m).__module__,quant=type(getattr(m,'quant_method',None)).__name__,
              dtype=str(w.dtype).split('.')[-1] if w is not None else None,
              format=int(torch_npu.get_npu_format(w)) if w is not None else None,
              shape=list(w.shape) if w is not None else None))
    import vllm_ascend.sample.sampler as sample
    for key,cls,fn,dtype in [('sampler','random_sample',sample.random_sample,'float32'),
        ('group','tp.all_reduce',get_tp_group().all_reduce,'bfloat16')]:
        require(callable(fn),'OP_MISSING')
        facts.append(dict(site='@'+cls,component=key,kind='global',layer=-1,cls=cls,module=fn.__module__,
                          dtype=dtype,format=None,quant='NoneType'))
    return facts

class Trial:
    def __init__(self,worker,case,site,geometry,session):
        self.name=case['variant']
        self.kind=case['adapter']
        self.i=case['row']
        self.site=site
        self.session=session
        self.g=geometry
        self.adapter=More()
        a=self.adapter
        a.model_runner=worker.model_runner
        a.rank=worker.rank
        a.world=len(geometry['tp'])
        a.authorized=True
        a.resolved=site
    def run(self,op):
        a=self.adapter
        if self.kind=='step':
            if op=='inject':
                self.step=Step(a.model_runner,{'vocab_shards':{self.site:self.g['vocab']}})
                self.step.arm(self.name,self.site+('.weight' if self.i in (12,19) else ''))
                return {}
            return self.step.close()
        ext='projection_probe.py' if self.kind=='projection' else 'more_probe.py'
        pin=hashlib.sha256(Path(__file__).with_name(ext).read_bytes()).hexdigest()
        args=op,self.session,pin
        out=a.projection23(*args) if self.kind=='projection' else a.more14(self.i,op,pin,self.session)
        require('error' not in out,str(out))
        return out

class Extension:
    @torch.inference_mode()
    def incremental17(self,d):
        r=dict(rank=int(self.rank),pid=os.getpid(),op=d['op'],session=d['session'])
        try:
            require(__debug__ and os.getenv('DCAT_INCREMENT')=='development','DEDICATED_REQUIRED')
            import trial_worker,trial_worker41
            m=d['model']
            runner=self.model_runner
            family,g=(trial_worker if m=='v4' else trial_worker41).inspect_shards(runner,r['rank'])
            require(family==m and runner.vllm_config.scheduler_config.max_num_seqs==1,'CONFIG')
            cases,pin=plan(m)
            require(pin==d['sha'],'PLAN_DRIFT')
            case,=[c for c in cases if c['row']==d['row']]
            op=d['op']
            if not hasattr(self,'_inc17_boot'):self._inc17_boot=secrets.token_hex(16)
            r.update(boot=self._inc17_boot,geometry=g)
            if op!='identity':require(d['boots'][r['rank']]==r['boot'],'BOOT_DRIFT')
            live=getattr(self,'_inc17_trial',None)
            if op in ('identity','verify','arm'):
                require(live is None,'BUSY')
                target=resolve(case,discover(runner))
                r.update(target=target)
                if op!='identity':require(target==d['targets'][r['rank']],'SITE_DRIFT')
                if op=='arm':
                    trial=Trial(self,case,target['site'],g,d['session'])
                    self._inc17_trial=trial
                    trial.run('inject')
            else:
                require(live and live.session==d['session'] and live.i==d['row'],'OWNER')
                if op=='disarm':
                    require(not hasattr(live,'proof'),'ORDER')
                    live.proof=live.run('close')
                    r['counts']=live.proof
                elif op=='clean':
                    require(live.proof['restored'],'RESTORE')
                    if live.kind!='step':require(live.run('audit')['idle'],'AUDIT')
                    torch.npu.synchronize()
                    del self._inc17_trial
                else:raise ValueError('OP')
            r.update(ok=True,idle=not hasattr(self,'_inc17_trial'))
        except Exception as exc:r.update(ok=False,**first_failure(exc))
        return r
