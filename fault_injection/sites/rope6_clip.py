"""Real fused mRoPE cache-read clipping above the explicit 4096 boundary.

Qwen's actual config uses default frequencies, not historical linear scaling.
This named variant reproduces a truncated lookup table; no shared cache edits.
"""
import json,os
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes
from .rope22 import Rope22Site
from .mla28 import require,fingerprint


def clipped_positions(positions,threshold=4096):
    require(type(threshold) is int and threshold==4096,'ROW6_ONLY_REVIEWED_4096_THRESHOLD')
    require(positions.dtype in (torch.int32,torch.int64) and positions.ndim==2
            and positions.shape[0]==3 and bool((positions>=0).all()),'ROW6_REAL_MROPE_POSITIONS_REQUIRED')
    return positions.clamp(max=threshold-1)


class ClipMode(TorchDispatchMode):
    def __init__(self,site):super().__init__();self.site=site
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};site=self.site
        if func._schema.name!='vllm::triton_split_qkv_rmsnorm_mrope':return func(*args,**kwargs)
        require(len(site.parents)==1,'ROW6_FUSED_PARENT_UNPROVEN')
        name,module,positions=site.parents[0]
        values={a.name:(args[i] if i<len(args) else kwargs.get(a.name)) for i,a in enumerate(func._schema.arguments)}
        cos=values['cos_sin'];cache=module.rotary_emb.cos_sin_cache
        calls=site.forward_calls[-1];calls[name]=calls.get(name,0)+1
        with _disable_current_modes():
            selected=clipped_positions(positions);mask=positions>=4096
            expected=cache[positions].to(cos)
            require(torch.equal(expected,cos),'ROW6_ACTUAL_CACHE_LOOKUP_UNPROVEN')
            wrong=cache[selected].to(cos)
            require(torch.equal(wrong[~mask],cos[~mask]),'ROW6_WITHIN_THRESHOLD_CHANGED')
            eligible=bool(mask.any())
            event=dict(site=name,request_ids=list(site.runner.input_batch.req_ids),eligible=eligible,
                reason=None if eligible else 'POSITIONS_WITHIN_4096_UNCHANGED',applied=False,changed=0,
                changed_elements=0,consumed=False,restored=False,failed=False,threshold=4096,
                min_position=int(positions.min()),max_position=int(positions.max()),
                selected_position_count=int(mask.sum()),within_threshold_exact=True,
                original_positions_sha256=fingerprint(positions))
            site.events.append(event)
            token=None
            if site.fault and eligible:
                token=site.region_leases.acquire(cos);changed=int((cos!=wrong).sum())
                event.update(before_sha256=fingerprint(cos),changed=int(changed>0),changed_elements=changed,
                    rotary_rows_changed=int((cos!=wrong).reshape(-1,cos.shape[-1]).any(-1).sum()))
                site.region_leases.write(token,wrong);event['applied']=True
        result=func(*args,**kwargs)
        with _disable_current_modes():
            if token is not None:
                site.region_leases.consumed(token);event['consumed']=True
                site.region_leases.restore(token)
                event.update(restored=True,restored_sha256=fingerprint(cos),consumer_operator=func._schema.name)
                require(event['before_sha256']==event['restored_sha256'],'ROW6_REGION_RESTORE_FAILED')
            require(event['original_positions_sha256']==fingerprint(positions),'ROW6_POSITIONS_MUTATED')
            event.update(q_output_sha256=fingerprint(result[0]),k_output_sha256=fingerprint(result[1]))
        return result


class Rope6ClipSite(Rope22Site):
    def __init__(self,model,runner,*,fault,region_leases,threshold=4096):
        require(type(threshold) is int and threshold==4096,'ROW6_ONLY_REVIEWED_4096_THRESHOLD')
        super().__init__(model,runner,fault=fault,region_leases=region_leases)
        self.mode=ClipMode(self)

    def finish_forward(self):
        require(not self.active and not self.parents and not self.pending,'ROW6_FORWARD_NOT_RESTORED')

    def close(self):
        super().close()
        if self.fault and os.environ.get('BLUE_ROW6_EVIDENCE'):
            with (Path(os.environ['BLUE_ROW6_EVIDENCE'])/f'row6-rank{torch.distributed.get_rank()}.jsonl').open('a') as f:
                f.write(json.dumps(dict(events=self.events,forward_calls=self.forward_calls,resources_zero=True))+'\n')
