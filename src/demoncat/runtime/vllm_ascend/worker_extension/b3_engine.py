"""B.3 actual-rank page barrier using the existing source-pinned page protocol."""
import os
from functools import wraps


def install():
    if os.environ.get('DCAT_B3_KV_ENGINE')!='1':return
    from vllm.v1.engine.core import EngineCore
    from .persistent_kv_release import KVReleaseBarrier
    original=EngineCore.step
    if getattr(original,'_b3_engine_barrier',False):return

    class Barrier(KVReleaseBarrier):
        def before_execute(self,output):
            self.step_counts=dict(output.num_scheduled_tokens)
            return super().before_execute(output)
        def _rpc(self,action,ticket,pages):
            self.sequence+=1
            payload=dict(sequence=self.sequence,request_id=ticket['request_id'],request_generation=ticket['generation'],
                         pages=pages,world_size=self.world_size,
                         request_status=getattr(getattr(ticket['request'],'status',None),'name',None))
            rows=self.notify(action,payload)
            if len(rows)!=len(self.members) or sorted(r.get('rank',-1) for r in rows)!=sorted(self.members):
                raise RuntimeError('B3_KV_ACTUAL_RANK_ACK_REQUIRED')
            if any(r.get('sequence')!=self.sequence or r.get('request_generation')!=ticket['generation'] or
                   r.get('request_id')!=ticket['request_id'] or r.get('acknowledged') is not True for r in rows):
                raise RuntimeError('B3_KV_STALE_OR_REFUSED_ACK')
            if action=='before_free' and any(r.get('device_readers_complete') is not True or
                    r.get('bytes_restored') is not True or r.get('request_leases')!=0 for r in rows):
                raise RuntimeError('B3_KV_RELEASE_RESTORE_NOT_PROVEN')
            # Bound host memory; full acceptance evidence is collected by its
            # queue at each item rather than retaining every lifetime page ack.
            self.events[:]=[dict(action=action,**payload,ranks=rows)]

    @wraps(original)
    def step(engine,*args,**kwargs):
        if not hasattr(engine,'_b3_engine_barrier'):
            identities=engine.model_executor.collective_rpc('demoncat_b3',args=('group',{}))
            if not identities or any(r.get('ok') is not True for r in identities):raise RuntimeError('B3_GROUP_BOOTSTRAP_FAILED')
            members=tuple(identities[0]['value']['members'])
            if sorted(r['rank'] for r in identities)!=sorted(members) or any(tuple(r['value']['members'])!=members for r in identities):
                raise RuntimeError('B3_ENGINE_TP_GROUP_MISMATCH')
            contract_mode=os.environ.get('DCAT_V11_CONTRACT_AUTHORITY')=='dedicated-contract-candidate'
            if len(members)!=2 and not contract_mode:
                engine._b3_engine_barrier=False
                return original(engine,*args,**kwargs)
            from .b3_kv_framework import full_attention_group,verify_sources
            gid,layers,allocation_size=full_attention_group(engine.scheduler.kv_cache_config.kv_cache_groups)
            def notify(action,payload):
                if action=='after_free':
                    return engine.model_executor.collective_rpc('demoncat_v11_kv_release',timeout=120,
                        args=(action,barrier.packet(action,payload)))
                count=barrier.step_counts[payload['request_id']] if action=='before_execute' else 0
                request=engine.scheduler.requests.get(payload['request_id'])
                end=request.num_computed_tokens if request is not None else 0
                enriched=dict(payload,full_attention_layers=layers,group_id=gid,allocation_block_size=allocation_size,
                              token_start=end-count,token_count=count)
                if contract_mode:
                    return engine.model_executor.collective_rpc('demoncat_v11_kv_release',timeout=120,
                        args=(action,barrier.packet(action,enriched)))
                return engine.model_executor.collective_rpc('demoncat_b3_page',timeout=120,args=(action,enriched))
            barrier_class=Barrier
            if contract_mode:
                from .v11_kv_release import ContractBarrier
                barrier_class=ContractBarrier
            source_options={} if contract_mode else dict(source_check=verify_sources)
            barrier=barrier_class(engine,notify=notify,world_size=len(members),group_ids=(gid,),**source_options)
            barrier.members=members;barrier.install();engine._b3_engine_barrier=barrier
        return original(engine,*args,**kwargs)
    step._b3_engine_barrier=True
    EngineCore.step=step
