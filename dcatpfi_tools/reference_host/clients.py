"""Host-only bounded facades over the installed lifecycle. No Worker patches."""
from contextlib import contextmanager
from copy import deepcopy
import json,math
from .control import ControlState,EvidenceRequests,COUNTERS
from .evidence import EvidenceStore,rotate
from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient,released_resources
from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
from demoncat.runtime.vllm_ascend.worker_extension.host import WorkerFaultClient
from demoncat.runtime.vllm_ascend.worker_extension.serving_context import require


def byte_size(value):
    return sum(len(s.encode('utf8')) for s in json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':')).iterencode(value))


class DiskReceiptClient(WorkerFaultClient):
    """Accept original RPC first, then retain only its disk-backed control proof."""
    def _record(self,action,reply):
        sink=getattr(self,'evidence_sink',None)
        return super()._record(action,sink(action,reply) if sink else reply)


class ReferenceMixin:
    def __init__(self,*args,evidence_root,segment_bytes=1024*1024,keep_sessions=20,archive_bytes=5*1024**3,**kwargs):
        self.evidence_root=evidence_root;self.segment_bytes=segment_bytes
        self.keep_sessions=keep_sessions;self.archive_bytes=archive_bytes;self.control=None
        super().__init__(*args,**kwargs)
    def _receipts(self):
        # These clients have not sent a prepare/action yet; identity and host
        # selection are copied, not the acquired lease or Runtime state.
        self.clients=[DiskReceiptClient(c.host,self.config,_group_identity=self.identity,receipt_mode='latest') for c in self.clients]
        for rank,client in enumerate(self.clients):
            client.evidence_sink=lambda action,reply,r=rank:self._receipt(r,action,reply)
    def attach(self):
        result=super().attach();self._receipts();self._new_store();return result
    def _new_store(self):
        if self.control is not None and self.control.store.metadata['active']:
            raise ValueError('REFERENCE_PREVIOUS_ARCHIVE_NOT_CLOSED')
        self.control=ControlState(EvidenceStore(self.evidence_root,owner=self.identity.owner,
            mechanism=self.config.mechanism,rank_count=len(self.members),segment_bytes=self.segment_bytes))
        self.requests=EvidenceRequests(self.control)
    def _renew_restored_cycle(self):
        super()._renew_restored_cycle();self._receipts();self._new_store()
    def _renew_rolled_back_prepare(self):
        super()._renew_rolled_back_prepare();self._receipts()
    def _receipt(self,rank,action,reply):
        if self.control is None:return reply
        if rank not in self.control.ranks:raise ValueError('REFERENCE_RECEIPT_RANK_UNPROVEN')
        ref=self.control.store.append(rank,dict(action=action,response=reply))
        state=reply.get('provider_state')
        if not isinstance(state,dict):
            # Detach carries nested restoration receipts. Acceptance already
            # validated them; full originals stay on disk, not in _history.
            return dict({k:deepcopy(v) for k,v in reply.items() if k not in ('recoveries','census_recoveries')},evidence_ref=ref)
        failure=state.get('model_failure') or {}
        if failure.get('failure'):self.control.failure('UNCLASSIFIED',str(failure['failure']))
        # Keep exactly the fields used by the existing host recovery gates.
        fields=('owner','generation','registered','enabled','leases','owned_hooks','inflight',
                'replay_pending','recovery','coverage','model_failure','worker_boundary','affected_request_ids')
        projection={key:deepcopy(state[key]) for key in fields if key in state}
        result={key:deepcopy(value) for key,value in reply.items() if key not in ('provider_state','provider')}
        result['provider_state']=projection;result['evidence_ref']=ref
        self._observe_snapshot(rank,action,reply,ref)
        return result
    def _observe_snapshot(self,rank,action,reply,ref):pass
    def status(self):
        if self.control is None:return dict(enabled=False,control_state='NOT_ATTACHED')
        env=getattr(self,'_environment_admission',None) or {}
        if self.model_failure:
            classifications=[r.get('classification') for r in self.model_failure.get('ranks',[])]
            level='C' if self.model_failure.get('recovery_required') else ('B' if 'B' in classifications or self.model_failure.get('classification')=='B' else 'A')
            self.control.failure(level,self.model_failure.get('error','MODEL_FAILURE'))
        result=self.control.view(enabled=self.enabled,mode='PRODUCT_REGISTERED' if self.registration else 'PRODUCT_ACCEPTANCE_ONLY',
            environment_status=env.get('environment_status','UNKNOWN'),qualified=bool(self.registration and env.get('qualification_granted')),
            recovery=self.recovery,model_failure=self.model_failure)
        if getattr(self,'worker_stop',None) is not None:result['worker_stop']=deepcopy(self.worker_stop)
        return result
    def detach(self):
        result=super().detach()
        if not getattr(self,'_settling_model_failure',False):self._finish_archive()
        return dict(result,evidence_archive=self.control.archive if self.control else None)
    def _finish_archive(self):
        if self.control is not None and self.control.store.metadata['active']:
            require(not self.bound and not self.enabled and self.recovery and self.recovery.get('restored')is True,
                    'REFERENCE_ARCHIVE_RECOVERY_REQUIRED')
            if self.model_failure:
                for rank in self.control.ranks:
                    self.control.store.append(rank,dict(host_failure_settlement=deepcopy(self.model_failure)))
            receipt=self.status();receipt['rank_recovery']=[dict(row,resources_zero=self.recovery.get('resources_zero'),
                canary_exact=self.recovery.get('canary_exact')) for row in self.control.recovery_rows()]
            self.control.archive=self.control.store.close(receipt)
            rotate(self.evidence_root,keep_sessions=self.keep_sessions,max_bytes=self.archive_bytes)


class ReferenceProductClient(ReferenceMixin,ProductClient):
    def _collect_status(self):
        super()._collect_status()
        # All ranks returned a valid empty cursor. This is positive no-write
        # evidence, unlike a missing/unreachable rank. clean must also work
        # immediately after enable, before the first user request.
        if self.cursor==0:self.control.known_empty(self.control.ranks)
    def poll(self):
        with self._lock:
            if self.enabled and self.model_failure is None:
                try:self._collect_status()
                except Exception as error:
                    self._quarantine(error,'reference_incremental_status');self.control.unknown(self.control.ranks,error);raise
            return self.status()
    @contextmanager
    def request(self):
        # B8 callers invoke poll once after the concurrent request group drains.
        with super().request():yield
        if self.config.mechanism!='quant.batch_shared_scale':self.poll()


class SnapshotLimit(RuntimeError):pass


class ReferencePersistentClient(ReferenceMixin,PersistentProductClient):
    def __init__(self,*args,snapshot_limit=16*1024*1024,**kwargs):
        if type(snapshot_limit)is not int or snapshot_limit<1024:raise ValueError('SNAPSHOT_LIMIT_INVALID')
        self.snapshot_limit=snapshot_limit;self.snapshot_bytes={};self.snapshot_baseline={};self.max_growth={};self.request_count=0
        super().__init__(*args,**kwargs)
    def _new_store(self):
        super()._new_store();self.snapshot_bytes={};self.snapshot_baseline={};self.max_growth={};self.request_count=0;self.worker_request_counts={}
    def _observe_snapshot(self,rank,action,reply,ref):
        if action not in ('query','disable'):return
        size=byte_size(reply);old=self.snapshot_bytes.get(rank)
        actual_count=reply.get('provider_state',{}).get('injected_request_count')
        if type(actual_count)is int and actual_count>=0:self.worker_request_counts[rank]=actual_count
        self.snapshot_bytes[rank]=size
        if rank not in self.snapshot_baseline:self.snapshot_baseline[rank]=dict(bytes=size,requests=self.request_count)
        # disable adds restoration evidence; it is not another user request.
        if action=='query' and old is not None:self.max_growth[rank]=max(self.max_growth.get(rank,0),max(0,size-old))
        coverage=reply.get('provider_state',{}).get('coverage')
        if coverage is None:
            events=reply.get('provider_state',{}).get('events')
            if isinstance(events,list) and all(isinstance(e,dict) and all(type(e.get(k))is int for k in COUNTERS) for e in events):
                coverage={k:sum(e[k] for e in events) for k in COUNTERS}
        if isinstance(coverage,dict) and all(type(coverage.get(k))is int and coverage[k]>=0 for k in COUNTERS):
            with self.control.lock:
                row=self.control.ranks[rank];row['known']=True;row['counters']={k:coverage[k] for k in COUNTERS}
                row['bytes_restored']=reply.get('provider_state',{}).get('recovery',{}).get('bytes_restored') is True
    def snapshot_budget(self):
        rows=[]
        for rank in range(len(self.members)):
            size=self.snapshot_bytes.get(rank);base=self.snapshot_baseline.get(rank);growth=self.max_growth.get(rank,0)
            rows.append(dict(rank=rank,bytes=size,base=base,max_observed_growth_bytes=growth,
                estimated_additional_requests=(max(0,math.floor((self.snapshot_limit-size)/growth)) if growth and size is not None else None),
                recommended_additional_requests_before_clean=(max(0,math.floor((.7*self.snapshot_limit-size)/(growth*1.25))) if growth and size is not None else None)))
        largest=max(self.snapshot_bytes.values(),default=0)
        return dict(limit_bytes=self.snapshot_limit,warning_fraction=.7,warning=largest>=.7*self.snapshot_limit,
            exceeded=largest>=self.snapshot_limit,ranks=rows,action='clean then inject again',
            limitation='Worker-to-host temporary full snapshot grows with requests; cursor pagination is planned for v1.1')
    def status(self):
        result=super().status();result['persistent_snapshot']=self.snapshot_budget()
        result['request_count_basis']='HOST_SERIAL_COMPLETED_WHILE_ENABLED'
        result['injected_requests']=self.control.injected if self.control else 0
        return result
    def query_view(self):
        result=self.status()
        if result['persistent_snapshot']['exceeded']:raise SnapshotLimit('PERSISTENT_SNAPSHOT_LIMIT_EXCEEDED: clean then inject again; clean does not query')
        return result
    def poll(self):
        # The existing failure correlation and settlement run unchanged on the
        # disk-projected response. This is a common idle control boundary.
        result=PersistentProductClient.status(self)
        if self.enabled and (result.get('model_failure') or {}).get('recovery_required') and not result.get('ranks'):
            self.control.unknown(self.control.ranks,result['model_failure'].get('error','PERSISTENT_RANK_STATE_UNPROVEN'))
        if not self.bound and self.recovery and self.recovery.get('restored') and not (self.model_failure or {}).get('recovery_required'):
            self._finish_archive()
        return self.status()
    def enable(self,scope=None):
        super().enable(scope);self.poll();return self.status()
    @contextmanager
    def request(self,request):
        self.poll()
        active=self.enabled
        before={r:row['counters']['consumed'] for r,row in self.control.ranks.items() if row['known']}
        response_note={}
        self._current_response_request_id=None
        with super().request(request):yield response_note
        request_id=response_note.get('request_id')
        if isinstance(request_id,str) and request_id:self._current_response_request_id=request_id
        if active:
            self.request_count+=1;self.control.completed=self.request_count
            self.poll()
            with self.control.lock:
                if (len(before)==len(self.members) and all(row['known'] for row in self.control.ranks.values())
                    and any(row['counters']['consumed']>before[r] for r,row in self.control.ranks.items())):
                    self.control.injected+=1
                self.control.recent.append(dict(request_number=self.request_count,snapshot_bytes=dict(self.snapshot_bytes)))
    def disable(self):
        """No query precondition. The original restore sequence and gates remain."""
        with self._lock:
            if self._enable_failure_pending:
                self._rollback_enable();return self.status()
            require(not (self.model_failure or {}).get('recovery_required'),'PRODUCT_RECOVERY_REQUIRED_SERVICE_RESTART')
            require(self.bound,'PRODUCT_NEW_ATTACHMENT_REQUIRED')
            self._pause()
            stopped=self._all('disable');self.enabled=False
            states=[r['response']['provider_state'] for r in stopped]
            require(all(s.get('recovery',{}).get('bytes_restored') is True for s in states),'EXTERNAL_V2_BYTES_NOT_RESTORED')
            self.cleanup_evidence=dict(disable=stopped,unregister=self._all('unregister'),detach=self._all('detach'))
            self._finish_recovery()
            same=self.recovery['canary_exact'];zero=self.recovery['resources_zero']
            require(self.recovery['restored'],'PRODUCT_RECOVERY_NOT_PROVEN')
            from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import AUTO
            if not self._settling_model_failure:
                # A fault can arrive after the last poll. Classify the actual
                # disable replies against the just-completed recovery proof,
                # without querying or replaying restoration.
                from demoncat.runtime.vllm_ascend.worker_extension.persistent_failure import observed_states
                snapshots=observed_states(stopped,self.members)
                if any(s['failure'] for s in snapshots):
                    from fault_injection.failure_boundary import BoundaryState,settle_group
                    boundaries=[]
                    for s in snapshots:
                        boundary=BoundaryState(s['owner'],s['generation'],s['rank'],writes_accounted=s['writes_accounted'])
                        boundary.writes=deepcopy(s['writes']);boundary.first_failure=deepcopy(s['failure']);boundary.classification=s['classification'];boundaries.append(boundary)
                    def proof(unused):return [dict(rank=s['rank'],owner=s['owner'],generation=s['generation'],drained=True,
                        bytes_restored=True,resources_zero=zero,canary_exact=same) for s in snapshots]
                    from demoncat.runtime.vllm_ascend.worker_extension.persistent_failure import settle_measured
                    classify=settle_group if self.recovery_protocol==AUTO else settle_measured
                    settled=classify(boundaries,proof,expected_identities=self._failure_identities)
                    self.model_failure=dict(item_status='FAILED',ranks=settled,recovery_required=any(s['classification']=='C' for s in settled))
            return self.status()
