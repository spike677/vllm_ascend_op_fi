"""Trusted, phased measurement. Fault lifecycle belongs exclusively to dcat."""
import hashlib
import threading
from .questions import manifest
from ._vendor.effect_raw import canonical
from ._vendor.effect_raw_questions import answer_review
from ._vendor.effect_raw_report import assemble
from ._vendor.effect_offline_summary import summarize


class MeasurementFailure(RuntimeError):
    def __init__(self, report):
        self.report=report
        super().__init__('EFFECT_MEASUREMENT_FAILED')


def observed_logical_request(workers, prompt):
    """Join to actual processed inputs, including image content identities.

    Equal text with multiple images is ambiguous and is rejected. The current
    deployment uses one pinned image; never fabricate an empty image identity.
    """
    if sorted(w.get('rank') for w in workers)!=[0,1]:
        raise ValueError('EFFECT_API_PROMPT_TWO_RANKS_REQUIRED')
    selected=[]
    for worker in workers:
        matches=[(key,value) for key,value in worker.get('references',{}).items()
                 if value.get('prompt_token_ids')==prompt]
        if len(matches)!=1:raise ValueError('EFFECT_API_PROMPT_IMAGE_JOIN_AMBIGUOUS')
        key,value=matches[0]
        expected=hashlib.sha256(canonical(dict(prompt=prompt,images=value['image_identifiers']))).hexdigest()
        if key!=expected:raise ValueError('EFFECT_API_PROMPT_IMAGE_SHA_MISMATCH')
        selected.append(key)
    if len(set(selected))!=1:raise ValueError('EFFECT_API_PROMPT_IMAGE_RANK_MISMATCH')
    return selected[0]


class MeasurementSession:
    """Deployment callbacks only; no enable/disable/detach/permit operations.

    exclusive() drains and excludes ordinary traffic during each command.
    Between commands observers are suspended; deployment keeps the demo service
    reserved and calls abort() on shutdown/disconnect expiry to release memory.
    """
    def __init__(self, *, clients, rpc, send, exclusive, authorize_operator,
                 implementation_sha256, operator, expected_ranks=(0,1),expected_mode='PRODUCT_REGISTERED'):
        self.clients=dict(clients)
        self.rpc,self.send,self.exclusive=rpc,send,exclusive
        self.authorize_operator,self.operator=authorize_operator,operator
        self.implementation=implementation_sha256
        self.ranks=list(expected_ranks)
        if expected_mode not in ('PRODUCT_REGISTERED','PRODUCT_ACCEPTANCE_ONLY'):raise ValueError('EFFECT_DEPLOYMENT_MODE_REQUIRED')
        self.expected_mode=expected_mode
        if self.ranks!=[0,1] or any(not callable(f) for f in (rpc,send,exclusive,authorize_operator)):
            raise ValueError('EFFECT_TRUSTED_TP2_DEPLOYMENT_REQUIRED')
        self.lock=threading.Lock()
        self.pending=None

    def command(self, action, mechanism, *, principal, suite='validation4'):
        if self.authorize_operator(principal,'optional_effect_measurement') is not True:
            raise PermissionError('EFFECT_TRUSTED_DEPLOYMENT_OPERATOR_REQUIRED')
        if action not in ('baseline','measure','report'):
            raise ValueError('EFFECT_ACTION_INVALID')
        questions=manifest(suite,mechanism)
        if mechanism not in self.clients:raise ValueError('EFFECT_MECHANISM_NOT_CONFIGURED')
        if not self.lock.acquire(blocking=False):raise ValueError('EFFECT_MEASUREMENT_ALREADY_ACTIVE')
        try:
            with self.exclusive():
                return self._command(action,self.clients[mechanism],mechanism,questions)
        finally:self.lock.release()

    def _rpc(self,trace,action,options=None):
        rows=self.rpc(operator=self.operator,owner=trace['owner'],action=action,options=options or {})
        trace['calls'].append(dict(action=action,rows=rows))
        if type(rows) is not list or any(type(r) is not dict or r.get('ok') is not True for r in rows):
            raise ValueError('EFFECT_ALL_RANK_RPC_FAILED')
        values=[r['result'] for r in rows]
        if sorted(r.get('rank') for r in values)!=self.ranks or any(r.get('owner')!=trace['owner'] for r in values):
            raise ValueError('EFFECT_RPC_RANK_OWNER_MISMATCH')
        if any(r.get('status')=='MEASUREMENT_FAILED' for r in values):
            raise ValueError('EFFECT_ALL_RANK_MEASUREMENT_FAILED')
        return sorted(values,key=lambda r:r['rank'])

    def _phase(self,trace,client,name):
        self._rpc(trace,'begin',dict(phase=name,teacher_forcing=name=='fault_tf'))
        # NLL/PPL and nonfinite evidence come from full Worker logits. API
        # logprobs are unused and NaN there makes an otherwise completed
        # inference response impossible to serialize as JSON.
        sampling=dict(temperature=0,seed=42,max_tokens=4,logprobs=None)
        replies=[self.send(client,q,dict(sampling)) for q in trace['questions']['questions']]
        trace['replies'][name]=replies
        rows=self._rpc(trace,'end')
        if any(r.get('phase',{}).get('observation_errors') for r in rows):raise ValueError('EFFECT_OBSERVATION_ERRORS')
        trace['phases'][name]=rows

    def _close(self,trace):
        for action in ('suspend','close'):
            try:
                rows=self._rpc(trace,action)
                if action=='close':
                    if any((w.get('cleanup_complete') is not True and w.get('status')!='MEASUREMENT_ABSENT')
                           or w.get('retained_tensor_bytes')!=0 for w in rows):
                        raise ValueError('EFFECT_OBSERVER_CLEANUP_UNPROVEN')
                    trace['workers']=rows
            except Exception as error:
                trace['cleanup'].append(dict(step='observer_'+action,type=type(error).__name__,reason=str(error)))
        if trace['cleanup']:return False
        self.pending=None
        return True

    def abort(self, *, principal):
        """Trusted service shutdown/expiry cleanup, never fault lifecycle cleanup."""
        if self.authorize_operator(principal,'optional_effect_measurement') is not True:raise PermissionError('EFFECT_TRUSTED_DEPLOYMENT_OPERATOR_REQUIRED')
        with self.lock, self.exclusive():
            if self.pending is None:return dict(status='MEASUREMENT_ABSENT')
            trace=self.pending
            # Retry failed observer removal, retaining the first failure record.
            trace['previous_cleanup']=trace.get('previous_cleanup',[])+trace['cleanup']
            trace['cleanup']=[]
            if not self._close(trace):raise MeasurementFailure(trace)
            return dict(status='MEASUREMENT_CLOSED',qualification_granted=False)

    def _command(self,action,client,mechanism,questions):
        if action=='baseline':
            if self.pending is not None:raise ValueError('EFFECT_PREVIOUS_MEASUREMENT_NOT_CLOSED')
            trace=dict(mechanism=mechanism,owner=client.identity.owner,questions=questions,calls=[],
                       replies={},phases={},cleanup=[],qualification_granted=False,stage='NEW')
            self.pending=trace
        else:
            trace=self.pending
            if trace is None:raise ValueError('EFFECT_BASELINE_REQUIRED')
            if (trace['mechanism']!=mechanism or trace['owner']!=client.identity.owner or trace['questions']!=questions):
                raise ValueError('EFFECT_SESSION_OWNER_OR_SUITE_CHANGED')
            if trace['stage']!=('BASELINE_COMPLETE' if action=='measure' else 'FAULT_COMPLETE'):
                raise ValueError('EFFECT_PHASE_ORDER_INVALID')
        try:
            caps=client.capabilities()
            if (len(caps)!=len(self.ranks) or any(r.get('mode')!=self.expected_mode
                    or r.get('product_qualified') is not (self.expected_mode=='PRODUCT_REGISTERED') or r.get('mechanism')!=mechanism for r in caps)
                    or len({r.get('registration_sha256') for r in caps})!=1):
                raise ValueError('EFFECT_FORMAL_REGISTERED_COMBINATION_REQUIRED')
            if 'product_capabilities' in trace and trace['product_capabilities']!=caps:
                raise ValueError('EFFECT_PRODUCT_IDENTITY_CHANGED')
            trace['product_capabilities']=caps
            status=client.status()
            trace.setdefault('product_status',[]).append(dict(action=action,status=status))
            if type(status.get('enabled')) is not bool or status['enabled']!=(action=='measure'):
                raise ValueError('EFFECT_DCAT_ENABLE_OR_CLEAN_REQUIRED')
            if action=='baseline':
                self._rpc(trace,'install')
                self._phase(trace,client,'baseline');self._phase(trace,client,'repeat1')
                self._exact_restored(trace,'repeat1')
                trace['stage']='BASELINE_COMPLETE'
            elif action=='measure':
                self._phase(trace,client,'fault');self._phase(trace,client,'fault_tf')
                trace['stage']='FAULT_COMPLETE'
            else:
                self._phase(trace,client,'off');self._phase(trace,client,'health')
                self._exact_restored(trace,'off');self._exact_restored(trace,'health')
                if not self._close(trace):raise ValueError('EFFECT_OBSERVER_CLEANUP_UNPROVEN')
                return self._assemble(trace)
            self._rpc(trace,'suspend')
            return dict(schema='dcat.optional_effect.stage.v1',status=trace['stage'],mechanism=mechanism,
                        owner=trace['owner'],suite=questions['measurement_suite'],qualification_granted=False,
                        fault_control='EXTERNAL_DCAT_ONLY')
        except Exception as error:
            trace.setdefault('first_failure',dict(type=type(error).__name__,reason=str(error)))
            trace['stage']='MEASUREMENT_FAILED'
            self._close(trace)
            trace.update(status='MEASUREMENT_FAILED',fault_control='EXTERNAL_DCAT_ONLY',
                         fault_cleanup_instruction='Use dcat clean; this tool never changes fault ownership or lifecycle')
            raise MeasurementFailure(trace) from error

    def _assemble(self,trace):
        answers=[]
        for q,a,b in zip(trace['questions']['questions'],trace['replies']['baseline'],trace['replies']['fault']):
            prompt=a.get('prompt_token_ids')
            if not prompt or prompt!=b.get('prompt_token_ids'):raise ValueError('EFFECT_API_PROMPT_TOKEN_JOIN_REQUIRED')
            logical=observed_logical_request(trace['workers'],prompt)
            answers.append(dict(question_id=q['id'],logical_request=logical,base_text=a['text'],fault_text=b['text'],
                                answer_review=answer_review(b['text'],q['expected_answer'],b.get('finish_reason'))))
        record=assemble(mechanism=trace['mechanism'],owner=trace['owner'],implementation_sha256=self.implementation,
                        deployment_sha256=trace['product_capabilities'][0]['registration_sha256'],
                        workers=trace['workers'],question_manifest=trace['questions'],answers=answers)
        return dict(schema='dcat.optional_effect.result.v1',status='MEASURED',record=record,
                    summary=summarize(record),control_evidence=trace,qualification_granted=False)

    @staticmethod
    def _exact_restored(trace,phase):
        def fingerprints(name):
            values={}
            for worker in trace['phases'][name]:
                data=worker['phase']
                values[worker['rank']]=dict(hidden=data['hidden'],
                    logits={(r['logical_request'],r['position']):r.get('sha256') or r['statistics']['fault_sha256'] for r in data['logits']})
            return values
        if fingerprints('baseline')!=fingerprints(phase):raise ValueError('EFFECT_BASELINE_OR_RESTORATION_NOT_BITWISE:'+phase)
