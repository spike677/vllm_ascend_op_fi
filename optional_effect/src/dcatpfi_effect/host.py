"""Deployment-owned measurement service; the CLI cannot create this authority."""
import hashlib
import threading
from .questions import manifest
from ._vendor.effect_raw import canonical
from ._vendor.effect_raw_questions import answer_review
from ._vendor.effect_raw_report import assemble
from ._vendor.effect_offline_summary import summarize


class MeasurementFailure(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__('EFFECT_MEASUREMENT_FAILED')


class MeasurementSession:
    """Callbacks come from trusted deployment initialization, never JSON.

    exclusive() must block ordinary traffic and drain existing requests until
    its context exits. send(client, question, sampling) sends one real request
    through client.request() and returns the real completion choice, including
    prompt_token_ids. rpc broadcasts the optional Worker method to every rank.
    """
    def __init__(self, *, clients, rpc, send, exclusive, authorize_operator,
                 implementation_sha256, operator, expected_ranks=(0,1)):
        self.clients = dict(clients)
        self.rpc, self.send, self.exclusive = rpc, send, exclusive
        self.authorize_operator, self.operator = authorize_operator, operator
        self.implementation = implementation_sha256
        self.ranks = list(expected_ranks)
        if self.ranks != [0,1] or any(not callable(f) for f in (rpc,send,exclusive,authorize_operator)):
            raise ValueError('EFFECT_TRUSTED_TP2_DEPLOYMENT_REQUIRED')
        self.lock = threading.Lock()

    def run(self, mechanism, *, principal, suite='validation4'):
        if self.authorize_operator(principal, 'optional_effect_measurement') is not True:
            raise PermissionError('EFFECT_TRUSTED_DEPLOYMENT_OPERATOR_REQUIRED')
        questions = manifest(suite)
        if mechanism not in self.clients:
            raise ValueError('EFFECT_MECHANISM_NOT_CONFIGURED')
        if not self.lock.acquire(blocking=False):
            raise ValueError('EFFECT_MEASUREMENT_ALREADY_ACTIVE')
        try:
            with self.exclusive():
                return self._run(self.clients[mechanism], mechanism, questions)
        finally:
            self.lock.release()

    def _run(self, client, mechanism, questions):
        if getattr(client, 'bound', False):
            raise ValueError('EFFECT_REQUIRES_IDLE_PRODUCT_CLIENT')
        owner = client.identity.owner
        trace = dict(mechanism=mechanism, owner=owner, questions=questions, calls=[], replies={},
                     phases={}, cleanup=[], qualification_granted=False)
        attempted_install = False
        recovery = None
        failure = None
        workers = None

        def rpc(action, options=None):
            rows = self.rpc(operator=self.operator, owner=owner, action=action, options=options or {})
            trace['calls'].append(dict(action=action, rows=rows))
            if (type(rows) is not list or any(type(r) is not dict or r.get('ok') is not True for r in rows)):
                raise ValueError('EFFECT_ALL_RANK_RPC_FAILED')
            values = [r['result'] for r in rows]
            if sorted(r.get('rank') for r in values) != self.ranks or any(r.get('owner') != owner for r in values):
                raise ValueError('EFFECT_RPC_RANK_OWNER_MISMATCH')
            if any(r.get('status') == 'MEASUREMENT_FAILED' for r in values):
                raise ValueError('EFFECT_ALL_RANK_MEASUREMENT_FAILED')
            return sorted(values, key=lambda r:r['rank'])

        def phase(name):
            rpc('begin', dict(phase=name, teacher_forcing=name=='fault_tf'))
            replies=[]
            sampling=dict(temperature=0, seed=42, max_tokens=4, logprobs=None if name=='fault_tf' else 5)
            for question in questions['questions']:
                replies.append(self.send(client, question, dict(sampling)))
            trace['replies'][name]=replies
            rows=rpc('end')
            if any(r.get('phase',{}).get('observation_errors') for r in rows):
                raise ValueError('EFFECT_OBSERVATION_ERRORS')
            trace['phases'][name]=rows

        try:
            caps=client.capabilities()
            if (len(caps)!=len(self.ranks) or any(r.get('mode')!='PRODUCT_REGISTERED'
                    or r.get('product_qualified') is not True or r.get('mechanism')!=mechanism for r in caps)
                    or len({r.get('registration_sha256') for r in caps})!=1):
                raise ValueError('EFFECT_FORMAL_REGISTERED_COMBINATION_REQUIRED')
            trace['product_capabilities']=caps
            attempted_install=True
            rpc('install')
            phase('baseline');phase('repeat1')
            self._exact_restored(trace, 'repeat1')
            trace['enable']=client.enable()
            phase('fault');phase('fault_tf')
        except Exception as error:
            failure=dict(type=type(error).__name__,reason=str(error))
        finally:
            if failure is not None and attempted_install:
                try:rpc('suspend')
                except Exception as error:
                    trace['cleanup'].append(dict(step='observer_suspend',type=type(error).__name__,reason=str(error)))
            # The real ProductClient owns rollback and recovery. Only an owned
            # live attachment is disabled, including partially successful enable.
            if getattr(client,'bound',False):
                try:
                    recovery=client.disable()
                    trace['disable']=recovery
                except Exception as error:
                    trace['cleanup'].append(dict(step='disable',type=type(error).__name__,reason=str(error)))
            if failure is None and not trace['cleanup']:
                try:
                    phase('off');phase('health')
                    self._exact_restored(trace,'off');self._exact_restored(trace,'health')
                except Exception as error:
                    failure=dict(type=type(error).__name__,reason=str(error))
            if attempted_install:
                try:
                    workers=rpc('close')
                    if any((w.get('cleanup_complete') is not True and w.get('status')!='MEASUREMENT_ABSENT')
                           or w.get('retained_tensor_bytes')!=0 for w in workers):
                        raise ValueError('EFFECT_OBSERVER_CLEANUP_UNPROVEN')
                except Exception as error:
                    trace['cleanup'].append(dict(step='observer_close',type=type(error).__name__,reason=str(error)))
            if not getattr(client,'bound',False):
                try:trace['detach']=client.detach()
                except Exception as error:
                    trace['cleanup'].append(dict(step='detach',type=type(error).__name__,reason=str(error)))
        if failure or trace['cleanup']:
            trace.update(status='MEASUREMENT_FAILED',first_failure=failure,
                         recovery_required=bool(getattr(client,'bound',False)))
            raise MeasurementFailure(trace)
        answers=[]
        for q,a,b in zip(questions['questions'],trace['replies']['baseline'],trace['replies']['fault']):
            prompt=a.get('prompt_token_ids')
            if not prompt or prompt!=b.get('prompt_token_ids'):
                raise ValueError('EFFECT_API_PROMPT_TOKEN_JOIN_REQUIRED')
            logical=hashlib.sha256(canonical(dict(prompt=prompt,images=[]))).hexdigest()
            answers.append(dict(question_id=q['id'],logical_request=logical,base_text=a['text'],fault_text=b['text'],
                                answer_review=answer_review(b['text'],q['expected_answer'],b.get('finish_reason'))))
        record=assemble(mechanism=mechanism,owner=owner,implementation_sha256=self.implementation,
                        deployment_sha256=trace['product_capabilities'][0]['registration_sha256'],
                        workers=workers,question_manifest=questions,answers=answers)
        return dict(schema='dcat.optional_effect.result.v1',status='MEASURED',record=record,
                    summary=summarize(record),control_evidence=trace,qualification_granted=False)

    @staticmethod
    def _exact_restored(trace, phase):
        def fingerprints(name):
            values={}
            for worker in trace['phases'][name]:
                data=worker['phase']
                values[worker['rank']]=dict(hidden=data['hidden'],
                    logits={(r['logical_request'],r['position']):r.get('sha256') or r['statistics']['fault_sha256'] for r in data['logits']})
            return values
        if fingerprints('baseline') != fingerprints(phase):
            raise ValueError('EFFECT_BASELINE_OR_RESTORATION_NOT_BITWISE:'+phase)
