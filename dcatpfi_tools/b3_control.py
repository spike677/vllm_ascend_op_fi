"""N-rank B.3 control: cached bootstrap, concurrent business ingress, owned pause."""
import asyncio
import contextlib
import hashlib
import json
import time
import uuid
import os


class OtherControllerPaused(RuntimeError):
    pass


def checked(rows,members):
    if (not isinstance(rows,list) or len(rows)!=len(members) or
            any(not isinstance(r,dict) or type(r.get('rank')) is not int for r in rows) or
            sorted(r.get('rank',-1) for r in rows)!=sorted(members)):
        raise RuntimeError('B3_CONTROL_RANK_SET')
    return all(r.get('ok') is True for r in rows)


class Ingress:
    def __init__(self):
        self.condition=asyncio.Condition();self.control_lock=asyncio.Lock()
        self.inflight=0;self.closing=False;self.quarantined=False

    @contextlib.asynccontextmanager
    async def request(self):
        async with self.condition:
            await self.condition.wait_for(lambda:not self.closing or self.quarantined)
            if self.quarantined:raise RuntimeError('B3_SERVICE_ISOLATED_RESTART_REQUIRED')
            self.inflight+=1
        try:yield
        finally:
            async with self.condition:
                self.inflight-=1;self.condition.notify_all()

    @contextlib.asynccontextmanager
    async def control(self):
        async with self.control_lock:
            try:
                async with self.condition:
                    self.closing=True
                    await self.condition.wait_for(lambda:self.inflight==0)
                yield
            finally:
                async with self.condition:
                    self.closing=False;self.condition.notify_all()


def complete_catalogue(sets):
    if not sets or any(names!=sets[0] for names in sets):return False
    if os.environ.get('DCAT_QWEN4_STATE_TRIAL')!='single-request-v1':
        return len(sets[0])==67
    from fault_injection.b3.catalogue import LIBRARY
    from fault_injection.b3.generic import RECIPES as generic
    from fault_injection.b3.q4_state import TRIALS
    from fault_injection.b3.q4_qsa import TRIALS as qsa
    from fault_injection.b3.q4_router import TRIALS as router
    base=set(LIBRARY)|set(generic)
    extra=set(TRIALS)|set(qsa)|set(router)
    return (os.environ.get('DCAT_B3_AUTHORITY')=='dedicated-candidate' and len(base)==67
            and len(extra)==7 and not base&extra and sets[0]==base|extra)


class Control:
    def __init__(self,rpc,pause,resume,*,members,mode='daily'):
        if mode not in ('daily','acceptance') or not members or len(set(members))!=len(members):
            raise ValueError('B3_STARTUP_MODE_GROUP_REQUIRED')
        self.rpc,self.pause,self.resume=rpc,pause,resume
        self.members=tuple(members);self.mode=mode;self.gate=Ingress()
        self.bootstrap_lock=asyncio.Lock();self.catalogue=None;self.configure_seconds=None
        self.active=None;self.owner=None;self.generation=0;self.owned_pause=False
        self.baselines=set()

    async def bootstrap(self):
        async with self.bootstrap_lock:
            if self.catalogue is None:
                started=time.monotonic();rows=await self.rpc('bootstrap',{})
                if not checked(rows,self.members):raise RuntimeError('B3_BATCH_CONFIGURE_FAILED')
                if any(r['value'].get('mode')!=self.mode for r in rows):
                    raise RuntimeError('B3_STARTUP_MODE_RANK_MISMATCH')
                if any(not isinstance(r['value'].get('boot_id'),str) or not r['value']['boot_id'] for r in rows):
                    raise RuntimeError('B3_STARTUP_BOOT_ID_REQUIRED')
                sets=[set(r['value']['recipes']) for r in rows]
                if not complete_catalogue(sets):
                    raise RuntimeError('B3_COMPLETE_CATALOGUE_RANK_MISMATCH')
                self.catalogue=rows;self.configure_seconds=time.monotonic()-started
        return dict(exit_code=0,ranks=self.catalogue,configure_seconds=self.configure_seconds,
                    mode=self.mode,configured_once=True,qualification_granted=False)

    def selected(self,name):
        rows=[r['value']['recipes'].get(name) for r in self.catalogue]
        if any(row is None for row in rows):raise ValueError('B3_UNKNOWN_RECIPE')
        if any(row.get('supported') is not True for row in rows):
            raise ValueError('B3_NOT_APPLICABLE:'+json.dumps([r.get('reason') for r in rows],ensure_ascii=False))
        if any('environment' in row for row in rows):
            from fault_injection.b3.environment import aggregate
            environment=aggregate([dict(rank=r['rank'],environment=row.get('environment',{}))
                for r,row in zip(self.catalogue,rows)],self.members)
            if not environment['allowed']:
                raise ValueError('M1_ENVIRONMENT_NOT_AVAILABLE:'+str(environment['reason']))
        if any('sharding_facts' in row for row in rows):
            from fault_injection.b3.sharding_facts import review_control_catalogue
            review_control_catalogue([row.get('sharding_facts') for row in rows],self.members)
        if len({row['recipe_sha256'] for row in rows})!=1:raise ValueError('B3_RECIPE_RANK_IDENTITY_MISMATCH')
        return rows[0]['recipe'],rows[0]['recipe_sha256']

    async def command(self,action,payload=None):
        payload=payload or {};started=time.monotonic()
        if action in ('list','bootstrap'):return await self.bootstrap()
        if action=='inspect':
            await self.bootstrap();name=payload.get('name')
            rows=[dict(rank=r['rank'],ok=name in r['value']['recipes'],value=r['value']['recipes'].get(name)) for r in self.catalogue]
            return dict(exit_code=0 if checked(rows,self.members) else 4,ranks=rows,source='BOOTSTRAP_CACHE',
                        elapsed_seconds=time.monotonic()-started)
        async with self.gate.control():
            return await self._controlled_command(action, payload, started)

    async def _controlled_command(self, action, payload, started):
        """Caller holds ingress control; internal verification never re-enters it."""
        if action not in ('enable','clean'):
            if action not in ('status','audit','evidence','measurement','score','acceptance_trace','frames'):raise ValueError('B3_UNKNOWN_CONTROL')
            rows=await self.rpc(action,payload)
            if action == 'measurement' and checked(rows, self.members):
                self.public_measurement = payload['enabled'] is True
            return dict(exit_code=0 if checked(rows,self.members) else 4,ranks=rows,elapsed_seconds=time.monotonic()-started)
        if self.gate.quarantined:
            return dict(exit_code=5,code='B3_SERVICE_ISOLATED_RESTART_REQUIRED',recovery_required=True)
        await self.bootstrap()
        if action=='enable':
            if self.active is not None:return self.refused('B3_ALREADY_ENABLED',started)
            try:definition,digest=self.selected(payload['name'])
            except (ValueError,KeyError) as error:return self.refused(str(error),started)
            owner=payload.get('owner','b3-daily')
            if not isinstance(owner,str) or not owner:return self.refused('B3_OWNER_REQUIRED',started)
            self.generation+=1
            request=dict(name=payload['name'],owner=owner,generation=self.generation)
            if payload.get('target_filter') is not None:
                from fault_injection.b3.target_filter import normalize
                try:request['target_filter']=normalize(payload['target_filter'])
                except ValueError as error:return self.refused(str(error),started)
        else:
            if self.active is None:return self.refused('B3_NOT_ENABLED',started)
            definition,digest=self.active;owner=self.owner
            request=dict(owner=owner,generation=self.generation)
        persistent=definition['kind'] in ('weight','kv')
        contract=dict(call_id=uuid.uuid4().hex,mode=self.mode,recipe_sha256=digest,members=list(self.members),
                      boot_ids={str(r['rank']):r['value']['boot_id'] for r in self.catalogue})
        request['contract']=contract
        attempted=False;pause_attempted=False
        try:
            if persistent:
                pause_attempted=True
                await self.pause();self.owned_pause=True
            attempted=True
            rows=await self.rpc(action,request)
            good=checked(rows,self.members)
            if good and any(r.get('contract')!=dict(call_id=contract['call_id'],mode=self.mode,recipe_sha256=digest,
                boot_id=contract['boot_ids'][str(r['rank'])]) for r in rows):
                raise RuntimeError('B3_CONTROL_REPLY_IDENTITY_MISMATCH')
            if not good:
                if action=='clean':raise RuntimeError('B3_CLEAN_UNPROVEN')
                rollback=await self.rpc('rollback_if_owner',request)
                if not checked(rollback,self.members) or any(r['value'].get('recovery_required') or
                        r['value'].get('audit',{}).get('recovery_required') for r in rollback):
                    raise RuntimeError('B3_PARTIAL_ENABLE_ROLLBACK_UNPROVEN')
            if self.owned_pause:
                await self.resume();self.owned_pause=False
            if good:self.active,self.owner=((definition,digest),owner) if action=='enable' else (None,None)
            return dict(exit_code=0 if good else 4,ranks=rows,elapsed_seconds=time.monotonic()-started,
                        service_healthy=True,state_unchanged=not good,scheduler_paused=False,mode=self.mode)
        except OtherControllerPaused as error:
            return self.refused(str(error),started,service_healthy=False)
        except Exception as error:
            if not attempted and not pause_attempted:
                return self.refused(str(error),started,service_healthy=False)
            # A timed-out RPC may have written. Without every rank's proof,
            # keep this host's pause and reject new business requests.
            self.gate.quarantined=True
            try:await asyncio.wait_for(self.rpc('quarantine',dict(reason=str(error))),10)
            except Exception:pass
            return dict(exit_code=5,code=str(error),recovery_required=True,scheduler_paused=self.owned_pause,
                        next_action='restart_dedicated_service',elapsed_seconds=time.monotonic()-started)

    @staticmethod
    def refused(code,started,service_healthy=True):
        return dict(exit_code=4,code=code,state_unchanged=True,service_healthy=service_healthy,
                    elapsed_seconds=time.monotonic()-started)

    def nonfinite(self,body,evidence,status,*,request_id,baseline_key):
        if not checked(evidence,self.members) or not checked(status,self.members):
            raise RuntimeError('B3_RESULT_EVIDENCE_INCOMPLETE')
        ranks=[]
        for response in evidence:
            prefix='cmpl-'+request_id
            selected=[steps for rid,steps in response['value']['requests'].items()
                      if rid==prefix or rid.startswith(prefix+'-')]
            if not selected:raise RuntimeError('B3_RESULT_REQUEST_JOIN_UNPROVEN')
            if any(step.get('request_row_join') is not True for steps in selected for step in steps):
                raise RuntimeError('B3_RESULT_LOGITS_ROW_JOIN_UNPROVEN')
            row=dict(rank=response['rank'],request_id=request_id,
                **{key:sum(step[key] for steps in selected for step in steps) for key in ('nan','posinf','neginf')})
            row['evidence_sha256']=hashlib.sha256(json.dumps(response,sort_keys=True).encode()).hexdigest();ranks.append(row)
        if not any(row[key] for row in ranks for key in ('nan','posinf','neginf')):
            json.dumps(body,allow_nan=False)
            if self.active is None:self.baselines.add(baseline_key)
            return body
        if self.active is None or baseline_key not in self.baselines:raise RuntimeError('B3_NONFINITE_ATTRIBUTION_UNPROVEN')
        if any(not any(t['applied']>0 for t in row['value']['targets']) for row in status):
            raise RuntimeError('B3_NONFINITE_INJECTION_NOT_OBSERVED')
        return dict(object='dcatpfi.fault_result',status='NONFINITE_RESULT',request_id=request_id,choices=[],
            fault=dict(code='INJECTED_NONFINITE_LOGITS',injection_attribution='PROVEN',recipe_sha256=self.active[1],ranks=ranks))
