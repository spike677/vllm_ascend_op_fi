"""Trigger existing provider recovery at a common, completed model boundary.

This guard never reads or writes tensors. The deployment adapter supplies the
existing recovery operation and a fixed all-rank exchange. No conditional
collective is permitted in a tensor hook. Failed recovery keeps inference closed.
"""
from copy import deepcopy

class PersistentStepGuard:
    def __init__(self,*,rank,ranks,owner,generation,exchange,recover,observe,resume=None,limit_bytes=16*1024*1024):
        if (type(rank)is not int or not ranks or ranks!=list(range(len(ranks))) or rank not in ranks
                or type(owner)is not str or not owner or type(generation)is not int or generation<1
                or type(limit_bytes)is not int or limit_bytes<1024
                or not all(callable(x) for x in (exchange,recover,observe))):
            raise ValueError('PERSISTENT_STEP_TRUSTED_CONFIGURATION_REQUIRED')
        self.rank,self.ranks,self.owner,self.generation=rank,list(ranks),owner,generation
        self.exchange,self.recover,self.observe=exchange,recover,observe
        self.limit_bytes=limit_bytes;self.sequence=0;self.stopped=False;self.recovery_required=False
        self.first_failure=None;self.affected=set();self.seen=set();self.skipped={};self.recovery=None;self.last_ids=[]
        self.identities=None
        self.paused=False;self.resume=resume;self.partial_requests=set()

    def _valid_group(self,rows,local,*,pin=False):
        valid=(type(rows)is list and len(rows)==len(self.ranks)
            and all(type(r)is dict and type(r.get('rank'))is int for r in rows)
            and sorted(r['rank'] for r in rows)==self.ranks
            and all(all(r.get(k)==local[k] for k in ('sequence','phase','request_ids')) for r in rows)
            and all(type(r.get('owner'))is str and r['owner'] and
                    type(r.get('generation'))is int and r['generation']>0 for r in rows))
        if not valid:return False
        identities={r['rank']:(r['owner'],r['generation']) for r in rows}
        if identities[self.rank]!=(self.owner,self.generation):return False
        if self.identities is None and pin:self.identities=identities
        return identities==self.identities

    def unrecoverable(self,ids,error):
        self.stopped=self.recovery_required=True
        self.affected.update(self.seen);self.affected.update(ids)
        if self.first_failure is None:self.first_failure='PERSISTENT_MODEL_CONTINUATION_UNPROVEN:'+repr(error)

    def _group(self,phase,ids,reason):
        self.sequence+=1
        local=dict(rank=self.rank,owner=self.owner,generation=self.generation,sequence=self.sequence,
                   phase=phase,request_ids=list(ids),reason=reason)
        try:rows=self.exchange(deepcopy(local))
        except BaseException as exc:
            self.unrecoverable(ids,exc);raise
        # Runtime native owners/generations are rank-local. Pin the complete
        # cohort at its first common pre-write boundary, then reject any drift.
        valid=self._valid_group(rows,local,pin=phase=='before' and self.sequence==1)
        if not valid:
            self.stopped=self.recovery_required=True
            if self.first_failure is None:self.first_failure='PERSISTENT_STEP_RANK_IDENTITY_OR_FRAME_MISMATCH'
            raise RuntimeError(self.first_failure)
        return rows

    def _restore(self,rows,*,temporary=False):
        reasons=sorted({r['reason'] for r in rows if r.get('reason')})
        self.stopped=not temporary;self.paused=temporary
        if not temporary and self.first_failure is None:self.first_failure=reasons[0]
        self.affected.update(self.seen);self.affected.update(self.last_ids)
        try:
            proof=self.recover()  # exactly the existing provider cleanup; never replay
            okay=(type(proof)is dict and all(proof.get(k)is True for k in ('drained','bytes_restored','resources_zero')))
            error=None if okay else 'PERSISTENT_STANDARD_RECOVERY_UNPROVEN'
        except Exception as exc:proof=None;okay=False;error=repr(exc)
        local=dict(rank=self.rank,owner=self.owner,generation=self.generation,sequence=self.sequence,
                   phase='recovered',request_ids=list(self.last_ids),reason=error,proof=proof)
        # Recovery success is a group decision, never one rank's local Boolean.
        try:recovered=self.exchange(local)
        except BaseException as exc:
            self.unrecoverable(self.last_ids,exc);raise
        valid=self._valid_group(recovered,local)
        success=valid and all(r.get('reason') is None and type(r.get('proof'))is dict
            and all(r['proof'].get(k)is True for k in ('drained','bytes_restored','resources_zero')) for r in recovered)
        self.recovery_required=not success
        self.recovery=dict(group_restored=success,ranks=deepcopy(recovered),local_error=error)
        if not success:raise RuntimeError('PERSISTENT_RECOVERY_REQUIRED_INFERENCE_REFUSED')

    def _resume(self,ids):
        try:
            proof=self.resume()
            error=None if proof is True else 'PERSISTENT_RESUME_UNPROVEN'
        except Exception as exc:error=repr(exc)
        rows=self._group('resume',ids,error)
        if any(r.get('reason') for r in rows):
            # Partial re-installation must be rolled back on every rank before
            # returning a real, uninjected result. Do not replay the model.
            self._restore(rows);return False
        self.paused=False
        return True

    def boundary(self,phase,ids):
        if phase not in ('before','after') or type(ids)is not list or any(type(r)is not str or not r for r in ids) or len(ids)!=len(set(ids)):
            raise ValueError('PERSISTENT_STEP_ACTUAL_REQUEST_IDS_REQUIRED')
        if self.recovery_required:raise RuntimeError('PERSISTENT_RECOVERY_REQUIRED_INFERENCE_REFUSED')
        # Provider query itself reads the trusted model-boundary context.
        # Establish the all-rank cohort before that first observation, without
        # claiming recovery or executing any provider write.
        if self.sequence==0:
            if phase!='before':raise ValueError('PERSISTENT_FIRST_BOUNDARY_MUST_BE_BEFORE')
            self._group('before',ids,None)
        reason=None
        skip=phase=='before' and (len(ids)>1 or bool(set(ids)&self.partial_requests))
        if not self.stopped:
            try:
                state=self.observe()
                if type(state)is not dict or type(state.get('snapshot_bytes'))is not int or state['snapshot_bytes']<0:
                    raise ValueError('PERSISTENT_STEP_STATE_UNPROVEN')
                failure=state.get('failure')
                if failure:reason='PERSISTENT_MODEL_FAILURE:'+str(failure)
                elif state['snapshot_bytes']>=int(.7*self.limit_bytes):reason='PERSISTENT_SNAPSHOT_BUDGET_STOP'
                elif skip:reason='PERSISTENT_MULTI_REQUEST_FRAME_SKIPPED'
            except Exception as exc:reason='PERSISTENT_OBSERVATION_FAILED:'+repr(exc)
        rows=self._group(phase,ids,reason)
        if not self.stopped and any(r.get('reason') for r in rows):
            # Previous frames may already have read modified weight/KV. Keep
            # those request IDs even when this frame itself is skipped.
            if phase=='after':self.last_ids=list(ids)
            temporary=all(r.get('reason') in (None,'PERSISTENT_MULTI_REQUEST_FRAME_SKIPPED') for r in rows) and callable(self.resume)
            if temporary:
                self.partial_requests.update(ids)
                for rid in ids:self.skipped.setdefault(rid,'PERSISTENT_MULTI_REQUEST_FRAME_SKIPPED')
                if not self.paused:self._restore(rows,temporary=True)
            else:self._restore(rows)
        if self.paused:
            if phase=='before' and ids and not skip and not self.stopped:
                if not self._resume(ids):return False
            else:return False
        if self.stopped:
            for rid in ids:self.skipped.setdefault(rid,self.first_failure)
            return False
        self.last_ids=list(ids);self.seen.update(ids)
        return True

    def snapshot(self):
        routine=self.first_failure in ('PERSISTENT_MULTI_REQUEST_FRAME_SKIPPED','PERSISTENT_SNAPSHOT_BUDGET_STOP')
        return dict(stopped=self.stopped,recovery_required=self.recovery_required,
            paused=self.paused,observed_request_count=len(self.seen),
            failure=None if routine and not self.recovery_required else self.first_failure,
            stop_reason=self.first_failure,affected_request_ids=sorted(self.affected),
            skipped_requests=[dict(request_id=k,reason=v) for k,v in sorted(self.skipped.items())],
            recovery=deepcopy(self.recovery),sequence=self.sequence,
            concurrency='MULTIPLE_REQUESTS_RESTORE_AND_SKIP; PARTIAL_REQUESTS_REMAIN_SKIPPED; NEW_SINGLE_REQUEST_RESUMES')
