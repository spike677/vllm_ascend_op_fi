"""Test-controller service baselines. No product lifecycle or permit changes."""
import hashlib,time,uuid
from pathlib import Path
from .effect_raw import canonical,teacher_forcing_request,prompt_nll

ACTIVE=None


def key(questions,sampling):
    return hashlib.sha256(canonical(dict(questions_sha256=questions['sha256'],generation_tokens=questions['generation_tokens'],sampling=sampling))).hexdigest()


def original(path,record):
    raw=canonical(record)+b'\n'
    with Path(path).open('xb') as f:f.write(raw)
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


class ServiceCapture:
    def __init__(self,boot,*,root,identities,worker_identity,profile,cross_process_only=False):
        self.boot=boot;self.root=Path(root);self.cross=cross_process_only;self.plans={};self.pending=[]
        self.record=dict(schema='dcat.service.baseline.v1',**identities,worker_identity=worker_identity,profile=profile,cases={})
        self.reference=None
        self.failure_containment=False
        self.item_certificates=[]
        self.checkpoint_covered=0
        self.checkpoints=[]

    def prepare(self,plans):
        global ACTIVE
        if ACTIVE is not None:raise ValueError('SERVICE_CAPTURE_ALREADY_ACTIVE')
        if not plans:raise ValueError('SERVICE_CAPTURE_CASES_REQUIRED')
        try:
            for plan in plans:
                q=plan['questions'];sampling=plan['sampling'];case_id=key(q,sampling)
                if plan.get('api_prompt_scoring') is not None:
                    from .effect_8k_scoring import validate,policy,MECHANISM
                    if plan['api_prompt_scoring']!=policy():raise ValueError('8K_SCORING_POLICY_IDENTITY_MISMATCH')
                    validate(MECHANISM,plan['max_context'],q,plan.get('prompt_sender'))
                if case_id in self.plans:raise ValueError('SERVICE_CAPTURE_DUPLICATE_CASE')
                self.plans[case_id]=plan
                attempts=[]
                from dcatpfi_tools.service_baseline import validate_case_baseline
                for attempt in range(6):
                    owner='service-baseline-'+uuid.uuid4().hex
                    self.boot('effect_raw_install',owner=owner,request_hidden=bool(plan.get('batched')))
                    replies={};phase_rows={};started=time.monotonic()
                    for phase in ['baseline','repeat1']+(['repeat2'] if plan.get('batched') else []):
                        self.boot('effect_raw_begin',phase=phase)
                        replies[phase]=plan['sender']([i['prompt'] for i in q['questions']],sampling)
                        phase_rows[phase]=self.boot('effect_raw_end')
                    probe=dict(batched=bool(plan.get('batched')),workers=[dict(rank=rank,
                        phases=[next(r['phase'] for r in rows if r['rank']==rank) for rows in phase_rows.values()]) for rank in (0,1)])
                    try:validate_case_baseline(probe)
                    except ValueError as error:
                        attempts.append(dict(attempt=attempt,error=str(error),phases=probe,replies=replies))
                        original(self.root/('service-warmup-'+case_id+'-'+str(attempt)+'.json'),attempts[-1])
                        self.boot('effect_raw_close')
                        if attempt==5:raise ValueError('SERVICE_BASELINE_UNSTABLE_AT_WARMUP_LIMIT') from error
                    else:break
                scores=[]
                if plan.get('prompt_sender'):
                    for choice in sorted(replies['baseline']['choices'],key=lambda c:c['index']):
                        prompt=choice['prompt_token_ids'];logical=hashlib.sha256(canonical(dict(prompt=prompt,images=[]))).hexdigest()
                        references=[[r['natural_sample_token_id'] for r in sorted(row['phase']['samples'],key=lambda r:r['position']) if r['logical_request']==logical] for row in phase_rows['baseline']]
                        if len(references)!=2 or references[0]!=references[1] or len(references[0])!=q['generation_tokens']:
                            raise ValueError('SERVICE_PROMPT_REFERENCE_RANK_JOIN')
                        request=teacher_forcing_request(prompt,references[0],max_context=plan['max_context'])
                        reply=plan['prompt_sender'](request)
                        if len(reply.get('choices',[]))!=1:raise ValueError('SERVICE_PROMPT_REPLY_COUNT')
                        scores.append(dict(logical_request=logical,**prompt_nll(reply['choices'][0],prompt,references[0])))
                workers=self.boot('effect_raw_service_save',cache_key=case_id)
                self.record['cases'][case_id]=dict(questions_sha256=q['sha256'],generation_tokens=q['generation_tokens'],
                    sampling=sampling,batched=bool(plan.get('batched')),workers=workers,replies=replies,phase_rows=phase_rows,
                    prompt_logprobs=scores,failed_warmup_attempts=len(attempts),collection_seconds=time.monotonic()-started)
                if plan.get('api_prompt_scoring') is not None:
                    if plan.get('prompt_sender') is not None or scores:raise ValueError('8K_API_PROMPT_SCORING_FORBIDDEN')
                    self.record['cases'][case_id]['api_prompt_scoring']=plan['api_prompt_scoring']
            self.reference=original(self.root/'service-baseline.json',self.record)
            ACTIVE=self
        except BaseException:
            try:self.boot('effect_raw_close_if_present')
            except Exception:pass
            self.boot('effect_raw_service_release')
            raise
        return self.reference

    def select(self,questions,sampling):
        case_id=key(questions,sampling)
        if case_id not in self.record['cases']:raise ValueError('SERVICE_BASELINE_REQUEST_SET_NOT_PREPARED')
        return case_id,self.record['cases'][case_id]

    def defer(self,result,target):
        if not self.reference:raise ValueError('SERVICE_BASELINE_NOT_READY')
        target=Path(target)
        if self.cross:
            self.pending.append((result,target))
            return dict(status='PENDING_SERVICE_CLOSING',qualification_granted=False,raw=original(target.with_suffix('.pending.json'),result))
        # Seal only the already completed three-cycle facts. No inference or
        # extra lifecycle operation is introduced by this evidence checkpoint.
        completed=original(target.with_suffix('.completed.json'),result)
        closing=dict(schema='dcat.item.closing.v1',baseline_sha256=self.reference['sha256'],
            mechanism=result['identity']['mechanism'],completed_result=completed,
            **{k:self.record[k] for k in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile')})
        result['service_closing']=original(target.with_suffix('.item-closing.json'),closing)
        from tools.effect_consistency import review_files
        from tools.product_effect_probe import summarize,verify
        result['consistency_review']=review_files(result)
        raw=canonical(result)+b'\n';target.write_bytes(raw)
        if result['consistency_review']['status']!='PASSED':
            raise ValueError('ITEM_CLOSING_NOT_PASSED:'+','.join(result['consistency_review']['issues']))
        page=summarize(result,raw);verify(page)
        target.with_name(target.stem+'_page.json').write_bytes(canonical(page)+b'\n')
        self.pending.append((result,target))
        self.item_certificates.append(result['service_closing'])
        return dict(status='ITEM_CLOSED',qualification_granted=False,
            raw=dict(path=str(target),sha256=hashlib.sha256(raw).hexdigest()),closing=result['service_closing'])

    def checkpoint_due(self):
        return not self.cross and len(self.pending)-self.checkpoint_covered >= 6

    def invalidate_segment(self, record, filename, reason):
        from tools.effect_consistency import review_files
        record['invalidated']=True
        ref=original(self.root/filename,record)
        for result,target in self.pending[self.checkpoint_covered:]:
            result['service_closing']=ref
            result['consistency_review']=review_files(result)
            target.write_bytes(canonical(result)+b'\n')
            target.with_name(target.stem+'_page.json').write_bytes(canonical(dict(
                status='NOT_PASSED',reason=reason,service_closing=ref,
                registration_ready=False,qualification_granted=False))+b'\n')
        return ref

    def segment_checkpoint(self, resource_audit):
        if not self.checkpoint_due():raise ValueError('SEGMENT_CHECKPOINT_NOT_DUE')
        from tools.effect_failure_guard import clean_ranks
        from dcatpfi_tools.service_baseline import verify_checkpoint
        from dcatpfi_tools.records import load
        from tools.effect_consistency import review_files
        from tools.product_effect_probe import summarize,verify
        checkpoint=dict(schema='dcat.service.checkpoint.v1',baseline_sha256=self.reference['sha256'],
            **{k:self.record[k] for k in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile')},
            completed_count=len(self.pending),completed_items=list(self.item_certificates),
            resource_audit=resource_audit,cases={})
        name='service-checkpoint-'+str(len(self.pending))
        try:
            clean_ranks(resource_audit)
            for case_id,plan in self.plans.items():
                self.boot('effect_raw_install',owner='segment-check-'+uuid.uuid4().hex,
                    baseline_cache_key=case_id,request_hidden=bool(plan.get('batched')))
                self.boot('effect_raw_begin',phase='closing')
                reply=plan['sender']([q['prompt'] for q in plan['questions']['questions']],plan['sampling'])
                self.boot('effect_raw_end');workers=self.boot('effect_raw_close')
                checkpoint['cases'][case_id]=dict(workers=workers,reply=reply)
            for result,target in self.pending:
                verify_checkpoint(load(result['scopes'][0]['effect_raw']['path']),checkpoint)
        except Exception as error:
            checkpoint['error']=str(error)
            self.invalidate_segment(checkpoint,name+'-failed.json','SEGMENT_CHECKPOINT_FAILED')
            raise
        ref=original(self.root/(name+'.json'),checkpoint)
        for result,target in self.pending:
            result['service_closing']=ref
            result['consistency_review']=review_files(result)
            raw=canonical(result)+b'\n';target.write_bytes(raw)
            page=summarize(result,raw);verify(page)
            target.with_name(target.stem+'_page.json').write_bytes(canonical(page)+b'\n')
        self.checkpoint_covered=len(self.pending);self.checkpoints.append(ref)
        return ref

    def checkpoint(self,label):
        """Failure continuation check, not a replacement baseline or final closing."""
        from .effect_failure_guard import same_observation
        record=dict(schema='dcat.service.failure_checkpoint.v1',baseline=self.reference,cases={})
        try:
            for case_id,plan in self.plans.items():
                self.boot('effect_raw_install',owner='failure-check-'+uuid.uuid4().hex,
                    baseline_cache_key=case_id,request_hidden=bool(plan.get('batched')))
                case=record['cases'][case_id]={}
                try:
                    self.boot('effect_raw_begin',phase='closing')
                    case['reply']=plan['sender']([q['prompt'] for q in plan['questions']['questions']],plan['sampling'])
                    self.boot('effect_raw_end')
                finally:case['workers']=self.boot('effect_raw_close')
                case['review']=same_observation(self.record['cases'][case_id]['workers'],case['workers'])
        except Exception as error:
            record['error']=str(error);raise
        finally:
            ref=original(self.root/('service-checkpoint-'+label+'.json'),record)
        return ref

    def close(self):
        global ACTIVE
        closing=dict(schema='dcat.service.closing.v1',baseline_sha256=self.reference['sha256'],
            **{k:self.record[k] for k in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile')},cases={})
        try:
            for case_id,plan in self.plans.items():
                self.boot('effect_raw_install',owner='service-closing-'+uuid.uuid4().hex,baseline_cache_key=case_id,
                    request_hidden=bool(plan.get('batched')))
                self.boot('effect_raw_begin',phase='closing')
                reply=plan['sender']([q['prompt'] for q in plan['questions']['questions']],plan['sampling'])
                self.boot('effect_raw_end');workers=self.boot('effect_raw_close')
                closing['cases'][case_id]=dict(workers=workers,reply=reply)
                from .effect_failure_guard import same_observation
                try:same_observation(self.record['cases'][case_id]['workers'],workers)
                except ValueError:
                    closing['drift_detected']=True
                    raise
            closing['cache_release']=self.boot('effect_raw_service_release')
            if sorted(r.get('rank',-1) for r in closing['cache_release'])!=[0,1] or any(r.get('service_cache_bytes')!=0 for r in closing['cache_release']):
                raise ValueError('SERVICE_CACHE_RELEASE_UNPROVEN')
            ref=original(self.root/'service-closing.json',closing)
            from dcatpfi_tools.service_baseline import verify_closing
            from dcatpfi_tools.records import load
            from tools.product_effect_probe import summarize,verify
            from tools.effect_consistency import review_files
            results=[]
            for result,target in self.pending:
                result['service_closing']=ref
                result['consistency_review']=review_files(result)
                raw=canonical(result)+b'\n';target.write_bytes(raw)
                if not self.cross:
                    try:
                        page=summarize(result,raw);verify(page)
                        target.with_name(target.stem+'_page.json').write_bytes(canonical(page)+b'\n')
                    except ValueError as error:
                        if not self.failure_containment:raise
                        results.append(dict(mechanism=result['identity']['mechanism'],status='NOT_PASSED',
                            error=str(error),raw=dict(path=str(target),sha256=hashlib.sha256(raw).hexdigest())))
                        continue
                results.append(dict(mechanism=result['identity']['mechanism'],status=result['consistency_review']['status'],
                    raw=dict(path=str(target),sha256=hashlib.sha256(raw).hexdigest())))
            return dict(closing=ref,results=results)
        except Exception as error:
            closing['collection_error']=str(error)
            if closing.get('drift_detected'):
                # The latest verified checkpoint protects its completed prefix.
                self.invalidate_segment(closing,'service-closing.json','SERVICE_CLOSING_DRIFT')
            elif not (self.root/'service-closing.json').exists():
                # An interrupted service end is not fabricated as a normal one.
                # Previously sealed item proofs remain; the interrupted item has none.
                original(self.root/'service-closing-incomplete.json',closing)
            raise
        finally:
            ACTIVE=None
            # Observer/cache cleanup is independent of fault leases. Failure to
            # close the service must remain a failed closing, never qualification.

    def abort(self):
        global ACTIVE
        try:
            try:self.boot('effect_raw_close_if_present')
            except Exception:pass
            return self.boot('effect_raw_service_release')
        finally:ACTIVE=None


def finish_or_defer(result,target):
    if ACTIVE is not None:return ACTIVE.defer(result,target)
    return None
