"""Optional scalar collector for the existing product-effect test adapter."""
import hashlib
from copy import deepcopy
from .effect_raw import canonical,teacher_forcing_request,prompt_nll
from .effect_raw_questions import answer_review
from .effect_raw_report import assemble,write


class ScalarCollector:
    def __init__(self,bootstrap,session,*,mechanism,implementation_sha256,questions,output,batch=False,prompt_sender=None,fault_prompt_limitation=None,visual=False,sampler=False,api_prompt_policy=None):
        self.boot=bootstrap;self.session=session;self.owner=session.owner
        self.mechanism=mechanism;self.implementation=implementation_sha256
        self.questions=questions;self.output=output;self.batch=batch;self.replies={};self.installed=False
        self.prompt_sender=prompt_sender;self.phase_rows={};self.prompt_scores={}
        self.fault_prompt_limitation=fault_prompt_limitation
        self.visual=visual
        self.sampler=sampler;self.teacher_forcing_required=not sampler
        if sampler and mechanism!='external.row24_exponential_noise':raise ValueError('EFFECT_SAMPLING_MECHANISM_UNREVIEWED')
        if visual and prompt_sender is not None:raise ValueError('EFFECT_IMAGE_TEXT_ONLY_PROMPT_SCORING_FORBIDDEN')
        caps=session.client.capabilities();digests={r.get('registration_sha256') for r in caps}
        if len(digests)!=1 or len(caps)!=2:raise ValueError('EFFECT_CURRENT_DEPLOYMENT_IDENTITY_REQUIRED')
        self.product_capabilities=deepcopy(caps)
        self.deployment=digests.pop()
        self.max_context=min(r.get('range',{}).get('max_context',0) for r in caps)
        self.api_prompt_policy=api_prompt_policy
        if api_prompt_policy is not None:
            from .effect_8k_scoring import validate,policy
            if api_prompt_policy!=policy():raise ValueError('8K_SCORING_POLICY_IDENTITY_MISMATCH')
            validate(mechanism,self.max_context,questions,prompt_sender)
        from .effect_service_session import ACTIVE
        self.service=ACTIVE;self.case=None;self.service_context=None
        if self.service is not None:
            sampling=dict(temperature=.8 if sampler else 0,seed=42,logprobs=5,max_tokens=questions['generation_tokens'])
            case_id,self.case=self.service.select(questions,sampling);self.cache_key=case_id
            if self.service.record['worker_identity']!=session.worker_identity:
                raise ValueError('SERVICE_BASELINE_ACTUAL_WORKERS_CHANGED')
            self.implementation=self.service.record['implementation_sha256']
            index=getattr(session,'effect_cycle',None)
            self.teacher_forcing_required=not sampler and index==0 and not self.service.cross
            self.service_context=dict(service_baseline=dict(self.service.reference,case_id=case_id),
                **{k:self.service.record[k] for k in ('profile','tool_manifest_sha256','worker_identity')},
                sampling=sampling,cycle_index=index,cross_process_only=self.service.cross)
            self.replies['baseline']=self.case['replies']['baseline']
            self.phase_rows['baseline']=self.case['phase_rows']['baseline']
            if self.case['prompt_logprobs']:self.prompt_scores['baseline']=self.case['prompt_logprobs']
            if api_prompt_policy is not None and self.prompt_scores:raise ValueError('8K_API_PROMPT_BASELINE_FORBIDDEN')

    def install(self):
        extra={'baseline_cache_key':self.cache_key} if self.service is not None else {}
        self.boot('effect_raw_install',owner=self.owner,mechanism=self.mechanism,**extra);self.installed=True

    def begin(self,phase):
        self.boot('effect_raw_begin',phase=phase,teacher_forcing=phase=='fault_tf')

    def end(self,phase,reply):
        self.phase_rows[phase]=self.boot('effect_raw_end');self.replies[phase]=reply
        errors=[dict(rank=r['rank'],errors=r['phase']['observation_errors']) for r in self.phase_rows[phase]
                if r['phase'].get('observation_errors')]
        if errors:
            from pathlib import Path
            diagnostic=Path(str(self.output)+'.failed-phase.json')
            diagnostic.write_bytes(canonical(dict(phase=phase,errors=errors,phase_rows=self.phase_rows,replies=self.replies))+b'\n')
            raise ValueError('EFFECT_PHASE_OBSERVATION_FAILED:'+str(diagnostic))

    def score_reference(self,phase):
        if self.prompt_sender is None:return
        if phase not in ('baseline','fault'):raise ValueError('EFFECT_PROMPT_SCORE_PHASE_INVALID')
        if phase=='fault' and self.fault_prompt_limitation:
            if not all(self.fault_prompt_limitation.get(k) for k in ('reason','evidence_sha256','runtime_source_sha256')):
                raise ValueError('EFFECT_PROMPT_LIMITATION_EVIDENCE_REQUIRED')
            return
        rows=self.phase_rows['baseline'];scores=[]
        for choice in sorted(self.replies['baseline']['choices'],key=lambda c:c['index']):
            prompt=choice.get('prompt_token_ids')
            logical=hashlib.sha256(canonical(dict(prompt=prompt,images=[]))).hexdigest()
            references=[]
            for row in rows:
                samples=sorted((s for s in row['phase']['samples'] if s['logical_request']==logical),key=lambda s:s['position'])
                if [s['position'] for s in samples]!=list(range(self.questions['generation_tokens'])):
                    raise ValueError('EFFECT_REFERENCE_SAMPLE_JOIN_INCOMPLETE')
                references.append([s['natural_sample_token_id'] for s in samples])
            if len(references)!=2 or references[0]!=references[1]:raise ValueError('EFFECT_REFERENCE_RANK_DISAGREEMENT')
            request=teacher_forcing_request(prompt,references[0],max_context=self.max_context)
            reply=self.prompt_sender(request)
            if len(reply.get('choices',[]))!=1:raise ValueError('EFFECT_PROMPT_SCORE_REPLY_COUNT')
            scores.append(dict(logical_request=logical,**prompt_nll(reply['choices'][0],prompt,references[0])))
        self.prompt_scores[phase]=scores

    def close(self):
        if not self.installed:return None
        try:return self.boot('effect_raw_close')
        finally:self.installed=False

    def finish(self):
        workers=self.close();refs=workers[0]['references'];answers=[]
        baseline=sorted(self.replies['baseline']['choices'],key=lambda c:c['index'])
        fault=sorted(self.replies['fault']['choices'],key=lambda c:c['index'])
        if len(baseline)!=len(fault) or len(baseline)!=len(self.questions['questions']):
            raise ValueError('EFFECT_QUESTION_REPLY_COUNT_MISMATCH')
        for question,normal,changed in zip(self.questions['questions'],baseline,fault):
            ids=normal.get('prompt_token_ids')
            if not isinstance(ids,list) or not ids:raise ValueError('EFFECT_API_PROMPT_TOKEN_JOIN_REQUIRED')
            if self.visual:
                from .effect_visual import logical_request
                logical=logical_request(normal,self.phase_rows['baseline'])
                if (logical_request(changed,self.phase_rows['fault'])!=logical
                        or changed.get('image_identity')!=normal.get('image_identity')):
                    raise ValueError('EFFECT_FAULT_IMAGE_CHANGED')
            else:logical=hashlib.sha256(canonical(dict(prompt=ids,images=[]))).hexdigest()
            if logical not in refs:raise ValueError('EFFECT_API_WORKER_PROMPT_JOIN_FAILED')
            if changed.get('prompt_token_ids')!=ids:raise ValueError('EFFECT_FAULT_PROMPT_CHANGED')
            base_text=normal.get('text',normal.get('message',{}).get('content'))
            fault_text=changed.get('text',changed.get('message',{}).get('content'))
            if not isinstance(base_text,str) or not isinstance(fault_text,str):raise ValueError('EFFECT_ANSWER_TEXT_REQUIRED')
            answers.append(dict(question_id=question['id'],logical_request=logical,base_text=base_text,fault_text=fault_text,
                answer_review=answer_review(fault_text,question['expected_answer'],changed.get('finish_reason'))))
            if self.visual:answers[-1]['image_identity']=normal['image_identity']
        record=assemble(mechanism=self.mechanism,owner=self.owner,implementation_sha256=self.implementation,
            deployment_sha256=self.deployment,workers=workers,question_manifest=self.questions,answers=answers,
            sampler=self.sampler,service_context=self.service_context,prompt_logprobs=dict(api_supported=True if self.prompt_scores else None,
                primary_method='COMPLETIONS_PROMPT_LOGPROBS' if 'fault' in self.prompt_scores else 'WORKER_REFERENCE_FORCED_DECODE',
                fault_unavailable=self.fault_prompt_limitation,
                phases=self.prompt_scores,decode_method='WORKER_REFERENCE_FORCED_DECODE',
                limitation='Prompt-logprob scoring uses prefill; decode-only effects require the separate real decode statistics'))
        record['cycle_index']=getattr(self.session,'effect_cycle',None)
        from tools.effect_recovery_protocol import protocol
        record['recovery_protocol']=protocol(self.session)
        # Preserve the exact read-only replies, not a range reconstructed from
        # a later source revision. This adds evidence without another RPC.
        record['product_capabilities']=deepcopy(self.product_capabilities)
        if self.api_prompt_policy is not None:
            from .effect_8k_scoring import annotate
            annotate(record)
            record['prompt_logprobs']['api_supported']=False
            record['prompt_logprobs']['limitation']=self.api_prompt_policy['reason']
        record['worker_identity']=self.session.worker_identity
        record['request_timings']={phase:reply.get('request_timings') for phase,reply in self.replies.items()}
        if 'nonfinite_logits' in self.replies['fault']:
            boundary=self.replies['fault']['nonfinite_logits']
            from .nonfinite_effect import join_scalar_rows
            record['nonfinite_positions']=join_scalar_rows(workers,boundary,steps=len(self.questions['questions'])*self.questions['generation_tokens'])
            record['first_nonfinite_boundaries']=boundary
            record['nonfinite_statistics_policy']='COUNTS_AND_FIRST_OBSERVED_MODULE; NLL_KL_UNAVAILABLE'
        return write(self.output,record)
