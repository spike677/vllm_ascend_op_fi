"""Test-only hooks on real model/logits/sampler modules, outside fault lifecycle.

Default operation is read-only. Explicit teacher-forcing runs return reference
sample IDs to the test scheduler, preserving real decode and B8 scheduling.
They must not request API sample logprobs (those would describe another token).
"""
import copy
from .effect_raw import WorkerStatistics,token_sha,tensor_sha,canonical


class ModelEffectObserver:
    def __init__(self,runner,*,owner,rank,maximum_bytes=134217728,hit_reader=None,request_hidden=False):
        self.runner=runner;self.owner=owner;self.rank=rank
        self.statistics=WorkerStatistics(owner=owner,rank=rank,maximum_bytes=maximum_bytes)
        self.hooks=[];self.phase=None;self.reference={};self.prompts={};self.phases=[];self.pending=None
        self.hit_reader=hit_reader
        self.image_inputs={}
        self.request_hidden=request_hidden

    def install(self,model,logits_processor,sampler):
        if self.hooks:raise ValueError('EFFECT_OBSERVER_ALREADY_INSTALLED')
        try:
            self.hooks.append(model.register_forward_hook(self.hidden))
            self.hooks.append(logits_processor.register_forward_hook(self.logits))
            self.hooks.append(sampler.register_forward_hook(self.sample))
        except BaseException:
            self.close();raise

    def begin(self,phase,*,teacher_forcing=False):
        if self.phase is not None:raise ValueError('EFFECT_PHASE_ALREADY_ACTIVE')
        if not isinstance(phase,str) or not phase:raise ValueError('EFFECT_PHASE_REQUIRED')
        if teacher_forcing and not self.reference:raise ValueError('EFFECT_REFERENCE_REQUIRED')
        self.phase=phase;self.teacher_forcing=teacher_forcing
        self.current=dict(phase=phase,teacher_forcing=teacher_forcing,hidden=[],logits=[],samples=[])
        self.current.update(hidden_calls=[],hit_observations=[])
        if self.hit_reader:self.hit_reader.begin()

    def identities(self,rows):
        ids=list(self.runner.input_batch.req_ids)
        if len(ids)!=rows or len(set(ids))!=rows:raise ValueError('EFFECT_LOGITS_ROW_JOIN_UNPROVEN')
        result=[]
        for rid in ids:
            req=self.runner.requests[rid]
            prompt=list(req.prompt_token_ids);generated=list(req.output_token_ids)
            # Image IDs are part of the join, so equal text with different images
            # cannot borrow a reference continuation.
            features=getattr(req,'mm_features',None) or []
            runtime_images=[str(f.identifier) for f in features]
            image_key=(rid,tuple(runtime_images))
            if features and image_key not in self.image_inputs:
                from .effect_visual import feature_content_identity
                self.image_inputs[image_key]=[feature_content_identity(f) for f in features]
            images=self.image_inputs.get(image_key,[])
            import hashlib
            logical=hashlib.sha256(canonical(dict(prompt=prompt,images=images))).hexdigest()
            if self.phase=='baseline':self.prompts[logical]=dict(prompt_token_ids=prompt,image_identifiers=images)
            if self.teacher_forcing:
                if generated!=self.reference.get(logical,[])[:len(generated)]:
                    raise ValueError('EFFECT_FORCED_PREFIX_MISMATCH')
                params=req.sampling_params
                if getattr(params,'logprobs',None) is not None:
                    raise ValueError('EFFECT_FORCED_API_SAMPLE_LOGPROBS_FORBIDDEN')
            result.append(dict(request_id=rid,logical_request=logical,position=len(generated),
                               image_identifiers=images,
                               runtime_image_identifiers=runtime_images,
                               external_request_id=getattr(req,'external_req_id',None),
                               prefix_sha256=token_sha(prompt+generated)))
        if len({r['logical_request'] for r in result})!=rows:
            raise ValueError('EFFECT_DUPLICATE_PROMPT_JOIN_AMBIGUOUS')
        return result

    def hidden(self,module,args,output):
        if self.phase is None:return
        import torch
        values=[output] if torch.is_tensor(output) else list(output) if isinstance(output,(tuple,list)) else []
        from dcatpfi_effect._vendor.nonfinite_effect import counts
        self.current['hidden'].append([dict(shape=list(x.shape),dtype=str(x.dtype),
            sha256=tensor_sha(x),nonfinite=counts(x)) for x in values if torch.is_tensor(x)])
        self.current['hidden_calls'].append(dict(
            requests=[dict(logical_request=i['logical_request'],generation_position=i['position']) for i in self.identities(len(self.runner.input_batch.req_ids))],
            tensors=self.current['hidden'][-1]))
        if self.request_hidden:
            identities=self.identities(len(self.runner.input_batch.req_ids))
            tensors=[x for x in values if torch.is_tensor(x)];rows=[];offset=0
            for identity in identities:
                req=self.runner.requests[identity['request_id']]
                prompt=len(req.prompt_token_ids);position=identity['position']
                if identity['image_identifiers'] or not 0<=position<4:
                    raise ValueError('EFFECT_REQUEST_HIDDEN_TEXT_FOUR_POSITIONS_ONLY')
                n=prompt if position==0 else 1
                rows.append(dict(logical_request=identity['logical_request'],generation_position=position,
                    prompt_length=prompt,offset=offset,count=n,tensors=[]));offset+=n
            if not tensors or any(x.ndim!=2 or x.shape[0]!=offset for x in tensors):
                raise ValueError('EFFECT_REQUEST_FULL_HIDDEN_INTERVAL_UNPROVEN')
            for row in rows:
                for x in tensors:
                    part=x[row['offset']:row['offset']+row['count']]
                    row['tensors'].append(dict(shape=list(part.shape),dtype=str(part.dtype),sha256=tensor_sha(part),nonfinite=counts(part)))
            self.current['hidden_calls'][-1]['request_tensors']=rows

    def logits(self,module,args,output):
        if self.phase is None:return
        import torch
        if not torch.is_tensor(output) or output.ndim!=2:raise ValueError('EFFECT_LOGITS_MATRIX_REQUIRED')
        identities=self.identities(output.shape[0]);self.pending=identities
        if self.hit_reader and getattr(self.hit_reader,'capture_stage','logits')=='logits':
            try:observation=self.hit_reader.read(identities)
            except ValueError as error:
                # Missing observation proof invalidates the review; it must not
                # turn a read-only event join into a model execution failure.
                observation=dict(status='SITE_EVENT_OBSERVATION_FAILED',reason=str(error),hits=[])
            self.current['hit_observations'].append(observation)
        from dcatpfi_effect._vendor.nonfinite_effect import counts
        for i,identity in enumerate(identities):
            key=identity['logical_request']+':'+str(identity['position']);v=output[i]
            if self.phase=='baseline':
                if not torch.isfinite(v).all():raise ValueError('EFFECT_BASELINE_NONFINITE')
                token=int(v.argmax().item())
                self.statistics.baseline(key,v,prefix_sha256=identity['prefix_sha256'],reference_token=token)
                self.current['logits'].append(dict(identity,sha256=tensor_sha(v),nonfinite=counts(v)))
            else:
                if key not in self.statistics.saved:
                    # Association failure is a failed evidence check, not a
                    # reason to kill the inference engine inside a Torch hook.
                    # Preserve the actual identity and baseline candidates for
                    # the controller; never substitute a neighbouring row.
                    self.current.setdefault('observation_errors',[]).append(dict(
                        reason='EFFECT_BASELINE_POSITION_MISSING',identity=identity,
                        baseline_prompts=self.prompts))
                    self.current['logits'].append(dict(identity,sha256=tensor_sha(v),nonfinite=counts(v),
                        statistics=dict(status='UNAVAILABLE_BASELINE_POSITION_MISSING')))
                    continue
                row=self.statistics.compare(key,v,phase=self.phase,prefix_sha256=identity['prefix_sha256'])
                self.current['logits'].append(dict(identity,**row))

    def sample(self,module,args,output):
        if self.phase is None:return
        import torch
        sampled=getattr(output,'sampled_token_ids',None)
        if self.pending is None or not torch.is_tensor(sampled) or list(sampled.shape)!=[len(self.pending),1]:
            raise ValueError('EFFECT_SAMPLER_ROW_JOIN_UNPROVEN')
        if self.hit_reader and getattr(self.hit_reader,'capture_stage','logits')=='sampler':
            try:observation=self.hit_reader.read(self.pending)
            except ValueError as error:observation=dict(status='SITE_EVENT_OBSERVATION_FAILED',reason=str(error),hits=[])
            self.current['hit_observations'].append(observation)
        new=sampled.clone() if self.teacher_forcing else sampled
        for i,identity in enumerate(self.pending):
            token=int(sampled[i,0].item());logical=identity['logical_request'];pos=identity['position']
            if self.phase=='baseline':
                values=self.reference.setdefault(logical,[])
                if pos!=len(values):raise ValueError('EFFECT_REFERENCE_POSITION_GAP')
                values.append(token)
                key=logical+':'+str(pos)
                vector,prefix,_=self.statistics.saved[key]
                self.statistics.saved[key]=(vector,prefix,token)
            if self.teacher_forcing:
                values=self.reference[logical]
                if pos>=len(values):raise ValueError('EFFECT_REFERENCE_POSITION_MISSING')
                new[i,0]=values[pos]
            self.current['samples'].append(dict(identity,natural_sample_token_id=token,
                scheduler_token_id=int(new[i,0].item()),reference_forced=self.teacher_forcing))
        self.pending=None
        if self.teacher_forcing:
            result=copy.copy(output);result.sampled_token_ids=new;return result

    def end(self):
        if self.phase is None or self.pending is not None:raise ValueError('EFFECT_PHASE_INCOMPLETE')
        if not self.current['hidden'] or not self.current['logits'] or not self.current['samples']:
            raise ValueError('EFFECT_REAL_CALLS_REQUIRED')
        canonical(self.current);self.phases.append(self.current);self.phase=None
        return self.current

    def close(self):
        for handle in reversed(self.hooks):handle.remove()
        self.hooks=[];self.pending=None;self.phase=None
        scalar=self.statistics.close()
        return dict(schema='dcat.effect_raw.worker.v1',owner=self.owner,rank=self.rank,
            references={k:dict(token_ids=v,sha256=token_sha(v),**self.prompts[k]) for k,v in self.reference.items()},
            phases=self.phases,full_logits_persisted=False,retained_tensor_bytes=scalar['retained_tensor_bytes'])
