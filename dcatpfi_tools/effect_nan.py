"""Isolated NaN diagnostic. Never modify shared logits or return fabricated counts."""
from .effect_distribution import NAN, require, vocabulary
from .effect_sampling import Sampling
from .effects.rows import _v1, _v2


class NanOperand:
    # No finite logit budget. These fields distinguish this diagnostic from
    # a bounded effect in the existing Worker receipt.
    cap = gain = None
    rare = ()
    pool = {}

    def __init__(self,kind,name,level,tokenizer,width,eos,cached=None):
        require(name==NAN and level=='high','EFFECT_NAN_MODE')
        self.width=width
        self.usable,_=vocabulary(tokenizer,width,eos,check_rare=False)
        self.eos=tuple(sorted({i for i in (*eos,getattr(tokenizer,'eos_token_id',None))
                               if type(i) is int and 0<=i<width}))
        self.mask=None

    def prepare(self,x,rows):
        import torch
        require(x.ndim==2 and x.shape==(len(rows),self.width) and
                x.dtype in (torch.float32,torch.float16,torch.bfloat16),'EFFECT_FULL_LOGITS')
        if self.mask is None or self.mask.device!=x.device:
            self.mask=torch.tensor([i in self.usable for i in range(self.width)],
                                   dtype=torch.bool,device=x.device)
        active=torch.tensor([r is not None for r in rows],dtype=torch.bool,device=x.device)
        live=torch.isfinite(x) & self.mask
        # Per-request stop columns remain protected even before min_tokens.
        for i,row in enumerate(rows):
            if row is not None and row.reserved:
                live[i,list(row.reserved)]=False
        pre=torch.isnan(x).sum(1)
        pos=torch.isposinf(x).sum(1)
        neg=torch.isneginf(x).sum(1)
        valid=active & (pre==0) & (pos==0) & (live.sum(1)>=2)
        for i,row in enumerate(rows):
            if row is not None and row.termination:
                stop=x[i,list(row.termination)].amax()
                best=x[i].masked_fill(~live[i],-torch.inf).amax()
                valid[i] &= stop<best-0.5
        # A single ordinary finite content score per eligible row. The
        # framework still owns all penalties, token selection and output.
        pick=x.masked_fill(~live,-torch.inf).argmax(1,keepdim=True)
        before=x.gather(1,pick)
        private=x.clone()
        private.scatter_(1,pick,torch.where(valid[:,None],torch.full_like(before,torch.nan),before))
        observed=torch.isnan(private).sum(1)
        v,n,p,m=map(int,torch.stack([valid.sum(),pre.sum(),pos.sum(),neg.sum()]).tolist())
        require(private.data_ptr()!=x.data_ptr() and torch.equal(observed,pre+valid.long()),
                'EFFECT_NAN_COPY')
        return private,observed,dict(changed=v,changed_scores=v,original_nan=n,
                                     original_posinf=p,original_neginf=m)


class _VerificationOperand(NanOperand):
    """Mark observed changes on target rows. Reconcile only the returned prefix."""
    def __init__(self,kind,name,level,tokenizer,width,eos,cached=None):
        from .effect_channels import Channels
        super().__init__(kind,name,level,tokenizer,width,eos,cached)
        self.channels = Channels(tokenizer, False, None)

    def apply(self, logits, rows, *, detail):
        import torch
        if not rows:
            return logits,0,0
        private, observed, counts = self.prepare(logits, rows)
        changed = (observed - torch.isnan(logits).sum(1)).tolist()
        detail.update((i,(n,0,0)) for i,n in enumerate(changed) if n)
        return private,counts['changed'],counts['changed_scores']


class SpeculativeNan(Sampling):
    """Use the MRv2 target boundary only, never the assistant or draft logits."""
    factory = _VerificationOperand

    def observation(self):
        return dict(decision='target_input' if self.counts['changed_scores'] else 'unobserved',
                    native='unobserved', native_flag_known=False)


class _Call:
    """Only installed on this Runner. Delegate state reads and request methods."""
    __slots__=('session',)

    def __init__(self,session):
        self.session=session

    def __getattr__(self,key):
        return getattr(self.session.sampler,key)

    def __call__(self,*args,**kwargs):
        return self.session.call(*args,**kwargs)


class NanSampling(Sampling):
    factory=NanOperand

    def __init__(self,*args):
        super().__init__(*args)
        sampler, self.book = self.runtime.nan_boundaries()
        self.active_sampler = _Call(self)
        self.handoff = None
        if self.book is not None:
            self.methods.append((self.book, self._book))
        self.methods.append((sampler, None))

    def _sample(self,base,*args,**kw):
        # Observe the real inner sample entry. Never inject a second time.
        probe=getattr(self.local,'probe',None)
        if probe is not None:
            try:
                x=self.runtime.score.bind(*args,**kw).arguments['logits']
                self._compare('decision',x.isnan().sum(1),probe)
            except Exception:
                self.counts['decision_unavailable']+=1
        return base(*args,**kw)

    def _compare(self,key,actual,expected):
        import torch
        if actual is None:
            self.counts[key+'_absent']+=1
        elif actual.shape!=expected.shape or not torch.equal(actual.long(),expected):
            self.counts[key+'_mismatch']+=1
        else:
            self.counts[key+'_verified']+=1
            self.counts[key+'_nans']+=int(actual.sum().item())

    def _native_flag(self):
        if self.kind=='MRv2':
            return getattr(self.sampler,'compute_nans',None)
        # The v1 bookkeeping method reads vllm.envs at the point of use.
        import sys
        return getattr(sys.modules.get('vllm.envs'),'VLLM_COMPUTE_NANS_IN_LOGITS',
                       getattr(self.sampler,'compute_nans',None))

    def _native(self,actual,expected):
        try:
            enabled=self._native_flag()
            if enabled is False:
                self.counts['statistics_disabled']+=1
                if actual is not None:
                    self.counts['native_mismatch']+=1
                return
            if enabled is not True:
                self.counts['statistics_unknown']+=1
            self._compare('native',actual,expected)
        except Exception:
            self.counts['native_unavailable']+=1

    def observation(self):
        c=self.counts
        def stage(name):
            if c[name+'_mismatch']:
                return 'mismatch'
            if not c['calls']:
                return 'unobserved'
            if name=='native' and c['statistics_disabled']:
                return 'disabled' if c['statistics_disabled']==c['calls'] else 'mixed'
            if c[name+'_absent'] or c[name+'_unavailable']:
                return 'absent'
            if c[name+'_verified']!=c['calls']:
                return 'incomplete'
            if c[name+'_nans']!=c['original_nan']+c['changed_scores']:
                return 'mismatch'
            return 'verified' if c['changed_scores'] else 'no_change'
        return dict(decision=stage('decision'),native=stage('native'),
                    native_flag_known=bool(c['calls'] and not c['statistics_unknown']))

    def _context(self,frame,args,kwargs):
        require(self.handoff is None,'EFFECT_NAN_PENDING')
        if self.kind=='MRv2':
            x,batch=args
            require(not kwargs and frame[0] is batch,'EFFECT_NAN_BATCH')
            if self.sampler.get_logprobs_dims(batch.idx_mapping_np) is not None:
                return None
            params={k:getattr(batch,k) for k in (
                'idx_mapping_np','expanded_idx_mapping','idx_mapping','expanded_local_pos')}
            params['pos']=batch.positions[batch.logits_indices]
            rows=_v2(self.sampler,batch,params,self.seed,self.guard)
        else:
            require(not args and set(kwargs)=={'logits','sampling_metadata'},'EFFECT_NAN_ARGUMENT')
            x,metadata=kwargs['logits'],kwargs['sampling_metadata']
            if getattr(metadata,'max_num_logprobs',None) is not None or getattr(
                    metadata,'logprob_token_ids',None):
                return None
            rows=_v1(self.runner,metadata,self.tail,self.seed,self.guard)
            require(len(rows)==self.runtime.input_batch.num_reqs,'EFFECT_NAN_CROP')
        return x,rows

    def call(self,*args,**kwargs):
        frame=getattr(self.local,'frame',None)
        if frame is None or frame[1] or self.reason:
            return self.sampler(*args,**kwargs)
        frame[1]=True
        try:
            context=self._context(frame,args,kwargs)
            if context is not None:
                original,rows=context
                if not any(rows):
                    self.counts['empty_or_discarded']+=1
                    context=None
            else:
                self.counts['skipped_logprobs']+=1
            if context is not None:
                copy,expected,counts=self.algorithm.prepare(original,rows)
                active=sum(r is not None for r in rows)
                self.record_rows(rows)
                self.counts.update(calls=1,eligible=active,skipped=len(rows)-active,
                                   unchanged=active-counts['changed'],**counts)
                if self.kind=='MRv2':
                    args=(copy,args[1])
                else:
                    kwargs=dict(kwargs,logits=copy)
        except Exception as exc:
            self.reason=str(exc) if str(exc).startswith('EFFECT_') else type(exc).__name__
            context=None
        if context is None:
            return self.sampler(*args,**kwargs)
        self.local.probe=expected
        try:
            result=self.sampler(*args,**kwargs)
        except Exception:
            self.counts['native_exception']+=1
            self.reason='EFFECT_NAN_NATIVE_EXCEPTION'
            raise
        finally:
            self.local.probe=None
        if self.kind=='MRv2':
            self._native(getattr(result,'num_nans',None),expected)
        else:
            with self.lock:
                self.pending+=1
                self.handoff=(original,copy,expected,result,tuple(self.runtime.input_batch.req_ids))
        return result

    def _book(self,base,*args,**kw):
        # MRv1 counts later using the caller's untrimmed tensor. Only the
        # same output, requests and prefix view may borrow this step's copy.
        with self.lock:
            transfer=self.handoff
            self.handoff=None
        if transfer is None:
            return base(*args,**kw)
        original,copy,expected,sampled,requests=transfer
        try:
            values=self.book.bind(*args,**kw)
            data=values.arguments
            full=data['logits']
            if not (data['sampler_output'] is sampled and data['spec_decode_metadata'] is None
                    and tuple(self.runtime.input_batch.req_ids)==requests and full is not None
                    and full.data_ptr()==original.data_ptr() and full.stride()==original.stride()
                    and full.dtype==original.dtype and full.device==original.device
                    and full[:len(requests)].shape==original.shape):
                self.reason='EFFECT_NAN_HANDOFF'
                return base(*args,**kw)
            data['logits']=copy
            result=base(*values.args,**values.kwargs)
            try:
                mapping,actual=result[:2]
                if actual is None and mapping and set(mapping)==set(requests):
                    actual=expected.new_tensor([mapping[k] for k in requests])
            except Exception:
                self.counts['native_unavailable']+=1
            else:
                self._native(actual,expected)
            return result
        finally:
            with self.lock:
                self.pending-=1
