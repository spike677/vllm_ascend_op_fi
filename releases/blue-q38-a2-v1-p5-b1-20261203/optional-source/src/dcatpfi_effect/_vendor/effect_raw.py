"""Unthresholded effect statistics. Full vectors stay in bounded Worker RAM only.

This module observes inference and constructs test requests. It neither installs
a fault nor changes admission, sampling, the mechanism, or its lifecycle.
"""
import hashlib,json,math
from difflib import SequenceMatcher


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def token_sha(ids):
    if type(ids) is not list or not ids or any(type(i) is not int or i<0 for i in ids):
        raise ValueError('REFERENCE_TOKEN_IDS_REQUIRED')
    return hashlib.sha256(canonical(ids)).hexdigest()


def teacher_forcing_request(prompt_ids,reference_ids,*,max_context,model='acceptance'):
    token_sha(prompt_ids);token_sha(reference_ids)
    if len(prompt_ids)+len(reference_ids)>max_context:
        raise ValueError('TEACHER_FORCING_OUTSIDE_VALIDATED_CONTEXT')
    return dict(model=model,prompt=prompt_ids+reference_ids,temperature=0,seed=42,
        max_tokens=1,min_tokens=1,ignore_eos=True,prompt_logprobs=1,
        return_token_ids=True,stream=False)


def prompt_nll(choice,prompt_ids,reference_ids):
    expected=prompt_ids+reference_ids
    if choice.get('prompt_token_ids')!=expected:
        raise ValueError('TEACHER_FORCING_PREFIX_IDENTITY_MISMATCH')
    values=choice.get('prompt_logprobs')
    if not isinstance(values,list) or len(values)!=len(expected):
        raise ValueError('TEACHER_FORCING_ALL_POSITIONS_REQUIRED')
    result=[]
    for index,token in enumerate(reference_ids,start=len(prompt_ids)):
        row=values[index]
        item=row.get(str(token),row.get(token)) if isinstance(row,dict) else None
        lp=item.get('logprob') if isinstance(item,dict) else None
        if type(lp) not in (float,int) or not math.isfinite(lp):
            raise ValueError('TEACHER_FORCING_FINITE_ACTUAL_TOKEN_LOGPROB_REQUIRED')
        result.append(dict(position=index-len(prompt_ids),token_id=token,nll=-float(lp)))
    return dict(method='COMPLETIONS_PROMPT_LOGPROBS',reference_sha256=token_sha(reference_ids),positions=result)


def tensor_sha(tensor):
    import torch
    v=tensor.detach().cpu().contiguous()
    return hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def distribution_statistics(base,fault,*,reference_token,topk=5,same_prefix=True):
    """Full-vocabulary statistics, not statistics estimated from API top-k."""
    import torch
    from dcatpfi_effect._vendor.nonfinite_effect import counts
    if base.ndim!=1 or fault.shape!=base.shape or base.numel()==0:
        raise ValueError('EFFECT_FULL_VOCAB_VECTOR_REQUIRED')
    if type(reference_token) is not int or not 0<=reference_token<base.numel():
        raise ValueError('EFFECT_REFERENCE_TOKEN_OUTSIDE_VOCAB')
    if type(topk) is not int or not 0<topk<=base.numel():raise ValueError('EFFECT_TOPK_INVALID')
    bc,fc=counts(base),counts(fault)
    result=dict(base_sha256=tensor_sha(base),fault_sha256=tensor_sha(fault),
        base_nonfinite=bc,fault_nonfinite=fc,reference_token_id=reference_token,
        same_prefix=bool(same_prefix),vocabulary_size=base.numel(),topk=topk,
        kl_base_fault=None,js=None,base_entropy=None,fault_entropy=None,
        base_nll=None,fault_nll=None,top1_equal=None,baseline_token_fault_rank=None,
        topk_overlap=None,relative_l2=None,max_abs_difference=None,
        effect_grade=None,full_logits_persisted=False)
    if any(c[k] for c in (bc,fc) for k in ('nan','posinf','neginf')):
        result['statistics_status']='UNAVAILABLE_NONFINITE'
        for label,t in (('base',base),('fault',fault)):
            indices=(~torch.isfinite(t)).nonzero().flatten()
            result[label+'_first_nonfinite_index']=int(indices[0]) if indices.numel() else None
        return result
    b=base.detach().cpu().double();f=fault.detach().cpu().double()
    bl=torch.log_softmax(b,dim=-1);fl=torch.log_softmax(f,dim=-1)
    bp=bl.exp();fp=fl.exp();ml=torch.logaddexp(bl,fl)-math.log(2)
    btop=torch.argsort(b,descending=True,stable=True)[:topk]
    ftop=torch.argsort(f,descending=True,stable=True)[:topk]
    difference=f-b;denom=float(torch.linalg.vector_norm(b))
    result.update(statistics_status='FINITE',
        kl_base_fault=float((bp*(bl-fl)).sum()),
        js=float(((bp*(bl-ml)).sum()+(fp*(fl-ml)).sum())*.5),
        base_entropy=float(-(bp*bl).sum()),fault_entropy=float(-(fp*fl).sum()),
        base_nll=float(-bl[reference_token]) if same_prefix else None,
        fault_nll=float(-fl[reference_token]) if same_prefix else None,
        nll_reason=None if same_prefix else 'FREE_GENERATION_PREFIX_DIVERGED_NOT_TEACHER_FORCING',
        top1_equal=int(btop[0])==int(ftop[0]),
        baseline_token_fault_rank=1+int((f>f[reference_token]).sum()),
        rank_ties='MINIMUM_RANK',topk_ties='STABLE_TOKEN_ID_ORDER',
        topk_overlap=len(set(btop.tolist())&set(ftop.tolist()))/topk,
        relative_l2=float(torch.linalg.vector_norm(difference))/denom if denom else (0.0 if not difference.any() else None),
        relative_l2_reason='ZERO_BASE_NORM' if not denom and difference.any() else None,
        max_abs_difference=float(difference.abs().max()))
    return result


def generation_difference(base_ids,fault_ids,base_text,fault_text):
    token_sha(base_ids);token_sha(fault_ids)
    first=next((i for i,(b,f) in enumerate(zip(base_ids,fault_ids)) if b!=f),None)
    if first is None and len(base_ids)!=len(fault_ids):first=min(len(base_ids),len(fault_ids))
    return dict(base_token_ids=base_ids,fault_token_ids=fault_ids,reference_sha256=token_sha(base_ids),
        first_divergence=first,text_match_ratio=SequenceMatcher(None,base_text,fault_text,autojunk=False).ratio(),
        text_match_definition='SequenceMatcher matching characters, 2*M/(len(base)+len(fault))',
        base_text=base_text,fault_text=fault_text)


def classify_e0(*,injection_closed,baseline,repeat,fault,expected_ranks=(0,1),positions=4):
    """Conservative zero-threshold rule; never assigns E1--E4."""
    if not injection_closed:return dict(effect_status='UNDETERMINED_INJECTION_NOT_CLOSED',formal_pass=False)
    for rows in (baseline,repeat,fault):
        if not isinstance(rows,list) or not rows:raise ValueError('E0_FULL_TRACE_REQUIRED')
        for row in rows:
            if set(row)!={'rank','request','position','hidden_sha256','logits_sha256','all_finite'}:
                raise ValueError('E0_TRACE_SCHEMA_INVALID')
            for key in ('hidden_sha256','logits_sha256'):
                v=row[key]
                if type(v) is not str or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):raise ValueError('E0_FULL_TENSOR_SHA_REQUIRED')
    keys=lambda rows:[(r['rank'],r['request'],r['position']) for r in rows]
    if (keys(baseline)!=keys(repeat) or keys(baseline)!=keys(fault)
        or len(set(keys(baseline)))!=len(baseline)):raise ValueError('E0_TRACE_JOIN_UNPROVEN')
    requests={r['request'] for r in baseline}
    if set(keys(baseline))!={(rank,request,pos) for rank in expected_ranks for request in requests for pos in range(positions)}:
        raise ValueError('E0_ALL_RANKS_AND_POSITIONS_REQUIRED')
    if baseline!=repeat:
        return dict(effect_status='UNDETERMINED_BASELINE_NOISE',effect_grade=None,formal_pass=False)
    if baseline==fault and all(r['all_finite'] is True for r in baseline):
        return dict(effect_status='E0',reason='COMPLETE_HIDDEN_AND_LOGITS_BITWISE_IDENTICAL_TO_REPEATED_BASELINE',formal_pass=False)
    return dict(effect_status='RAW_EFFECT_OBSERVED_UNGRADED',effect_grade=None,formal_pass=False)


class WorkerStatistics:
    """Owner-scoped bounded RAM for comparisons; serialized output is scalar only."""
    def __init__(self,*,owner,rank,maximum_bytes=134217728):
        self.owner=owner;self.rank=rank;self.maximum_bytes=maximum_bytes
        self.saved={};self.bytes=0;self.rows=[]

    def baseline(self,key,logits,*,prefix_sha256,reference_token):
        if key in self.saved:raise ValueError('EFFECT_DUPLICATE_BASELINE_POSITION')
        size=logits.numel()*logits.element_size()
        if self.bytes+size>self.maximum_bytes:raise ValueError('EFFECT_BASELINE_RAM_BUDGET_EXCEEDED')
        self.saved[key]=(logits.detach().cpu().clone(),prefix_sha256,reference_token);self.bytes+=size

    def compare(self,key,logits,*,phase,prefix_sha256):
        if key not in self.saved:raise ValueError('EFFECT_BASELINE_POSITION_MISSING')
        base,prefix,token=self.saved[key]
        row=dict(rank=self.rank,owner=self.owner,key=key,phase=phase,
            statistics=distribution_statistics(base,logits,reference_token=token,
                same_prefix=prefix==prefix_sha256))
        self.rows.append(row);return row

    def close(self):
        self.saved.clear();self.bytes=0
        result=dict(owner=self.owner,rank=self.rank,rows=self.rows,retained_tensor_bytes=0,full_logits_persisted=False)
        canonical(result)  # Fail before writing if anything escaped scalar serialization.
        return result
