"""Acceptance-only float64 semantics, separate from strict byte evidence.

Inputs are producer values and independently computed device stages. These
bounds never apply to write/consumer/recovery hashes. No production transform
is imported here. Large parameter matrices are reviewed in bounded chunks.
"""
from dataclasses import dataclass
import torch


@dataclass
class ReferenceValue:
    value: torch.Tensor
    semantics: dict

    def reshape_slice(self, count, target):
        return ReferenceValue(self.value[:count].reshape_as(target), self.semantics)


def ulp32(value):
    x=value.float()
    return torch.maximum((torch.nextafter(x,torch.full_like(x,float('inf'))).double()-x.double()).abs(),
                         (torch.nextafter(x,torch.full_like(x,float('-inf'))).double()-x.double()).abs())


def require(value, code):
    if not bool(value):raise ValueError('B3_SEMANTIC_'+code)


def uniform(producer, ideal_scale, scale, normalized, code, *, lo, hi, rounding='nearest'):
    require(rounding in ('nearest','floor') and type(lo) is int and type(hi) is int and lo<hi,'SCOPE')
    x,ideal_scale,scale,n,c=[v.detach().cpu().double() for v in (producer,ideal_scale,scale,normalized,code)]
    require(all(bool(torch.isfinite(v).all()) for v in (x,ideal_scale,scale,n,c)),'FINITE_SCOPE')
    require((ideal_scale>=0).all() and (scale>=0).all(),'SCALE_SIGN')
    require(((scale-ideal_scale).abs()<=2*ulp32(ideal_scale)).all(),'SCALE_2_ULP')
    ideal=(x/torch.where(ideal_scale==0,torch.ones_like(ideal_scale),ideal_scale)).clamp(lo,hi)
    n=n.clamp(lo,hi);bound=4*ulp32(ideal)
    require(((n-ideal).abs()<=bound).all(),'NORMALIZED_4_ULP')
    discrete=lambda v:(v.round() if rounding=='nearest' else v.floor()).clamp(lo,hi)
    require(torch.equal(c,discrete(n)),'DEVICE_CODE')
    difference=(c-discrete(ideal)).abs();changed=difference!=0
    require((difference<=1).all(),'ONE_LEVEL')
    distance=(ideal-(ideal.floor()+.5)).abs() if rounding=='nearest' else (ideal-ideal.round()).abs()
    require((~changed | (distance<=bound)).all(),'ROUNDING_BOUNDARY')
    return dict(status='SEMANTIC_SCOPE_PASSED',schema='dcat.b3.semantic.v1',scope='uniform_integer',
                reference_dtype='CPU_float64',scale_ulp_limit=2,normalized_ulp_limit=4,
                quantization_level_limit=1,rounding=rounding,lo=lo,hi=hi,
                elements=x.numel(),boundary_differences=int(changed.sum()),byte_gate_satisfied=False)


def fp8(producer, ideal_scale, scale, normalized, nearest, coarse, *, stages):
    x,s,actual_s,n,near,out=[v.detach().cpu().double() for v in (producer,ideal_scale,scale,normalized,nearest,coarse)]
    require(all(bool(torch.isfinite(v).all()) for v in (x,s,actual_s,n,near,out)),'FINITE_SCOPE')
    require((s>=0).all() and (actual_s>=0).all(),'SCALE_SIGN')
    require(((actual_s-s).abs()<=2*ulp32(s)).all(),'SCALE_2_ULP')
    ideal=(x/torch.where(s==0,torch.ones_like(s),s)).clamp(-448,448)
    bound=4*ulp32(ideal);require(((n-ideal).abs()<=bound).all(),'NORMALIZED_4_ULP')
    fields={'log','exponent','quantum','ratio','nearest_code','coarse_log','coarse_exponent','coarse_quantum','coarse_ratio','coarse_code'}
    require(set(stages)==fields,'FP8_STAGES_REQUIRED')
    v={k:a.detach().cpu().double() for k,a in stages.items()}
    require(all(bool(torch.isfinite(a).all()) for a in v.values()),'FP8_STAGE_FINITE')
    deviations={};boundaries=0;boundary_mask=torch.zeros_like(n,dtype=torch.bool)
    def arithmetic(name,actual,expected,limit):
        require(((actual-expected).abs()<=limit*ulp32(expected)).all(),'FP8_'+name+'_ULP')
        deviations[name]=dict(ulp_limit=limit,max_ulp=float(((actual-expected).abs()/ulp32(expected)).max()))
    def rounding(name,actual,input_value,ideal_input,mode):
        nonlocal boundaries,boundary_mask
        rounded=lambda z:z.round() if mode=='nearest' else z.floor()
        require(torch.equal(actual,rounded(input_value)),'FP8_'+name+'_CODE')
        difference=(actual-rounded(ideal_input)).abs()
        require((difference<=1).all(),'FP8_'+name+'_ONE_LEVEL')
        threshold=ideal_input.floor()+.5 if mode=='nearest' else ideal_input.round()
        require(((difference==0)|((ideal_input-threshold).abs()<=4*ulp32(ideal_input))).all(),'FP8_'+name+'_BOUNDARY')
        boundaries+=int((difference!=0).sum())
        boundary_mask|=difference!=0
    # log2/pow on this NPU can differ from exact powers by a fraction of an
    # FP32 ULP. Review each real device stage against float64 instead of
    # incorrectly requiring its floating output to be an exact lattice value.
    log=n.abs().clamp_min(2.**-6).log2()
    arithmetic('LOG2',v['log'],log,4);rounding('EXPONENT',v['exponent'],v['log'],log,'floor')
    arithmetic('POW',v['quantum'],2.**(v['exponent']-3),2)
    ratio=n.abs()/v['quantum'];arithmetic('DIV',v['ratio'],ratio,4)
    rounding('NEAREST',v['nearest_code'],v['ratio'],ratio,'nearest')
    arithmetic('NEAREST_MUL',near,(v['nearest_code']*v['quantum']).clamp_max(448),2)
    log2=near.clamp_min(2.**-6).log2()
    arithmetic('COARSE_LOG2',v['coarse_log'],log2,4)
    rounding('COARSE_EXPONENT',v['coarse_exponent'],v['coarse_log'],log2,'floor')
    arithmetic('COARSE_POW',v['coarse_quantum'],2.**(v['coarse_exponent']-1),2)
    ratio2=near/v['coarse_quantum'];arithmetic('COARSE_DIV',v['coarse_ratio'],ratio2,4)
    rounding('COARSE_FLOOR',v['coarse_code'],v['coarse_ratio'],ratio2,'floor')
    arithmetic('COARSE_MUL',out,n.sign()*v['coarse_code']*v['coarse_quantum'],2)
    require((out.abs()<=448+2*ulp32(torch.tensor(448.))).all(),'FP8_SATURATION')
    return dict(status='SEMANTIC_SCOPE_PASSED',schema='dcat.b3.semantic.v1',scope='fp8_coarse',
                reference_dtype='CPU_float64',scale_ulp_limit=2,normalized_ulp_limit=4,
                stage_ulp_limit=4,stage_lattice_neighbors=1,elements=x.numel(),stage_reviews=deviations,
                rounding_boundary_events=boundaries,boundary_differences=int(boundary_mask.sum()),byte_gate_satisfied=False)


def precision(producer,scale,normalized,code):
    # A scalar reduction is read once; stage tensors are copied per 1M elements.
    x=producer.detach();maximum=torch.tensor(0.,dtype=torch.float64)
    for start in range(0,x.numel(),1024*1024):
        maximum=torch.maximum(maximum,x.reshape(-1)[start:start+1024*1024].cpu().double().abs().amax())
    ideal=maximum/7
    reports=[]
    for start in range(0,x.numel(),1024*1024):
        stop=start+1024*1024
        reports.append(uniform(x.reshape(-1)[start:stop],ideal,scale,
                               normalized.reshape(-1)[start:stop],code.reshape(-1)[start:stop],lo=-7,hi=7))
    result=dict(reports[0]);result.update(scope='generic_precision',elements=x.numel(),
        boundary_differences=sum(r['boundary_differences'] for r in reports),chunk_elements=1024*1024)
    return result


def dequantized(report,code,scale,result):
    """Check the final multiply/cast using the independently reviewed code."""
    c,s,out=[v.detach().cpu().double() for v in (code,scale,result)]
    exact=c*s;require(torch.isfinite(exact).all() and torch.isfinite(out).all(),'OUTPUT_FINITE')
    if result.dtype==torch.int8:
        error=2*ulp32(exact)
        lower=(exact-error).round().clamp(-128,127);upper=(exact+error).round().clamp(-128,127)
        require(((out==lower)|(out==upper)).all(),'INT8_FINAL_ROUNDING_BOUNDARY')
        report=dict(report,output_scope='int8_final_round_clamp',multiply_fp32_ulp_limit=2)
    else:
        rounded=exact.to(result.dtype)
        a=(torch.nextafter(rounded,torch.full_like(rounded,float('inf'))).double()-rounded.double()).abs()
        b=(torch.nextafter(rounded,torch.full_like(rounded,float('-inf'))).double()-rounded.double()).abs()
        require(((out-exact).abs()<=torch.maximum(a,b)).all(),'OUTPUT_ONE_DTYPE_ULP')
        report=dict(report,output_scope=str(result.dtype),output_ulp_limit=1)
    return report


def record_valid(record):
    if isinstance(record,dict) and record.get('scope')=='head_reverse32':
        return (record.get('schema')=='dcat.b3.semantic.v1' and record.get('status')=='SEMANTIC_SCOPE_PASSED' and
            record.get('reference_dtype')=='CPU_float64' and record.get('dot_accumulator_unit_roundoff')==2.**-24 and
            record.get('dot_gamma')=='k*u/(1-k*u)' and record.get('dot_final_rounding')=='BF16_RNE_INTERVAL' and
            type(record.get('dot_max_terms')) is int and 1<=record['dot_max_terms']<=160 and
            type(record.get('dot_max_bound_ratio')) in (float,int) and 0<=record['dot_max_bound_ratio']<=1 and
            record.get('addition')=='EXACT_BF16_BITS' and record.get('mantissa')=='EXACT_SIGN_EXPONENT_BITS' and
            record.get('parts')==32 and record.get('order')=='reverse' and record.get('byte_gate_satisfied') is False and
            type(record.get('elements')) is int and record['elements']>0)
    return (isinstance(record,dict) and record.get('schema')=='dcat.b3.semantic.v1' and
            record.get('status')=='SEMANTIC_SCOPE_PASSED' and record.get('reference_dtype')=='CPU_float64' and
            record.get('scope') in ('uniform_integer','fp8_coarse','generic_precision') and
            record.get('scale_ulp_limit')==2 and record.get('normalized_ulp_limit')==4 and
            record.get('byte_gate_satisfied') is False and type(record.get('elements')) is int and record['elements']>0)
