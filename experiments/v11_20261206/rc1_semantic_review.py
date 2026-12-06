"""L3 semantics contract for c23; independent of strict trace byte checks."""
UNIFORM={'quant.saturation','quant.activation_requant','quant.requant_path','quant.batch_scale_crowding','quant.rounding_bias','vision.operand_quant','vision.input_quant','comm.allreduce_quant.entry'}
PRECISION={'weight.precision','activation.precision','kv.precision'}


def scope(name):
    if name=='lm_head.accumulation_precision':return 'head_reverse32'
    if name in UNIFORM:return 'uniform_integer'
    if name in PRECISION:return 'generic_precision'
    if name.startswith('kv.key_quant.int4.'):return 'uniform_integer'
    if name.startswith('kv.key_quant.fp8_coarse.'):return 'fp8_coarse'
    return None


def check(name,event,*,required):
    expected=scope(name)
    if not required or not expected or not event['counts']['eligible']:return None
    r=event.get('semantic_reference',{})
    def need(value,code):
        if not value:raise ValueError('L3_SEMANTIC_'+code)
    need(r.get('schema')=='dcat.b3.semantic.v1' and r.get('status')=='SEMANTIC_SCOPE_PASSED','MISSING_OR_FAILED')
    need(r.get('scope')==expected and r.get('reference_dtype')=='CPU_float64','SCOPE')
    need(r.get('byte_gate_satisfied') is False,'BYTE_GATE_SEPARATE')
    need(type(r.get('elements')) is int and r['elements']>0,'ELEMENTS')
    if expected=='head_reverse32':
        need(r.get('dot_accumulator_unit_roundoff')==2.**-24 and r.get('dot_gamma')=='k*u/(1-k*u)' and r.get('dot_final_rounding')=='BF16_RNE_INTERVAL','HEAD_DOT_BOUND')
        need(r.get('dot_max_terms')==160 and type(r.get('dot_max_bound_ratio')) in (int,float) and 0<=r['dot_max_bound_ratio']<=1,'HEAD_DOT_BOUND_RATIO')
        need(r.get('addition')=='EXACT_BF16_BITS' and r.get('mantissa')=='EXACT_SIGN_EXPONENT_BITS','HEAD_BITS')
        need(r.get('parts')==32 and r.get('order')=='reverse','HEAD_ORDER')
        return r
    need(r.get('scale_ulp_limit')==2 and r.get('normalized_ulp_limit')==4,'ULP_LIMIT')
    need(type(r.get('boundary_differences')) is int and 0<=r['boundary_differences']<=r['elements'],'BOUNDARY_COUNT')
    if expected=='fp8_coarse':
        need(r.get('stage_ulp_limit')==4 and r.get('stage_lattice_neighbors')==1,'FP8_STAGES')
        stages=r.get('stage_reviews',{})
        limits={'LOG2':4,'POW':2,'DIV':4,'NEAREST_MUL':2,'COARSE_LOG2':4,'COARSE_POW':2,'COARSE_DIV':4,'COARSE_MUL':2}
        need(set(stages)==set(limits),'FP8_STAGE_COVERAGE')
        need(all(stages[k].get('ulp_limit')==v and isinstance(stages[k].get('max_ulp'),(int,float)) and 0<=stages[k]['max_ulp']<=v for k,v in limits.items()),'FP8_STAGE_LIMITS')
    else:
        need(r.get('quantization_level_limit')==1,'QUANTIZATION_LIMIT')
        need(r.get('rounding')==('floor' if name=='quant.rounding_bias' else 'nearest'),'ROUNDING')
        bounds=((-1,1) if name in ('vision.operand_quant','vision.input_quant','comm.allreduce_quant.entry') else
                (-7,7) if expected=='generic_precision' or name.startswith('kv.key_quant.') or name=='quant.batch_scale_crowding' else (-128,127))
        need((r.get('lo'),r.get('hi'))==bounds,'INTEGER_RANGE')
    if name.startswith('kv.key_quant.') or name in ('quant.requant_path','weight.precision','activation.precision','kv.precision','vision.operand_quant','vision.input_quant','comm.allreduce_quant.entry'):
        if name=='weight.precision':need(r.get('output_scope')=='int8_final_round_clamp' and r.get('multiply_fp32_ulp_limit')==2,'INT8_FINAL_ROUNDING')
        else:need(r.get('output_scope') in ('torch.float16','torch.bfloat16','torch.float32') and r.get('output_ulp_limit')==1,'OUTPUT_CAST')
    return r
