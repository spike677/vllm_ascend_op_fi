"""C13 full-schema and parent/lookup association over sealed observations."""
from .contract_dataflow import capture_events
from .environment import fingerprint
from .foundation_binding import require
from .rope_contract_observer import FUSED


def one(values,name):
    result=values.get(name,[])
    require(len(result)==1 and not result[0].get('opaque_tensor'),'ROPE_TENSOR_REQUIRED:'+name)
    return result[0]


def review_pages(pages,sites,handler=None):
    events=capture_events(pages);frames={};opened={};proofs=[]
    for event in events:
        if event['kind']=='frame_begin':frames[event['frame']]=event
        elif event['kind']=='rope_begin':
            key=(event['frame'],event['site']);require(key not in opened,'ROPE_NESTED_PARENT');opened[key]=event
        elif event['kind']=='rope_end':
            key=(event['frame'],event['site']);require(key in opened,'ROPE_PARENT_BEGIN_MISSING');begin=opened.pop(key)
            require(event['site'] in sites,'ROPE_UNKNOWN_TARGET')
            require(begin['rows']['status']=='OBSERVED' and begin['rows']==event['rows'],'ROPE_REQUEST_ROWS_CHANGED')
            frame=frames.get(event['frame']);require(frame and frame['boundary']=='execute_model','ROPE_EXECUTE_FRAME_REQUIRED')
            notices=frame['scheduler_notices'];require(len(notices)==1 and notices[0] and set(notices[0])==set(begin['rows']['request_ids']),'ROPE_SCHEDULE_REQUIRED')
            calls=[e for e in events[begin['sequence']+1:event['sequence']] if e['kind']=='operator' and e['schema']==FUSED and e.get('module_stack',[])[-1:]==[event['site']]]
            require(len(calls)==1,'ROPE_ONE_FUSED_CALL_REQUIRED');call=calls[0]
            lookup=call.get('lookup',{});require(lookup.get('verified') is True and lookup.get('handler')==handler and call.get('rope_site')==event['site'],'ROPE_LOOKUP_PROOF_REQUIRED')
            require(call.get('actual_options_complete') is True and call['actual_options']==lookup['expected_options'],'ROPE_ACTUAL_OPTIONS_DIFFER')
            options=call['actual_options'];nq,nk,head=(options[k] for k in ('num_q_heads','num_kv_heads','head_size'))
            require(all(type(n) is int and n>0 for n in (nq,nk,head)),'ROPE_HEAD_GEOMETRY')
            require(type(options['has_gate']) is bool and type(options['is_interleaved']) is bool,'ROPE_BOOLEAN_OPTIONS')
            require(type(options['rope_dim']) is int and 0<options['rope_dim']<=head and options['rope_dim']%2==0,'ROPE_ROTARY_DIM')
            require(type(options['eps']) in (float,int) and 0<options['eps']<1,'ROPE_EPS')
            require(type(options['mrope_section']) is list and all(type(n) is int and n>=0 for n in options['mrope_section']) and sum(options['mrope_section'])*2==options['rope_dim'],'ROPE_SECTION_GEOMETRY')
            qkv=one(call['inputs'],'qkv');cos=one(call['inputs'],'cos_sin');cache=one(begin['inputs'],'cache');pos=one(begin['inputs'],'positions')
            rows=sum(notices[0].values());require(type(rows) is int and rows>0,'ROPE_VALID_ROWS')
            require(qkv['shape']==[rows,(nq*(2 if options['has_gate'] else 1)+2*nk)*head],'ROPE_QKV_GEOMETRY')
            for weight in ('q_weight','k_weight'):
                value=one(call['inputs'],weight);require(value['shape']==[head] and value['device']==qkv['device'] and value['dtype'] in (qkv['dtype'],'torch.float32'),'ROPE_NORM_WEIGHT_GEOMETRY')
            require(not call['inputs'].get('q_bias') and not call['inputs'].get('k_bias'),'ROPE_BIAS_BRANCH_UNOBSERVED')
            require(lookup['position_shape']==pos['shape'] and lookup['expanded_shape']==[3,rows] and cache['shape']==lookup['cache_shape'],'ROPE_PARENT_GEOMETRY')
            require(cos['shape']==[3,rows,options['rope_dim']] and cos['dtype']==qkv['dtype'] and cos['device']==qkv['device'],'ROPE_COS_GEOMETRY')
            require(lookup['position_min']>=0 and lookup['position_max']<cache['shape'][0] and lookup['cache_version']==cache['version'],'ROPE_CACHE_IDENTITY')
            require(len(call['outputs'])==4,'ROPE_RETURN_ARITY')
            for i,width in ((0,nq*head),(1,nk*head),(2,nk*head)):
                out=call['outputs'][i];require(out['shape']==[rows,width] and out['dtype']==qkv['dtype'] and out['device']==qkv['device'],'ROPE_RETURN_GEOMETRY')
            if options['has_gate']:require(call['outputs'][3]['shape']==[rows,nq*head],'ROPE_GATE_GEOMETRY')
            proofs.append(dict(site=event['site'],frame=event['frame'],rows=rows,input=begin,fused=call,end=event))
    require(not opened and {x['site'] for x in proofs}==set(sites),'ROPE_TARGET_COVERAGE')
    return dict(status='OBSERVED',calls=proofs,sha256=fingerprint(proofs),qualification_granted=False)
