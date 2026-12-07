"""Pure joins from actual local head calls to gathered logits and sampling."""
import copy
from .contract_dataflow import DataflowIndex,SchemaRule,tensor_key
from .foundation_binding import require
from .environment import fingerprint
from .module_contracts import RULES
from .logits_contract_observer import LINEAR,MM,ADDMM,GATHER,LOGSOFTMAX,ARGMAX

TO='aten::to.dtype(Tensor(a) self, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)'
ALIAS='aten::alias(Tensor(a) self) -> Tensor(a)'
SLICE='aten::slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)'
LOGITS_RULES=(*RULES,SchemaRule(TO,'copy',('self',)),SchemaRule(ALIAS,'alias',('self',)),
    SchemaRule(LOGSOFTMAX,'numeric',('self',)),SchemaRule(ARGMAX,'numeric',('self',)),
    SchemaRule('aten::_log_softmax(Tensor self, int dim, bool half_to_float) -> Tensor','numeric',('self',)))


def one(values,field=None):
    rows=values[field] if field is not None else values
    require(len(rows)==1,'LOGITS_ONE_TENSOR_REQUIRED:'+str(field));tensor_key(rows[0]);return rows[0]


def same(a,b,reason):require(tensor_key(a)==tensor_key(b),reason)


def rows(record):
    value=record['rows'];ids=value['request_ids']
    require(value['status']=='OBSERVED' and ids and len(set(ids))==len(ids) and
            value['request_to_row']=={rid:i for i,rid in enumerate(ids)},'LOGITS_REQUEST_ROW_JOIN')
    return ids


def options(event):
    require(event.get('actual_options_complete') is True,'LOGITS_ACTUAL_OPTIONS_REQUIRED')
    return event['actual_options']


def review_head(events,begin,end,final,group,vocab,*,replacement):
    require(begin['call']==end['call'] and begin['site']==end['site'] and
        begin['frame']==end['frame']==final['frame'],'HEAD_CALL_JOIN')
    ids=rows(begin);require(rows(end)==rows(final)==ids,'HEAD_REQUEST_ROWS_CHANGED')
    x=one(begin['inputs'],'x');weight=one(begin['inputs'],'weight');out=one(end['outputs']);full=one(final['outputs'])
    require(x['shape'][0]==len(ids) and len(x['shape'])==len(weight['shape'])==2 and x['shape'][1]==weight['shape'][1],
            'HEAD_HIDDEN_WEIGHT_LAYOUT')
    require(x['dtype']==weight['dtype']==out['dtype']==full['dtype'] and weight['shape'][0]==vocab['weight_rows'],
            'HEAD_VOCABULARY_SHARD_LAYOUT')
    calls=[e for e in events if e['kind']=='operator' and begin['sequence']<e['sequence']<end['sequence'] and e['frame']==begin['frame']]
    numeric=[e for e in calls if e['schema'] in (LINEAR,MM,ADDMM)]
    require(len(numeric)==1,'HEAD_SINGLE_ACTUAL_MATMUL_REQUIRED');call=numeric[0]
    if call['schema']==LINEAR:
        same(x,one(call['inputs'],'input'),'HEAD_INPUT_JOIN');same(weight,one(call['inputs'],'weight'),'HEAD_WEIGHT_JOIN')
        require(call['inputs'].get('bias',[])==begin['inputs'].get('bias',[]),'HEAD_BIAS_JOIN')
    else:
        same(x,one(call['inputs'],'self' if call['schema']==MM else 'mat1'),'HEAD_INPUT_JOIN')
        rhs=one(call['inputs'],'mat2')
        require(rhs['storage_id']==weight['storage_id'] and rhs['offset']==weight['offset'] and
            rhs['shape']==weight['shape'][::-1] and rhs['stride']==weight['stride'][::-1] and rhs['dtype']==weight['dtype'],
            'HEAD_TRANSPOSED_WEIGHT_JOIN')
        if call['schema']==ADDMM:
            require(options(call)==dict(alpha=1,beta=1),'HEAD_ADDMM_ALPHA_BETA')
            require(call['inputs']['self']==begin['inputs']['bias'],'HEAD_BIAS_JOIN')
    actual=one(call['outputs'])
    require(actual['shape']==out['shape']==[len(ids),weight['shape'][0]],'HEAD_RETURN_SHAPE')
    if replacement:require(actual['storage_id']!=out['storage_id'],'HEAD_PRIVATE_REPLACEMENT_REQUIRED')
    else:same(actual,out,'HEAD_RETURN_JOIN')
    gathers=[e for e in events if e['kind']=='operator' and e['schema']==GATHER and
             end['sequence']<e['sequence']<final['sequence'] and e['frame']==final['frame']]
    require(len(gathers)==1,'HEAD_SINGLE_ACTUAL_GATHER_REQUIRED');g=gathers[0]
    same(out,one(g['inputs'],'tensor'),'HEAD_GATHER_INPUT_JOIN');opts=options(g)
    require(opts.get('dim') in (-1,1) and opts.get('world_size')==len(group['members']) and
            opts.get('group_name')==group['unique_name'],'HEAD_ACTUAL_TP_GATHER_GROUP')
    gathered=one(g['outputs']);require(gathered['shape']==[len(ids),weight['shape'][0]*len(group['members'])],
        'HEAD_GATHERED_SHAPE')
    reachable={tensor_key(gathered)}
    for e in events[g['sequence']+1:final['sequence']]:
        if e['kind']!='operator' or e['schema'] not in (ALIAS,SLICE):continue
        source=one(e['inputs'],'self');target=one(e['outputs'])
        if tensor_key(source) not in reachable:continue
        require(source['storage_id']==target['storage_id'],'HEAD_GATHER_ALIAS_STORAGE')
        if e['schema']==SLICE:
            v=options(e);require(v['dim'] in (1,-1) and v['start'] in (None,0) and v['end']==vocab['org_vocab_size'] and v['step']==1,
                'HEAD_GATHER_CROP_UNREVIEWED')
        reachable.add(tensor_key(target))
    # Logits faults replace the gathered tensor after compute_logits. Those
    # captures only prove C09; C08 is reviewed on baseline or matmul captures.
    require(tensor_key(full) in reachable and full['shape']==[len(ids),vocab['org_vocab_size']],
            'HEAD_FULL_VOCABULARY_JOIN')
    return dict(frame=begin['frame'],requests=ids,matmul_schema=call['schema'],gather_schema=g['schema'],
                group=group,local_columns=weight['shape'][0],full_columns=full['shape'][1])


def review_pages(pages,group,vocab,*,kind=None):
    index=DataflowIndex(pages,LOGITS_RULES);events=index.events;heads=[];samples=[]
    finals=[e for e in events if e['kind']=='logits_boundary_result']
    require(finals,'LOGITS_NO_COMPUTE_RESULT')
    for final in finals:
        frame=index.frames[final['frame']];require(frame['boundary']=='execute_model','LOGITS_EXECUTE_FRAME_REQUIRED')
        ids=rows(final);require(set(frame['scheduler_notices'][0])==set(ids),'LOGITS_SCHEDULE_REQUEST_JOIN')
        full=one(final['outputs']);require(full['shape']==[len(ids),vocab['org_vocab_size']],'LOGITS_VALID_ROWS_AND_VOCAB')
        if kind!='logits':
            begins=[e for e in events if e['kind']=='head_apply_begin' and e['frame']==final['frame']]
            ends=[e for e in events if e['kind']=='module_output' and e.get('boundary')=='head_apply' and e['frame']==final['frame']]
            require(len(begins)==len(ends)==1,'HEAD_BOUNDARY_COUNT')
            heads.append(review_head(events,begins[0],ends[0],final,group,vocab,replacement=kind=='matmul'))
        following=[e for e in events if e['kind']=='frame_begin' and e['boundary']=='sample_tokens' and e['preceding_execute_frame']==final['frame']]
        require(len(following)==1,'LOGITS_SINGLE_SAMPLER_FRAME');sample=following[0]
        require(sample['preceding_scheduled']==frame['scheduler_notices'][0] and rows(sample)==ids,'LOGITS_SAMPLE_ROWS_CHANGED')
        inputs=[e for e in events if e['kind']=='module_output' and e.get('boundary')=='sampler_input' and e['frame']==sample['frame']]
        require(len(inputs)==1,'LOGITS_ACTUAL_SAMPLE_INPUT_REQUIRED');source=inputs[0]
        same(full,one(source['outputs']),'LOGITS_EXECUTE_TO_SAMPLE_TENSOR_JOIN');require(rows(source)==ids,'LOGITS_SAMPLE_INPUT_ROWS')
        readers=[e for e in events if e['kind']=='operator' and e['frame']==sample['frame'] and e['schema']==ARGMAX]
        require(len(readers)==1,'LOGITS_GREEDY_ARGMAX_REQUIRED');reader=readers[0]
        require(options(reader).get('dim') in (-1,1) and options(reader).get('keepdim') is False,'LOGITS_ARGMAX_AXIS')
        # A derived prefix of the already SHA-checked events stops at the
        # actual token selector; no original page or event is edited.
        prefix=copy.copy(index);prefix.events=events[:reader['sequence']+1]
        proof=prefix.consumers(source['sequence'])
        require(proof['status']=='OBSERVED' and any(r['consumer']['sequence']==reader['sequence'] for r in proof['consumers']),
                'LOGITS_ACTUAL_TOKEN_SELECTOR_UNPROVEN:'+str(proof['blockers']))
        samples.append(dict(execute_frame=final['frame'],sample_frame=sample['frame'],requests=ids,consumer=proof))
    frames=[dict(frame=f['frame'],scheduled=f['scheduler_notices']) for f in index.frames.values() if f['boundary']=='execute_model']
    return dict(status='OBSERVED',heads=heads,samples=samples,frames=frames,frame_sha256=fingerprint(frames))
