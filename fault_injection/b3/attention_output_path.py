"""Prove a complete FIA output copy; this alone is not a numeric consumer."""
import math
from .contract_dataflow import tensor_key
from .environment import fingerprint
from .foundation_binding import require
from .contract_dataflow import DataflowIndex
from .module_contracts import RULES

COPY='aten::copy_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)'
ALIASES=frozenset((
    'aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)',
    'aten::slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)',
))
UNIFIED='vllm::unified_attention_with_output(Tensor query, Tensor key, Tensor value, Tensor(a3!) output, str layer_name, Tensor? output_scale=None, Tensor(a6!)? output_block_scale=None, Tensor? kv_cache_dummy_dep=None) -> ()'


def contiguous(t):
    tensor_key(t)
    stride=1
    for size,actual in zip(reversed(t['shape']),reversed(t['stride'])):
        if size>1 and actual!=stride:return False
        stride*=size
    return math.prod(t['shape'])>0


def region(t):
    require(contiguous(t),'ATTENTION_OUTPUT_CONTIGUOUS_REQUIRED')
    return (t['storage_id'],t['offset'],math.prod(t['shape']),t['dtype'],t['device'])


def full_copy(events, begin, end, fia):
    """No partial slice, cast, hidden write, broadcast or synthetic data edge."""
    require(begin['frame']==end['frame']==fia['frame'] and begin['call']==end['call']
        and begin['sequence']<fia['sequence']<end['sequence'], 'ATTENTION_COPY_BOUNDARY')
    target=begin['inputs']['output']
    require(len(target)==1 and len(end['outputs'])==1, 'ATTENTION_OUTPUT_RETURN_REQUIRED')
    target=target[0];source=fia['outputs'][0]
    require(region(source)[2:]==region(target)[2:] and region(source)[0]!=region(target)[0],
            'ATTENTION_FIA_PRIVATE_RESULT_REQUIRED')
    pending={tensor_key(source)};edges=[];copies=[]
    for op in events[fia['sequence']+1:end['sequence']]:
        if op['kind']!='operator' or op['frame']!=fia['frame']:continue
        if copies and any(t['storage_id']==target['storage_id'] for values in op['inputs'].values() for t in values):
            require(op['schema'] in ALIASES and len(op['inputs'].get('self',[]))==1 and len(op['outputs'])==1
                and region(op['inputs']['self'][0])==region(target)==region(op['outputs'][0]),
                'ATTENTION_OUTPUT_AFTER_COPY_UNREVIEWED')
        touched=[(name,t) for name,values in op['inputs'].items() for t in values
            if t['storage_id']==source['storage_id']]
        if not touched:continue
        require(all(tensor_key(t) in pending for _,t in touched), 'ATTENTION_FIA_ALIAS_UNPROVEN')
        if op['schema'] in ALIASES:
            require(len(touched)==1 and touched[0][0]=='self' and len(op['outputs'])==1,
                    'ATTENTION_FIA_ALIAS_ROLE')
            value=op['outputs'][0]
            require(region(value)==region(source) and value.get('version')==source.get('version'),
                    'ATTENTION_FIA_PARTIAL_VIEW')
            pending.add(tensor_key(value));edges.append(op['sequence'])
        elif op['schema']==COPY:
            require(len(touched)==1 and touched[0][0]=='src' and len(op['inputs'].get('self',[]))==1
                and len(op['outputs'])==1, 'ATTENTION_FIA_COPY_ROLE')
            dst=op['inputs']['self'][0];src=touched[0][1];returned=op['outputs'][0]
            require(region(dst)==region(target)==region(returned) and dst['shape']==src['shape']
                and dst['dtype']==src['dtype'], 'ATTENTION_FIA_COPY_BROADCAST_OR_TARGET')
            copies.append(op['sequence'])
        else:
            raise ValueError('ATTENTION_FIA_OUTPUT_OPERATOR_UNREVIEWED:'+op['schema'])
    require(len(copies)==1 and region(end['outputs'][0])==region(target),'ATTENTION_FIA_COMPLETE_COPY_REQUIRED')
    proof=dict(site=begin['site'],frame=begin['frame'],call=begin['call'],fia_sequence=fia['sequence'],
        alias_sequences=edges,copy_sequence=copies[0],target=end['outputs'][0],
        downstream_consumer_proven=False,binding_granted=False,qualification_granted=False)
    return dict(proof,sha256=fingerprint(proof))


def numeric_output_join(pages, begin, end, fia):
    return numeric_output_join_index(DataflowIndex(pages,RULES),begin,end,fia)


def numeric_output_join_index(index, begin, end, fia):
    """Reuse one already validated index within a single report review."""
    events=index.events
    copied=full_copy(events,begin,end,fia);target=end['outputs'][0]
    parents=[e for e in events[:begin['sequence']] if e['kind']=='attention_begin'
        and e['boundary']=='writer' and e['frame']==begin['frame'] and e['site']==begin['site']]
    require(parents,'ATTENTION_WRITER_BOUNDARY_REQUIRED');parent=parents[-1]
    closed=[e for e in events[end['sequence']+1:] if e['kind']=='attention_end' and e['call']==parent['call']]
    require(len(closed)==1 and closed[0]['frame']==begin['frame'],'ATTENTION_WRITER_RETURN_REQUIRED');writer_end=closed[0]
    require(len(writer_end['outputs'])==1 and region(writer_end['outputs'][0])==region(target), 'ATTENTION_WRITER_OUTPUT_JOIN')
    outputs=[e for e in events[writer_end['sequence']+1:] if e['kind']=='module_output'
        and e['site']==begin['site'] and e['frame']==begin['frame']]
    require(len(outputs)==1 and len(outputs[0]['outputs'])==1,'ATTENTION_MODULE_OUTPUT_REQUIRED');output=outputs[0]
    require(region(output['outputs'][0])==region(target),'ATTENTION_MODULE_OUTPUT_REGION')
    unified=[];self_copies=[]
    for op in events[end['sequence']+1:output['sequence']]:
        if op['kind']!='operator':continue
        touched=[(n,t) for n,values in op['inputs'].items() for t in values if t['storage_id']==target['storage_id']]
        if not touched:continue
        require(all(region(t)==region(target) for _,t in touched),'ATTENTION_PARTIAL_OUTPUT_PATH')
        if op['schema'] in ALIASES:
            require(len(touched)==1 and touched[0][0]=='self' and len(op['outputs'])==1
                and region(op['outputs'][0])==region(target),'ATTENTION_OUTPUT_ALIAS')
        elif op['schema']==COPY:
            require(op['sequence']<writer_end['sequence'] and {n for n,_ in touched}=={'src','self'}
                and tensor_key(op['inputs']['src'][0])==tensor_key(op['inputs']['self'][0])
                and len(op['outputs'])==1 and region(op['outputs'][0])==region(target),'ATTENTION_WRITER_SELF_COPY')
            self_copies.append(op['sequence'])
        elif op['schema']==UNIFIED:
            require(op['sequence']>writer_end['sequence'] and len(touched)==1 and touched[0][0]=='output'
                and not op['outputs'] and all(not op['inputs'].get(n) for n in ('output_scale','output_block_scale','kv_cache_dummy_dep'))
                and all(op['inputs'][n]==parent['inputs'][n] for n in ('query','key','value')),
                'ATTENTION_OPAQUE_ENVELOPE_JOIN')
            unified.append(op['sequence'])
        else:raise ValueError('ATTENTION_OUTPUT_PATH_UNREVIEWED:'+op['schema'])
    require(len(unified)==1 and len(self_copies)==1,'ATTENTION_COMPLETE_OUTER_PATH_REQUIRED')
    reader=index.consumers(output['sequence'],stop_at_first_numeric=True)
    require(reader['status']=='OBSERVED','ATTENTION_NUMERIC_CONSUMER_UNPROVEN:'+str(reader['blockers']))
    proof=dict(copy=copied,writer_end=writer_end['sequence'],self_copy=self_copies[0],
        outer_call=unified[0],module_output=output['sequence'],numeric_consumer=reader,
        downstream_consumer_proven=True,qualification_granted=False)
    return dict(proof,sha256=fingerprint(proof))
