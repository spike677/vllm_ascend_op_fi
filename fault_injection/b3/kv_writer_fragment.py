"""Exact ND scatter writer fragment; Engine, heads and reader still required."""
from .kv_backend_contracts import SCATTER
from .kv_slot_contract import slot_map
from .attention_output_path import region,ALIASES
from .contract_dataflow import tensor_key
from .foundation_binding import require
from .environment import fingerprint

CLONE='aten::clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor'


def source_chain(events,begin,end,source,target):
    pending={tensor_key(source)};edges=[]
    for op in events[begin+1:end]:
        if op['kind']!='operator':continue
        touched=[t for values in op['inputs'].values() for t in values if t['storage_id'] in {k[0] for k in pending}]
        if not touched:continue
        require(op['schema'] in ALIASES|{CLONE} and len(touched)==1 and tensor_key(touched[0]) in pending
            and len(op['inputs'].get('self',[]))==1 and len(op['outputs'])==1,'KV_WRITER_INPUT_CHAIN')
        out=op['outputs'][0]
        require(region(out)[2:]==region(touched[0])[2:],'KV_WRITER_PARTIAL_OR_CAST_INPUT')
        if op['schema'] in ALIASES:require(region(out)==region(touched[0]),'KV_WRITER_ALIAS_REGION')
        pending.add(tensor_key(out));edges.append(op['sequence'])
    require(tensor_key(target) in pending,'KV_WRITER_ACTUAL_OPERAND_UNPROVEN')
    return edges


def writer_fragment(events,begin,end):
    require(begin['boundary']==end['boundary']=='writer' and begin['site']==end['site']
        and begin['call']==end['call'] and begin['frame']==end['frame'],'KV_WRITER_BOUNDARY_JOIN')
    ops=[e for e in events[begin['sequence']+1:end['sequence']] if e['kind']=='operator' and e['schema']==SCATTER]
    require(len(ops)==1,'KV_WRITER_SINGLE_REAL_SCATTER');op=ops[0]
    require(op['name']=='npu::npu_scatter_pa_kv_cache' and op['overload']=='' and op['kv_boundary']==begin['call']
        and op['actual_options_complete'] and op['actual_options']=={'cache_mode':'Norm'} and not op['outputs'],
        'KV_WRITER_EXACT_ND_SCATTER')
    require(all(not value for name,value in op['inputs'].items() if name not in ('key','value','key_cache','value_cache','slot_mapping')),
        'KV_WRITER_OPTIONAL_INPUT_UNREVIEWED')
    mapping=slot_map(begin['notice'],begin['site'],begin['caches'][0][0]['shape'],begin['slot_values'],
        begin['block_table_values'][0],begin['sequence_lengths'][0])
    require(mapping==begin['mapping'],'KV_WRITER_SLOT_PROOF_CHANGED')
    chains={}
    for index,name in enumerate(('key','value')):
        cache=begin['caches'][index];arg=op['inputs'][name+'_cache']
        require(len(cache)==len(arg)==1 and region(cache[0])==region(arg[0]),'KV_WRITER_CACHE_REGION')
        source=begin['inputs'][name];target=op['inputs'][name]
        require(len(source)==len(target)==1 and source[0]['shape'][0]==mapping['token_count']
            and region(source[0])[2]==mapping['token_count']*mapping['local_heads']*mapping['head_width']
            and source[0]['dtype']==cache[0]['dtype']=='torch.bfloat16','KV_WRITER_VALID_ROWS')
        chains[name]=source_chain(events,begin['sequence'],op['sequence'],source[0],target[0])
    require(len(begin['slot_tensor'])==len(op['inputs']['slot_mapping'])==1,'KV_WRITER_SLOT_TENSOR')
    require(begin['slot_tensor'][0]['shape']==[mapping['token_count']]
        and begin['slot_tensor'][0]['dtype'] in ('torch.int32','torch.int64'),'KV_WRITER_SLOT_LAYOUT')
    # Start from the real metadata tensor, not the observer's temporary slice.
    # In inference mode a full slice can have version 0 while its parent has
    # a nonzero version. The recorded alias edge proves that transition;
    # ignoring versions globally would conceal an intervening write.
    parent=begin.get('slot_source_tensor',[])
    require(len(parent)==1 and region(parent[0])==region(begin['slot_tensor'][0]),'KV_WRITER_SLOT_PARENT_REGION')
    chains['slots']=source_chain(events,begin['sequence'],op['sequence'],parent[0],op['inputs']['slot_mapping'][0])
    require(len(begin['expected_writer_sha256'])==len(end['written_sha256'])==2
        and begin['expected_writer_sha256']==end['written_sha256'],'KV_WRITER_ACTUAL_BYTES_DIFFER')
    proof=dict(site=begin['site'],frame=begin['frame'],call=begin['call'],mapping=mapping,source_chains=chains,
        scatter_sequence=op['sequence'],written_sha256=end['written_sha256'],reader_proven=False,
        head_ownership_proven=False,engine_ticket_proven=False,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
