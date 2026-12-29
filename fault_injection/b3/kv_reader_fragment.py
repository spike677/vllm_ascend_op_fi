"""Actual paged FIA reader fragment; never grants cache ownership or recovery."""
from .attention_fia_contract import FIA
from .attention_output_path import region,full_copy
from .foundation_binding import require
from .environment import fingerprint


def reader_fragment(events,begin,end):
    require(begin['boundary']==end['boundary']=='reader' and begin['site']==end['site']
        and begin['call']==end['call'] and begin['frame']==end['frame'],'KV_READER_BOUNDARY_JOIN')
    ops=[e for e in events[begin['sequence']+1:end['sequence']] if e['kind']=='operator' and e['schema']==FIA]
    require(len(ops)==1,'KV_READER_SINGLE_FIA');op=ops[0];g=begin['geometry'];m=begin['mapping']
    require(op['name']=='npu::npu_fused_infer_attention_score' and op['overload']==''
        and op['kv_boundary']==begin['call'] and op['actual_options_complete'],'KV_READER_FIA_IDENTITY')
    require(m['token_count']==1 and m['token_start']>0 and begin['metadata']['causal'] is True
        and begin['sequence_lengths']==[m['token_start']+1],'KV_READER_SINGLE_DECODE_REQUIRED')
    expected=dict(actual_seq_lengths=[1],actual_seq_lengths_kv=begin['sequence_lengths'],actual_shared_prefix_len=None,
        num_heads=g['num_heads'],scale=g['scale'],pre_tokens=2147483647,next_tokens=2147483647,input_layout='TND',
        num_key_value_heads=g['num_kv_heads'],sparse_mode=3,inner_precise=0,block_size=128,antiquant_mode=0,
        key_antiquant_mode=0,value_antiquant_mode=0,softmax_lse_flag=False)
    require(op['actual_options']==expected,'KV_READER_FIA_OPTIONS')
    require(op['inputs']['query']==begin['inputs']['query'] and op['inputs']['atten_mask']==begin['mask'], 'KV_READER_QUERY_MASK')
    for index,name in enumerate(('key','value')):
        cache=begin['caches'][index];actual=op['inputs'][name]
        require(len(cache)==len(actual)==1 and region(cache[0])==region(actual[0])
            and cache[0]['shape'][1:]==[128,g['num_kv_heads'],g['head_size']]
            and actual[0]['shape']==[cache[0]['shape'][0],128,g['num_kv_heads']*g['head_size']], 'KV_READER_CACHE_REGION')
    table=op['inputs'].get('block_table',[]);source=begin['block_table_tensor']
    require(len(table)==len(source)==1 and region(table[0])==region(source[0])
        and table[0]['dtype']=='torch.int32' and len(table[0]['shape'])==2 and table[0]['shape'][0]==1,'KV_READER_ACTUAL_BLOCK_TABLE')
    require(all(not values for name,values in op['inputs'].items() if name not in ('query','key','value','atten_mask','block_table')),
        'KV_READER_OPTIONAL_INPUT_UNREVIEWED')
    require(len(op['outputs'])==2 and op['outputs'][0]['shape']==[1,g['num_heads'],g['head_size']]
        and op['outputs'][0]['dtype']=='torch.bfloat16','KV_READER_FIA_RESULT')
    copied=full_copy(events,begin,end,op)
    proof=dict(site=begin['site'],frame=begin['frame'],call=begin['call'],operator_sequence=op['sequence'],output_copy=copied,
        mapping=m,options=expected,actual_cache_reader=True,restoration_proven=False,head_ownership_proven=False,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
