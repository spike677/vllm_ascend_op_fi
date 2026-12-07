"""C11 full writer, natural view, private write and numeric-consumer joins."""
from .attention_fia_contract import FIA,fresh_prefill
from .attention_output_path import full_copy,numeric_output_join_index,region
from .attention_alias_fragment import natural_base
from .contract_dataflow import capture_events,DataflowIndex,tensor_key
from .module_contracts import RULES
from .foundation_binding import require
from .environment import fingerprint


def writer_result(events,b,e):
    ops=[x for x in events[b['sequence']+1:e['sequence']] if x['kind']=='operator' and x['schema']==FIA]
    require(len(ops)==1,'ALIAS_SINGLE_REAL_FIA_WRITER_REQUIRED');op=ops[0]
    require(op['attention_boundary']==b['call'] and op['actual_options_complete']
        and op['name']=='npu::npu_fused_infer_attention_score' and op['overload']=='', 'ALIAS_FIA_IDENTITY')
    count=b['metadata']['num_actual_tokens'];g=b['geometry']
    require(type(count) is int and count>0 and b['metadata']['causal'] is True,'ALIAS_VALID_ROWS')
    if count>1:
        fresh_prefill(b,e,op,count)
    else:
        opts=op['actual_options']
        require(b['metadata']['actual_seq_lengths_q']==[1] and len(b['metadata']['seq_lens_list'])==1
            and b['metadata']['seq_lens_list'][0]>1,'ALIAS_SINGLE_DECODE_REQUEST')
        expected=dict(actual_seq_lengths=[1],actual_seq_lengths_kv=b['metadata']['seq_lens_list'],actual_shared_prefix_len=None,
            num_heads=g['num_heads'],scale=g['scale'],pre_tokens=2147483647,next_tokens=2147483647,input_layout='TND',
            num_key_value_heads=g['num_kv_heads'],sparse_mode=3,inner_precise=0,block_size=128,antiquant_mode=0,
            key_antiquant_mode=0,value_antiquant_mode=0,softmax_lse_flag=False)
        require(opts==expected,'ALIAS_DECODE_FIA_OPTIONS')
        require(op['inputs']['query']==b['inputs']['query'] and op['inputs']['atten_mask']==b['mask'], 'ALIAS_DECODE_QUERY_MASK')
        for name in ('key','value'):
            values=op['inputs'][name];cache=b['cache'][name+'_cache']
            require(len(values)==len(cache)==1 and region(values[0])==region(cache[0])
                and values[0]['shape']==[cache[0]['shape'][0],128,g['num_kv_heads']*g['head_size']], 'ALIAS_DECODE_CACHE_VIEW')
        table=op['inputs'].get('block_table',[])
        require(len(table)==1 and table[0]['dtype']=='torch.int32' and len(table[0]['shape'])==2
            and table[0]['shape'][0]==1,'ALIAS_DECODE_BLOCK_TABLE')
        require(all(not values for name,values in op['inputs'].items()
            if name not in ('query','key','value','atten_mask','block_table')),'ALIAS_DECODE_OPTIONAL_TENSOR')
        require(len(op['outputs'])==2 and op['outputs'][0]['shape']==[1,g['num_heads'],g['head_size']]
            and op['outputs'][0]['dtype']=='torch.bfloat16','ALIAS_FIA_RETURN')
    return op,full_copy(events,b,e,op)


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'})
        and report['complete'] and not report['errors'] and report['phase'] in ('baseline','fault','restored'),'ALIAS_COMPLETE_CAPTURE')
    events=capture_events(report['pages']);index=DataflowIndex(report['pages'],RULES)
    begins={x['call']:x for x in events if x['kind']=='attention_begin'}
    frames={x['frame']:x for x in events if x['kind']=='frame_begin'};calls=[]
    for end in events:
        if end['kind']!='attention_end' or end['boundary']!='compute':continue
        b=begins[end['call']];rows=b['rows'];notices=frames[b['frame']]['scheduler_notices']
        require(rows['status']=='OBSERVED' and len(notices)==1 and len(notices[0])==1
            and set(notices[0])==set(rows['request_ids']) and rows['request_to_row']=={rid:i for i,rid in enumerate(rows['request_ids'])}
            and next(iter(notices[0].values()))==b['metadata']['num_actual_tokens'],'ALIAS_ACTUAL_REQUEST_ROWS')
        require(b['geometry']==report['layouts'][b['site']],'ALIAS_GEOMETRY_CHANGED')
        fia,copied=writer_result(events,b,end)
        writers=[x for x in events[:b['sequence']] if x['kind']=='attention_begin' and x['boundary']=='writer'
            and x['site']==b['site'] and x['frame']==b['frame']]
        require(writers,'ALIAS_WRITER_REQUIRED');writer=writers[-1]
        modules=[x for x in events[end['sequence']+1:] if x['kind']=='module_output' and x['site']==b['site'] and x['frame']==b['frame']]
        require(len(modules)==1,'ALIAS_MODULE_RETURN_REQUIRED');module=modules[0]
        if report['phase']!='fault':
            base=natural_base(events,writer,module);joined=numeric_output_join_index(index,b,end,fia)
            witness=None
        else:
            completed=[x for x in events if x['kind']=='alias_writer_end' and x['writer_call']==writer['call']]
            require(len(completed)==1,'ALIAS_PRIVATE_WRITE_WITNESS_REQUIRED');completed=completed[0]
            starts=[x for x in events if x['kind']=='alias_writer_begin' and x['call']==completed['call']]
            returns=[x for x in events if x['kind']=='alias_module_return' and x['call']==completed['call']]
            require(len(starts)==len(returns)==1,'ALIAS_PRIVATE_WRITE_LIFETIME');start=starts[0];returned=returns[0]
            witness=completed['proof']
            require(witness['sha256']==fingerprint({k:v for k,v in witness.items() if k!='sha256'})
                and witness['writer_calls']==1 and witness['private_writer_storage'] and not witness['base_writeback']
                and witness['base_before']==witness['base_after']==witness['saved_original']==start['base_sha256']==returned['base_sha256']
                and returned['base_unchanged'],'ALIAS_BASE_BYTES_UNPROVEN')
            require(start['sequence']<writer['sequence']<b['sequence']<end['sequence']<completed['sequence']<returned['sequence']<module['sequence']
                and all(x['site']==b['site'] and x['frame']==b['frame'] for x in (start,completed,returned)), 'ALIAS_WITNESS_SCOPE')
            require(len(completed['outputs'])==1 and region(completed['outputs'][0])==region(end['outputs'][0])
                and region(start['base'][0])[0]!=region(completed['outputs'][0])[0]
                and returned['outputs']==module['outputs'],'ALIAS_PRIVATE_AND_BASE_JOIN')
            base=natural_base(events,start,returned)
            joined=index.consumers(module['sequence'],stop_at_first_numeric=True)
            require(joined['status']=='OBSERVED','ALIAS_BASE_NUMERIC_CONSUMER_UNPROVEN')
        calls.append(dict(site=b['site'],frame=b['frame'],rows=rows,valid_rows=b['metadata']['num_actual_tokens'],
            geometry=b['geometry'],options=fia['actual_options'],base=base,write=copied,consumer=joined,witness=witness))
    require(calls and {x['site'] for x in calls}==set(report['layouts']), 'ALIAS_TARGET_COVERAGE')
    if report['phase']=='fault':
        from .attention_alias_contracts import NAME
        require(report['recipe_name']==NAME and set(report['active_sites'])==set(report['layouts'])
            and set(report['counts'])==set(report['layouts']) and all(c[0]==c[1]>0 and c[2]==0 for c in report['counts'].values()),'ALIAS_FAULT_COUNTS')
    return dict(calls=calls,sha256=fingerprint(calls),qualification_granted=False)
