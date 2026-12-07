"""Fresh-prefill FIA role checks; downstream C02 and live identity are separate."""
import math
import torch
from .contract_dataflow import tensor_key
from .environment import fingerprint
from .foundation_binding import require

FIA = 'npu::npu_fused_infer_attention_score(Tensor query, Tensor key, Tensor value, *, Tensor? pse_shift=None, Tensor? atten_mask=None, SymInt[]? actual_seq_lengths=None, SymInt[]? actual_seq_lengths_kv=None, Tensor? dequant_scale1=None, Tensor? quant_scale1=None, Tensor? dequant_scale2=None, Tensor? quant_scale2=None, Tensor? quant_offset2=None, Tensor? antiquant_scale=None, Tensor? antiquant_offset=None, Tensor? key_antiquant_scale=None, Tensor? key_antiquant_offset=None, Tensor? value_antiquant_scale=None, Tensor? value_antiquant_offset=None, Tensor? block_table=None, Tensor? query_padding_size=None, Tensor? kv_padding_size=None, Tensor? key_shared_prefix=None, Tensor? value_shared_prefix=None, SymInt[]? actual_shared_prefix_len=None, Tensor? query_rope=None, Tensor? key_rope=None, Tensor? key_rope_antiquant_scale=None, int num_heads=1, float scale=1., int pre_tokens=2147483647, int next_tokens=2147483647, str input_layout="BSH", int num_key_value_heads=0, int sparse_mode=0, int inner_precise=0, int block_size=0, int antiquant_mode=0, int key_antiquant_mode=0, int value_antiquant_mode=0, bool softmax_lse_flag=False) -> (Tensor, Tensor)'


def one(values, name):
    tensors = values.get(name, [])
    require(len(tensors) == 1, 'FIA_SINGLE_TENSOR:' + name)
    tensor_key(tensors[0])
    return tensors[0]


def fresh_prefill(begin, end, operation, scheduled_tokens):
    """No synthetic row, default argument, or suffix match is accepted."""
    envelope=(begin['kind'],end['kind'],begin['boundary'],end['boundary'])
    field={('attention_begin','attention_end','compute','compute'):'attention_boundary',
           ('kv_backend_begin','kv_backend_end','reader','reader'):'kv_boundary'}.get(envelope)
    require(field is not None
            and begin['site']==end['site'] and begin['call']==end['call']
            and begin['frame']==end['frame']==operation['frame']
            and begin['sequence']<operation['sequence']<end['sequence']
            and operation.get(field)==begin['call'], 'FIA_ACTUAL_BACKEND_BOUNDARY')
    require(operation['kind']=='operator' and operation['schema']==FIA
            and operation['name']=='npu::npu_fused_infer_attention_score'
            and operation['overload']=='', 'FIA_FULL_SCHEMA_REQUIRED')
    require(type(scheduled_tokens) is int and scheduled_tokens>1
            and begin['metadata']['num_actual_tokens']==scheduled_tokens
            and begin['metadata']['actual_seq_lengths_q']==[scheduled_tokens]
            and begin['metadata']['seq_lens_list']==[scheduled_tokens]
            and begin['metadata']['causal'] is True, 'FIA_SINGLE_FRESH_REQUEST_ROWS')
    require(operation.get('actual_options_complete') is True, 'FIA_OPTIONS_REQUIRED')
    schema=torch._C.parse_schema(FIA)
    scalar_fields={a.name for a in schema.arguments if 'Tensor' not in str(a.type)}
    opts=operation['actual_options'];sources=operation['actual_option_sources']
    require(set(opts)==scalar_fields and set(sources)=={a.name for a in schema.arguments}
            and set(sources.values())<= {'provided','omitted_schema_default'}, 'FIA_OPTIONS_FIELDS')
    geometry=begin['geometry']
    require(all(type(geometry[k]) is int and geometry[k]>0 for k in ('num_heads','num_kv_heads','head_size'))
            and geometry['num_heads']%geometry['num_kv_heads']==0
            and type(geometry['scale']) is float and math.isfinite(geometry['scale']) and geometry['scale']>0,
            'FIA_ACTUAL_GEOMETRY')
    expected=dict(actual_seq_lengths=[scheduled_tokens],actual_seq_lengths_kv=[scheduled_tokens],
        actual_shared_prefix_len=None,num_heads=geometry['num_heads'],scale=geometry['scale'],
        pre_tokens=2147483647,next_tokens=2147483647,input_layout='TND',num_key_value_heads=geometry['num_kv_heads'],
        sparse_mode=3,inner_precise=0,block_size=128,antiquant_mode=0,key_antiquant_mode=0,
        value_antiquant_mode=0,softmax_lse_flag=False)
    require(opts==expected, 'FIA_ACTUAL_OPTIONS_UNREVIEWED')
    inputs=operation['inputs'];q,k,v=[one(inputs,n) for n in ('query','key','value')]
    for name,value,heads in (('query',q,geometry['num_heads']),('key',k,geometry['num_kv_heads']),('value',v,geometry['num_kv_heads'])):
        require(value['shape']==[scheduled_tokens,heads,geometry['head_size']]
                and value['dtype']=='torch.bfloat16', 'FIA_VALID_LAYOUT:'+name)
        require(tensor_key(value)==tensor_key(one(begin['inputs'],name)), 'FIA_ACTUAL_ARGUMENT_JOIN:'+name)
    require(all(not values for name,values in inputs.items() if name not in ('query','key','value','atten_mask')),
            'FIA_UNREVIEWED_OPTIONAL_TENSOR')
    require(inputs.get('atten_mask')==begin.get('mask') and bool(begin.get('mask')), 'FIA_ACTUAL_MASK_JOIN')
    require(len(operation['outputs'])==2, 'FIA_RETURN_STRUCTURE')
    output=operation['outputs'][0];tensor_key(output)
    require(output['shape']==q['shape'] and output['dtype']==q['dtype'] and output['device']==q['device'],
            'FIA_RETURN_LAYOUT')
    proof=dict(site=begin['site'],frame=begin['frame'],call=begin['call'],operator_sequence=operation['sequence'],
        valid_rows=scheduled_tokens,geometry=geometry,options=opts,output=output,
        downstream_consumer_proven=False,qualification_granted=False)
    return dict(proof,sha256=fingerprint(proof))
