"""C15 private-reference facts; no mutation, binding or execution authority."""
import torch
from .foundation_binding import require
from .sampling_contract_observer import digest
from .environment import fingerprint


def tensor_fact(value):
    require(isinstance(value,torch.Tensor) and value.numel()>0,'PRE_ROPE_TENSOR_REQUIRED')
    try:version=value._version
    except RuntimeError as error:
        if 'Inference tensors do not track version counter' not in str(error):raise
        version=None
    return dict(storage=value.untyped_storage()._cdata,ptr=value.data_ptr(),shape=list(value.shape),
        stride=list(value.stride()),numel=value.numel(),dtype=str(value.dtype),device=str(value.device),
        version=version,sha256=digest(value.detach().cpu()))


def same_region(a,b):
    # The actual writer can reshape [T,H*D] into [T,H,D]. No copy or offset is
    # permitted here: the original Runtime requires that exact storage region.
    return all(a[k]==b[k] for k in ('storage','ptr','numel','dtype','device','version','sha256'))


def reference(schema,actual_values,control_values,actual_key,reference_key,before):
    require(not any(f.alias_info and f.alias_info.is_write for f in schema.arguments),
        'PRE_ROPE_MUTATING_SCHEMA')
    require(set(actual_values)==set(control_values)=={f.name for f in schema.arguments},
        'PRE_ROPE_ARGUMENT_COVERAGE')
    inputs={};options={}
    for field in schema.arguments:
        name=field.name;a=actual_values[name];b=control_values[name]
        if isinstance(a,torch.Tensor):
            require(isinstance(b,torch.Tensor),'PRE_ROPE_CONTROL_TENSOR')
            fact=tensor_fact(a)
            require(fact==before[name],'PRE_ROPE_INPUT_CHANGED')
            if name=='cos_sin':
                require(a.shape==b.shape and a.dtype==b.dtype and a.device==b.device
                    and a.untyped_storage()._cdata!=b.untyped_storage()._cdata
                    and b.shape[-1]%2==0,'PRE_ROPE_IDENTITY_LAYOUT')
                half=b.shape[-1]//2
                require(bool((b[...,:half]==1).all()) and bool((b[...,half:]==0).all()),
                    'PRE_ROPE_IDENTITY_VALUES')
            else:require(b is a and tensor_fact(b)==fact,'PRE_ROPE_OTHER_ARGUMENT_CHANGED')
            inputs[name]=fact
        else:
            require(a==b and (a is None or type(a) in (int,float,bool,str,list)),
                'PRE_ROPE_SCALAR_ARGUMENT_CHANGED')
            options[name]=a
    a=tensor_fact(actual_key);b=tensor_fact(reference_key)
    require(a['shape']==b['shape'] and a['dtype']==b['dtype'] and a['device']==b['device']
        and a['storage']!=b['storage'],'PRE_ROPE_REFERENCE_LAYOUT')
    proof=dict(schema=str(schema),inputs=inputs,options=options,actual_key=a,reference_key=b,
        identity_cos_sin=tensor_fact(control_values['cos_sin']),private_reference_only=True,
        binding_granted=False,qualification_granted=False)
    return dict(proof,sha256=fingerprint(proof))


def quantized(reference_proof,key,pre,result,valid,*,granularity,format):
    require(reference_proof['sha256']==fingerprint({k:v for k,v in reference_proof.items() if k!='sha256'}),
        'PRE_ROPE_REFERENCE_PROOF_CHANGED')
    require(same_region(reference_proof['actual_key'],tensor_fact(key))
        and same_region(reference_proof['reference_key'],tensor_fact(pre)),
        'PRE_ROPE_QUANT_INPUT_JOIN')
    require(granularity in ('token','head') and format in ('integer','floating'),
        'PRE_ROPE_QUANT_OPTIONS')
    require(isinstance(valid,torch.Tensor) and valid.numel()==1 and valid.dtype==torch.bool
        and bool(valid.item()),'PRE_ROPE_QUANT_REFUSED')
    output=tensor_fact(result)
    require(output['shape']==list(key.shape) and output['dtype']==str(key.dtype)
        and output['device']==str(key.device),'PRE_ROPE_QUANT_OUTPUT_LAYOUT')
    return dict(reference_sha256=reference_proof['sha256'],key=tensor_fact(key),reference=tensor_fact(pre),
        output=output,granularity=granularity,format=format,writer_proven=False)


def writer(reference_proof,quantization,actual_key,*,baseline):
    actual=tensor_fact(actual_key)
    if baseline:
        require(quantization is None and same_region(reference_proof['actual_key'],actual),
            'PRE_ROPE_BASELINE_WRITER_JOIN')
    else:
        require(quantization is not None and quantization['reference_sha256']==reference_proof['sha256'],
            'PRE_ROPE_QUANTIZATION_REQUIRED')
        output=quantization['output']
        # Runtime's torch.where(valid, replacement, key) allocates a distinct
        # private tensor. Its complete bytes, dtype and layout must still agree.
        require(all(output[k]==actual[k] for k in ('shape','dtype','device','sha256')),
            'PRE_ROPE_ACTUAL_WRITER_BYTES')
    return dict(reference_sha256=reference_proof['sha256'],actual_key=actual,baseline=baseline,
        real_cache_reader_proven=False,recovery_proven=False,binding_granted=False)
