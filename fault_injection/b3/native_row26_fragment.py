"""Exact FIA/residual mapping proofs; no replacement computation or writes."""
import torch
from .foundation_binding import require
from .native_region_probe import digest
from .row26 import maximum_rows
from .row26_geometry import dimensions


def fia(value,count,geometry):
    dimensions(**geometry)
    source_columns=geometry['source_columns']
    require(type(count) is int and 0<count<=maximum_rows(geometry['residual_columns']),'NATIVE26_ACTUAL_ROWS_OR_BUDGET')
    require(isinstance(value,torch.Tensor) and value.dtype==torch.bfloat16 and value.ndim>=2
        and value.shape[0]==count and value.numel()==count*source_columns,'NATIVE26_FIA_LAYOUT')
    flat=value.reshape(count,source_columns)
    require(flat.untyped_storage()._cdata==value.untyped_storage()._cdata,'NATIVE26_FIA_NO_COPY_VIEW')
    return flat


def residual(source,target,geometry):
    dimensions(**geometry)
    source_columns=geometry['source_columns'];residual_columns=geometry['residual_columns']
    require(source.ndim==2 and source.shape[1]==source_columns,'NATIVE26_SOURCE_LAYOUT')
    count=source.shape[0]
    require(0<count<=maximum_rows(residual_columns) and target.shape==(count,residual_columns) and target.dtype==source.dtype==torch.bfloat16
        and target.device==source.device and target.is_contiguous() and not target.requires_grad,
        'NATIVE26_RESIDUAL_LAYOUT')
    require(target.untyped_storage()._cdata!=source.untyped_storage()._cdata,'NATIVE26_FIA_RESIDUAL_ALIAS')
    return dict(rows=count,source_columns=source_columns,residual_columns=residual_columns,
        source_sha256=digest(source),residual_sha256=digest(target),suffix_sha256=digest(target[:,source_columns:]),
        max_rows=maximum_rows(residual_columns),dtype=str(target.dtype))


def replacement(source,target,actual,geometry):
    proof=residual(source,target,geometry)
    source_columns=geometry['source_columns']
    require(actual.shape==target.shape and actual.dtype==target.dtype and actual.device==target.device
        and actual.is_contiguous() and actual.untyped_storage()._cdata not in
        (source.untyped_storage()._cdata,target.untyped_storage()._cdata),'NATIVE26_PRIVATE_REPLACEMENT')
    require(digest(actual[:,:source_columns])==proof['source_sha256']
        and digest(actual[:,source_columns:])==proof['suffix_sha256'],'NATIVE26_PREFIX_SUFFIX_BYTES')
    return dict(proof,replacement_sha256=digest(actual))


def reader(schema,args,kwargs,target,result):
    values={f.name:v for f,v in zip(schema.arguments,args)}
    require(not set(values)&set(kwargs),'NATIVE26_DUPLICATE_READER_ARGUMENT')
    values.update(kwargs)
    matches=[f for f in schema.arguments if isinstance(values.get(f.name),torch.Tensor)
        and values[f.name].data_ptr()==target.data_ptr() and values[f.name].shape==target.shape]
    require(len(matches)==1 and matches[0].alias_info is None
        and not any(f.alias_info and f.alias_info.is_write for f in schema.arguments),'NATIVE26_READER_SCHEMA')
    from .runtime import tensors
    require(not any(t.untyped_storage()._cdata==target.untyped_storage()._cdata for t in tensors(result)),
        'NATIVE26_LEGAL_RETURN_ALIAS')
    return dict(schema=str(schema),parameter=matches[0].name,returned_alias=False)
