"""Owner-bound 0.30 overlap producer -> actual QMM adapter.

Quantized inputs are never reconstructed. Unsupported native/input or row39
branches continue the framework call without injection and record a refusal.
"""
import dataclasses
import inspect
import types
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .prepared_linear import PreparedInputLedger
from .stack import source_matches

HANDLERS=frozenset(('saturation','requant','floor','batch','scale_over','scale_transfer','requant_output'))

def declared_prepared_type(runtime,scheme):
    prepare=inspect.getattr_static(type(scheme),'prepare_input_for_overlap',None)
    if prepare is None:return None
    actual=inspect.getattr_static(scheme,'prepare_input_for_overlap',None)
    if not (actual is prepare or isinstance(actual,types.MethodType) and actual.__self__ is scheme and actual.__func__ is prepare):
        raise ValueError('M4_PREPARE_FOREIGN_BINDING')
    function=inspect.getattr_static(type(scheme),'apply',None)
    if not isinstance(function,types.FunctionType):raise ValueError('M4_PREPARED_APPLY_DECLARATION_REQUIRED')
    declared=function.__globals__.get('PreparedLinearInput')
    if declared is None:
        # An inherited default prepare method is not proof of overlap support.
        return None
    if not isinstance(declared,type) or not dataclasses.is_dataclass(declared) or tuple(f.name for f in dataclasses.fields(declared))!=('quantized','scale','output_dtype'):
        raise ValueError('M4_PREPARED_DATACLASS_UNPROVEN')
    if not isinstance(prepare,types.FunctionType) or prepare.__globals__.get('PreparedLinearInput') is not declared:
        raise ValueError('M4_PREPARED_PRODUCER_TYPE_MISMATCH')
    if runtime.model_device.type!='cpu' and not source_matches(runtime,'quant.prepared',inspect.getsourcefile(declared)):
        raise ValueError('M4_PREPARED_DECLARATION_SOURCE_CHANGED')
    return declared

def context(r,site,declared):
    return dict(declared_type=declared,site=site,owner=r.owner,generation=r.generation,
                frame=r.sequence,request_ids=tuple(r.request_ids))

def refused(r,site,error):
    from .daily_recovery import unproven
    if not unproven(r,str(error),site=site):r.failure=r.failure or str(error)
    r.counts[r.indices[site],2].add_(1)

def install_producer(r,site,module,scheme):
    declared=declared_prepared_type(r,scheme)
    if declared is None:return None
    if not hasattr(r,'prepared_input_ledger'):r.prepared_input_ledger=PreparedInputLedger()
    original=scheme.prepare_input_for_overlap
    def prepare(layer,x,*args,**kwargs):
        result=original(layer,x,*args,**kwargs)
        if r.owner is None or getattr(r,'daily_suspended',False) or site not in r.indices or r.recipe['kind']!='quant' or r.recipe['handler'] not in HANDLERS or result is None:
            return result
        with _disable_current_modes():
            try:
                if layer is not module:raise ValueError('M4_PREPARED_LAYER_IDENTITY_CHANGED')
                if not r.in_step:raise ValueError('M4_PREPARED_OUTSIDE_MODEL_FRAME')
                from .shared_prepared_runtime import produce
                shared=produce(r,site,result,x,declared)
                if shared is not None:return shared
                r.prepared_input_ledger.record(result,x,**context(r,site,declared))
            except ValueError as error:refused(r,site,error)
        return result
    r._pin(scheme,'prepare_input_for_overlap',prepare,permanent=True)
    return declared

def apply_prepared(r,site,declared,original,layer,value,args,kwargs):
    if site in getattr(r,'shared_prepared_sites',{}):
        from .shared_prepared_runtime import apply as shared_apply
        return shared_apply(r,site,declared,original,layer,value,args,kwargs)
    with _disable_current_modes():
        try:
            store=getattr(r,'contract_store',None)
            if store is not None and store.bindings.get('C06',{}).get('status')!='PASS':
                raise ValueError('B3_PREPARED_C06_UNPROVEN')
            if r.recipe['kind']!='quant' or r.recipe['handler'] not in HANDLERS:
                raise ValueError('M4_PREPARED_HANDLER_NOT_ADAPTED')
            if declared is None or not r.in_step:raise ValueError('M4_PREPARED_PRODUCER_NOT_OBSERVED')
            source,q,scale=r.prepared_input_ledger.consume(value,**context(r,site,declared))
        except ValueError as error:
            refused(r,site,error);source=None
    if source is None:return original(layer,value,*args,**kwargs)
    from .quant import QuantMode
    mode=QuantMode(r,site,source,prepared_pair=(q,scale))
    with mode:result=original(layer,value,*args,**kwargs)
    if mode.calls!=1:mode.failed('B3_SINGLE_REAL_QMM_REQUIRED')
    return result

def end_frame(r):
    shared=getattr(r,'shared_prepared_ledger',None)
    if shared is not None:
        for record in shared.records.values():
            site=record.context[0]
            if site in r.indices:refused(r,site,'SHARED_PREPARED_CONSUMER_INCOMPLETE')
    ledger=getattr(r,'prepared_input_ledger',None)
    if ledger is not None and ledger.records:
        for record in ledger.records.values():
            site=record.context[0]
            if site in r.indices:refused(r,site,'M4_PREPARED_UNCONSUMED_INPUT')

def clear_after_recovery(r):
    shared=getattr(r,'shared_prepared_ledger',None)
    if shared is not None:shared.clear_after_recovery()
    ledger=getattr(r,'prepared_input_ledger',None)
    if ledger is not None:ledger.clear_after_recovery()

def pending(r):
    ledger=getattr(r,'prepared_input_ledger',None)
    shared=getattr(r,"shared_prepared_ledger",None)
    return (len(ledger.records) if ledger is not None else 0)+(len(shared.records) if shared is not None else 0)
