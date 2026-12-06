"""Bounded raw inputs at the first acceptance mismatch; never changes a verdict."""
import base64
import torch
from .acceptance_trace import tensor_record


def raw(value):
    record=tensor_record(value)
    if record['logical_bytes']>512*1024:raise ValueError('B3_DIAGNOSTIC_INPUT_BUDGET')
    data=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    record['raw_base64']=base64.b64encode(data).decode('ascii')
    return record


def differences(left,right,limit=16):
    if left.shape!=right.shape or left.dtype!=right.dtype:raise ValueError('B3_DIAGNOSTIC_LAYOUT')
    a=left.detach().cpu().contiguous();b=right.detach().cpu().contiguous()
    size=a.element_size()
    mask=(a.reshape(-1).view(torch.uint8).reshape(-1,size)!=b.reshape(-1).view(torch.uint8).reshape(-1,size)).any(dim=1)
    return torch.nonzero(mask).flatten()[:limit].tolist(),int(mask.sum())


def reference_failure(trace,event,producer,expected,actual):
    if getattr(trace,'reference_input_diagnostic_taken',False):return
    positions,count=differences(actual,expected)
    if not count:return
    trace.reference_input_diagnostic_taken=True
    def bounded(value):
        if value.numel()*value.element_size()<=512*1024:return raw(value)
        selected=[i for i in positions if i<value.numel()]
        return dict(**tensor_record(value),capture_scope='DIFFERENCE_ELEMENTS',positions=selected,
                    selected=raw(value.detach().reshape(-1)[selected]))
    trace.events[event]['reference_input_diagnostic']=dict(kind='ACTUAL_REFERENCE_FAILED_INPUT',stage='REFERENCE',
        producer=bounded(producer),expected_write=bounded(expected),actual_write=bounded(actual),
        difference_positions=positions,different_elements=count,root_cause='UNCLASSIFIED')


def head(runtime,site,x,weight,bias,actual,reference,operator):
    trace=runtime.acceptance_trace
    if trace is None or getattr(trace,'head_diagnostic_taken',False):return
    positions,count=differences(actual[-1:],reference[-1:])
    if not count:return
    trace.head_diagnostic_taken=True
    row=dict(kind='LM_HEAD_ACTUAL_FAILED_INPUT',operator=operator,site=site,
             frame=runtime.sequence,request_ids=list(runtime.request_ids),different_elements=count,
             difference_columns=positions,input_last_row=raw(x[-1:]),weight_shape=list(weight.shape),
             weight_stride=list(weight.stride()),weight_rows=raw(weight[positions]),
             actual_columns=raw(actual[-1:,positions]),reference_columns=raw(reference[-1:,positions]),
             bias_columns=raw(bias.reshape(-1)[positions]) if bias is not None else None,
             root_cause='UNCLASSIFIED',full_weight_source='immutable model artifact and rank partition identity')
    runtime._acceptance_head_diagnostic=row


def slot(runtime,event,expected,actual,*,stage='ACTUAL_WRITE'):
    trace=runtime.acceptance_trace
    if stage not in ('ACTUAL_WRITE','REFERENCE'):raise ValueError('B3_DIAGNOSTIC_STAGE')
    flag='slot_diagnostic_taken' if stage=='ACTUAL_WRITE' else 'slot_reference_diagnostic_taken'
    if getattr(trace,flag,False):return
    positions,count=differences(actual,expected)
    if not count:return
    setattr(trace,flag,True)
    def bounded(value):
        if value.numel()*value.element_size()<=512*1024:return raw(value)
        # Keep the complete hash plus exact selected words; never truncate a
        # tensor while claiming the resulting sample is its complete input.
        return dict(**tensor_record(value),capture_scope='DIFFERENCE_ELEMENTS',
                    positions=positions,selected=raw(value.detach().reshape(-1)[positions]))
    trace.events[event]['failure_input_diagnostic']=dict(kind='KV_SLOT_ACTUAL_FAILED_INPUT',
        stage=stage,
        difference_positions=positions,different_elements=count,expected_write=bounded(expected),
        actual_write=bounded(actual),root_cause='UNCLASSIFIED')
