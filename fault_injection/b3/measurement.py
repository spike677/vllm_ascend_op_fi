"""Read-only fixed-token scoring at a control boundary, never in a model hook."""
import hashlib
import torch


def score_record(records, request_id, position, token_id, vocabulary):
    if (not isinstance(request_id,str) or not request_id or type(position) is not int or position<0
            or type(token_id) is not int or type(vocabulary) is not int or not 0<=token_id<vocabulary):
        raise ValueError('B3_SCORE_REQUEST_TOKEN_POSITION_INVALID')
    matched=[(rid,steps) for rid,steps in records.items()
             if rid==request_id or rid.startswith(request_id+'-')]
    if len(matched)!=1:raise ValueError('B3_SCORE_EXACT_SINGLE_REQUEST_REQUIRED')
    rid,steps=matched[0]
    if position>=len(steps):raise ValueError('B3_SCORE_POSITION_NOT_CAPTURED')
    record=steps[position]
    if record.get('request_row_join') is not True:raise ValueError('B3_SCORE_ROW_JOIN_UNPROVEN')
    full=record.get('full')
    if not isinstance(full,torch.Tensor):raise ValueError('B3_SCORE_MEASUREMENT_NOT_CAPTURED')
    if full.ndim!=2 or full.shape[0]!=1 or full.shape[1]<vocabulary:
        raise ValueError('B3_SCORE_VOCABULARY_SHAPE')
    # Match the float32 log-softmax definition; do not include padded columns.
    full=full.detach().float().cpu();values=full[0,:vocabulary]
    flags={name:int(fn(values).sum()) for name,fn in
           (('nan',torch.isnan),('posinf',torch.isposinf),('neginf',torch.isneginf))}
    finite=not any(flags.values())
    logprob=float(torch.log_softmax(values,dim=-1)[token_id]) if finite else None
    return dict(request_id=rid,position=position,token_id=token_id,vocabulary=vocabulary,
                status='FINITE' if finite else 'UNDEFINED_NONFINITE_LOGITS',logprob=logprob,
                nll=-logprob if finite else None,flags=flags,
                logits_sha256=hashlib.sha256(full.numpy().tobytes()).hexdigest())
