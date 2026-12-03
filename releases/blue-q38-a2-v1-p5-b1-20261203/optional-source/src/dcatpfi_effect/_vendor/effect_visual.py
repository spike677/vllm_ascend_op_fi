"""Read-only API/Worker image association for scalar acceptance evidence."""
import hashlib
from .effect_raw import canonical


def feature_content_identity(feature):
    """Hash actual encoder inputs; runtime identifiers can be request UUIDs.

    No tensor is replaced, cached in vLLM, or supplied by the test controller.
    Include every processed field so geometry cannot borrow another image's ID.
    """
    import torch
    from .effect_raw import tensor_sha
    def describe(value):
        if torch.is_tensor(value):
            return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=tensor_sha(value))
        if isinstance(value,(tuple,list)):return [describe(v) for v in value]
        if isinstance(value,dict):return {k:describe(v) for k,v in sorted(value.items())}
        if value is None or type(value) in (str,int,float,bool):return value
        raise ValueError('EFFECT_IMAGE_INPUT_FIELD_UNSUPPORTED')
    data=getattr(feature,'data',None)
    if not data or getattr(feature,'modality',None)!='image':
        raise ValueError('EFFECT_IMAGE_REAL_ENCODER_INPUT_REQUIRED')
    fields={name:describe(field.data) for name,field in sorted(data.items())}
    if not {'pixel_values','image_grid_thw'}.issubset(fields):
        raise ValueError('EFFECT_IMAGE_PIXELS_AND_GEOMETRY_REQUIRED')
    return hashlib.sha256(canonical(dict(modality='image',fields=fields))).hexdigest()


def logical_request(choice, rank_phases):
    api_id=choice.get('api_request_id');tokens=choice.get('prompt_token_ids')
    image=choice.get('image_identity',{})
    if (not isinstance(api_id,str) or not api_id or not isinstance(tokens,list) or not tokens
            or any(not isinstance(image.get(k),str) or len(image[k])!=64 for k in ('pixel_sha256','encoded_sha256'))):
        raise ValueError('EFFECT_IMAGE_API_IDENTITY_REQUIRED')
    matches=[]
    for result in rank_phases:
        rows=result['phase']['logits']
        rows=[r for r in rows if r.get('external_request_id')==api_id or r.get('request_id')==api_id
              or str(r.get('request_id','')).startswith(api_id+'-')]
        logicals={r['logical_request'] for r in rows}
        ids={tuple(r.get('image_identifiers',[])) for r in rows}
        if len(logicals)!=1 or len(ids)!=1 or not rows or not next(iter(ids)):
            raise ValueError('EFFECT_IMAGE_WORKER_REQUEST_JOIN_UNPROVEN')
        images=list(next(iter(ids)));logical=next(iter(logicals))
        if logical!=hashlib.sha256(canonical(dict(prompt=tokens,images=images))).hexdigest():
            raise ValueError('EFFECT_IMAGE_PROMPT_IDENTITY_MISMATCH')
        matches.append((logical,images))
    if len(matches)!=2 or matches[0]!=matches[1]:raise ValueError('EFFECT_IMAGE_RANK_IDENTITY_MISMATCH')
    return matches[0][0]
