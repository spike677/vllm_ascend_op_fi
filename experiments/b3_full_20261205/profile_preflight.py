"""No-device request checks before a B.3 profile loads the model.

Token counts and image SHA are supplied by the tokenizer/fixture audit. This
does not infer eligibility from elapsed time or from a successful HTTP call.
"""
import hashlib
from pathlib import Path

PROFILES={
    'text':dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1,images=0),
    'b8':dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=8,images=0),
    '8k':dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1,images=0),
    'communication':dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1,images=0),
    'vision':dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1,images=1),
}


def check(item,profile,*,token_count=None,image=None,image_sha256=None,concurrent_requests=1):
    if profile not in PROFILES:raise ValueError('B3_PROFILE_UNKNOWN')
    name=item['name'];cfg=PROFILES[profile];temperature=item.get('temperature',0)
    if type(concurrent_requests) is not int or not 1<=concurrent_requests<=cfg['max_num_seqs']:
        raise ValueError('B3_PROFILE_CONCURRENCY')
    if item.get('seed',42)!=42 or item.get('max_tokens',4) not in (4,8):
        raise ValueError('B3_PROFILE_FIXED_SEED_SHORT_REQUEST')
    if name=='b3.row24.sampling_noise_bias' and (type(temperature) not in (int,float) or not 0<temperature<=2):
        raise ValueError('B3_SAMPLING_NOISE_REQUIRES_RANDOM_SAMPLING')
    if name=='b3.row10.batch_scale_crowding' and (profile!='b8' or concurrent_requests!=8):
        raise ValueError('B3_BATCH_REQUIRES_EIGHT_CONCURRENT_REQUESTS')
    if name=='b3.row6.position_clip' and (profile!='8k' or type(token_count) is not int or token_count<=4096):
        raise ValueError('B3_POSITION_CLIP_REQUIRES_REAL_THRESHOLD_CROSSING')
    if token_count is not None and (type(token_count) is not int or not 0<token_count<=cfg['max_model_len']-item.get('max_tokens',4)):
        raise ValueError('B3_PROFILE_CONTEXT_BOUNDS')
    visual=('.visual_' in name or '.spatial_padding' in name)
    if visual:
        if profile!='vision' or image is None or image_sha256 is None:raise ValueError('B3_VISUAL_FIXTURE_REQUIRED')
        path=Path(image)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=image_sha256:
            raise ValueError('B3_VISUAL_FIXTURE_SHA')
    if name.startswith('b3.row38.') and profile!='communication':raise ValueError('B3_COMMUNICATION_PROFILE_REQUIRED')
    return dict(status='REQUEST_CONFIGURATION_PASSED',profile=profile,configuration=dict(cfg),
                real_scheduler_join_required=concurrent_requests>1,npu_verified=False)
