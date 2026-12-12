"""Reviewed source omissions discovered by frozen V2-Lite prospective trials.

Only exact image/file hashes are supplemented. Actual callables, dispatch,
consumers and restoration remain subject to the existing component checks.
"""
SOURCES = {
 'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702': {
  'vllm_ascend/quantization/method_adapters.py': '6cff93c740685821e773333f65f193044962c560e9dee136759acb1994efd6b1',
  'vllm_ascend/patch/worker/patch_distributed.py': '0fcc178ed9497705df47bdab59649ae59dc452f99121f95b43cd10cdc3efc411'},
 'sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7': {
  'vllm_ascend/patch/worker/patch_distributed.py': '9f6dd6636231fabefac8b079746467b2a0e68bd32a93484506f61a07a57b7e2a',
  'vllm/v1/sample/ops/topk_topp_sampler.py': '11b95fe299ff5b23a05e19e3cc81593a7a2f5aed5f74259f343d40d9e633b5d4'}
}

def supplement(image,rules):
    if rules is None:
        from .official_v1_norm import reviewed
        from .official_v4 import reviewed as v4
        return reviewed(image) or v4(image)
    if image not in SOURCES:return rules
    sources=dict(rules['sources'])
    for path,digest in SOURCES.get(image,{}).items():
        if path in sources and sources[path]!=digest:raise ValueError('M2_REVIEWED_SOURCE_CONFLICT:'+path)
        sources[path]=digest
    return dict(rules,sources=sources)
