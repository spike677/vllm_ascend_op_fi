"""Shared source pins for the historical row 12 contract, independent of a provider."""
import hashlib
import inspect
from pathlib import Path


def audit_sources(require):
    from vllm.model_executor.layers import vocab_parallel_embedding,utils
    from vllm_ascend.ops import vocab_parallel_embedding as ascend
    pairs=((vocab_parallel_embedding,'60b116e260d5438513c9bb60370306eed5e9b0ce612bfbe0a3885e64fdf0587b'),
        (ascend,'a4a8517abc3a4f8494f27cc4cc3a876264ef8fea8cfc6de9abdbaf75d42c3b24'),
        (utils,'8d732d33cbc9ebcf18eba9ec3ef3ecedd46d0fc1405beff97d2854fadb7532fd'))
    for obj,sha in pairs:
        require(hashlib.sha256(Path(inspect.getsourcefile(obj)).read_bytes()).hexdigest()==sha,'LM_HEAD_SOURCE_CHANGED')
