"""Reviewed synchronous KV allocator layouts; no inference from model names."""
import hashlib
import inspect
import os
from pathlib import Path

from .persistent_kv_release import SOURCE_SHA
from .serving_context import require

OLD_IMAGE = 'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
NEW_IMAGE = 'sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
NEW_SOURCES = dict(
    step='7d1fd5b0f520a087e26459a06f9161e5ad710f71e9e39b5c1d8380d72c32a973',
    free_request='0f75e0e91ea22af8a79e80af4d187630c043509bdcd7b18098f4ec10e6b10c47',
    free='bd3ebe1055a1cdc12e05d4068de124fd2ed13005eb5fb3418a43d4f29d09a02d')


def expected_sources():
    image = os.environ.get('DCAT_IMAGE_DIGEST')
    require(image in (OLD_IMAGE, NEW_IMAGE), 'B3_KV_FRAMEWORK_IMAGE_UNREVIEWED')
    return dict(SOURCE_SHA if image == OLD_IMAGE else NEW_SOURCES)


def verify_sources(engine):
    expected = expected_sources()
    methods = dict(step=engine.step, free_request=engine.scheduler._free_request_blocks,
                   free=engine.scheduler.kv_cache_manager.free)
    actual = {}
    for key, method in methods.items():
        path = inspect.getsourcefile(inspect.unwrap(method))
        require(path is not None, 'B3_KV_FRAMEWORK_SOURCE_UNAVAILABLE')
        actual[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    require(actual == expected, 'B3_KV_FRAMEWORK_SOURCE_CHANGED')
    return actual


def full_attention_group(groups):
    """Select the actual allocator group and its allocation size, not kernel size."""
    expected_sources()  # Unsupported images cannot borrow a similar layout.
    modern = os.environ['DCAT_IMAGE_DIGEST'] == NEW_IMAGE
    selected = []
    for index, group in enumerate(groups):
        if modern:
            specs_by_layer = group.kv_cache_specs
            require(set(specs_by_layer) == set(group.layer_names), 'B3_KV_LAYER_SPEC_MISMATCH')
            specs = list(specs_by_layer.values())
        else:
            spec = group.kv_cache_spec
            specs = list(spec.kv_cache_specs.values()) if type(spec).__name__ == 'UniformTypeKVCacheSpecs' else [spec]
        if specs and all(type(spec).__name__ == 'FullAttentionSpec' for spec in specs):
            sizes = {spec.block_size for spec in specs}
            require(len(sizes) == 1 and all(type(size) is int and size > 0 for size in sizes),
                    'B3_KV_GROUP_BLOCK_SIZE_MISMATCH')
            require(group.layer_names and len(set(group.layer_names)) == len(group.layer_names),
                    'B3_KV_GROUP_LAYERS_INVALID')
            selected.append((index, list(group.layer_names), next(iter(sizes))))
    require(len(selected) == 1, 'B3_KV_SINGLE_FULL_ATTENTION_GROUP_REQUIRED')
    return selected[0]
