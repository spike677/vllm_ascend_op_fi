"""A5 symbol resolution only. Do not dispatch a tensor or initialize a device."""
import hashlib
import importlib
import json
import pathlib
import traceback

assert not list(pathlib.Path('/dev').glob('davinci*')) and not pathlib.Path('/dev/devmm_svm').exists()
out=dict(devices=[],kernel_called=False,qualification_granted=False,modules={},schemas={})
for name in ('torch','torch_npu','cann_ops_transformer','vllm_ascend._build_info'):
    try:
        module=importlib.import_module(name)
        file=pathlib.Path(module.__file__)
        out['modules'][name]=dict(path=str(file),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            device_type=getattr(module,'__device_type__',None))
    except Exception:
        out['modules'][name]=dict(error=traceback.format_exc()[-650:])
for space,names in [('cann_ops_transformer',('sparse_flash_mla','sparse_flash_mla_metadata')),
                    ('npu',('npu_fused_infer_attention_score','npu_dynamic_block_quant','npu_scatter_nd_update_',
                            'npu_interleave_rope','npu_add_rms_norm','npu_quant_matmul','npu_moe_distribute_dispatch_v2'))]:
    for name in names:
        key=space+'::'+name
        try:
            item=getattr(getattr(importlib.import_module('torch').ops,space),name)
            rows={k:str(getattr(item,k)._schema) for k in item.overloads()}
            assert rows
            out['schemas'][key]=dict(status='SCHEMA_RESOLVED',signatures=rows)
        except Exception:
            out['schemas'][key]=dict(status='UNPROVEN',error=traceback.format_exc()[-480:])
pathlib.Path('/output/symbols.json').write_text(json.dumps(out,indent=2)+'\n')
