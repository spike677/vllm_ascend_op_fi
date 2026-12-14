"""CPU check of extracted 0.32rc1 functions with the original PNG test input."""
import ast,base64,io,math,json,sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from PIL import Image,ImageOps
from v4_1214 import ROOT,OUT,sha,pack
sys.path.insert(0,str(ROOT))
from tools.effect_visual_runner import fixture_images
from dcatpfi_tools.position_products import Products

def main():
    report=json.loads((OUT/'development-v41.json').read_bytes())
    sources=next(j['source'] for j in report['jobs'] if j['row']==16)
    root=ROOT/'.codex-tmp/ds14'/report['source_version']/'vllm_ascend'
    namespace=dict(globals())
    for s,names in [(sources[0],{'llm_grid','num_image_tokens','solve_resize_ratio','safe_resize','load_image'}),
                    (sources[-1],{'DeepseekV41PatchEmbed'})]:
        src=(root/s['file']).read_bytes()
        assert sha(src)==s['sha256']
        tree=ast.parse(src)
        tree.body=[n for n in tree.body if getattr(n,'name','') in names]
        assert len(tree.body)==len(names)
        exec(compile(tree,s['file'],'exec'),namespace)
    from v41_micro import projected
    image=base64.b64decode(fixture_images()[0][0].split(',')[1])
    cfg=json.loads(projected()[0]['config.json'])['vision_config']
    assert cfg['num_hidden_layers']==32
    rgb=Image.open(io.BytesIO(image))
    x,h,w,a,b=namespace['load_image'](rgb,patch_size=cfg['patch_size'],downsample_ratio=cfg['downsample_ratio'],
              max_n_token=cfg['max_image_tokens'],min_pixels=cfg['min_pixels'],max_wh_ratio=cfg['max_wh_ratio'])
    assert x.shape==(h*w,3,14,14) and x.dtype==torch.bfloat16
    torch.manual_seed(42)
    module=namespace['DeepseekV41PatchEmbed'](SimpleNamespace(vision_patch_size=14,vision_dim=1024)).bfloat16()
    events={}
    with torch.no_grad():
        before=module(x)
        with Products(module,events,lambda t:list(t.shape)):
            current=module(x)
        assert torch.equal(current,before) and torch.equal(module(x),before)
    assert before.shape==(h*w,1024) and events['proj']['dispatch_calls']==1
    result=dict(stage='CPU_PREPROCESS_AND_PROJECTION_ONLY',qualification_granted=False,
        fixture_sha256=sha(image),original_size=rgb.size,grid=[h,w],llm_grid=[a,b],
        tokens=namespace['num_image_tokens'](a,b),patches=list(x.shape),projection=events['proj'],
        exact_equal=True,source_sha256=[s['sha256'] for s in (sources[0],sources[-1])])
    print(result)
    (OUT/'vision-cpu.json').write_bytes(pack(result))

if __name__=='__main__':main()
