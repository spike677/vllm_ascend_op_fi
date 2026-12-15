"""Deterministic numerical controls. All activations and consumers here are synthetic."""
import hashlib
import json
from pathlib import Path
import torch
from fault_injection.b3.quant_squeeze import Span, Squeeze, transform
from fault_injection.b3.quant_squeeze_evidence import measure

MODES = [Squeeze('control'), Squeeze('shared_int8'), Squeeze('shared_7')] + [
    Squeeze(k,g) for k in ('requant_scale','outlier','transfer_only') for g in (1.25,2,8,64,256)]


def check_case(width):
    generator = torch.Generator().manual_seed(42)
    source = torch.randn(16, width, generator=generator).bfloat16()
    source[-1,-1] = -256
    saved = source.clone()
    scale = source.float().abs().amax(1)/127.
    q = torch.round(source.float()/scale[:,None]).to(torch.int8)
    spans = tuple(Span(str(i),i*2,i*2+2) for i in range(8))
    results=[]
    for spec in MODES:
        nq,ns,reason = transform(source,q,scale,spans,spec)
        if reason and spec.mode != 'control':raise RuntimeError(reason)
        if not torch.equal(source,saved): raise RuntimeError('SOURCE_CHANGED')
        stats = measure(source,q,scale,nq,ns,spans,spec)
        facts = stats['per_request']
        row = dict(mode=spec.mode,gain=spec.gain,lowest_scale=min(float(scale.min()),float(ns.min())),
                   reference_scale=[float(scale.min()),float(scale.max())],
                   used_scale=[float(ns.min()),float(ns.max())],
                   max_abs_code=int(nq.int().abs().max()),
                   occupied_codes=int(nq.unique().numel()))
        for name in ('code_changes','scale_changes','normal_code_changes','zeros_before','zeros_used',
                     'normal_elements','merged_normal_pairs'):
            row[name]=sum(e[name] for e in facts)
        for name in ('mae_before','mae_used'):
            row[name]=sum(e[name]*e['normal_elements'] for e in facts)/row['normal_elements']
        results.append(row)
    return dict(width=width,total_tokens=16,requests=8,seed=42,results=results)


def main():
    root=Path(__file__).resolve().parents[2]
    out=root/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/upgrade19'
    paths=[Path(__file__).resolve()]+sorted((root/'fault_injection/b3').glob('quant_squeeze*.py'))
    paths.extend(root/'fault_injection/b3'/name for name in ('primitives.py','quant.py'))
    doc=dict(scope='synthetic CPU math only',device='cpu',torch=torch.__version__,
             implementation={str(p.relative_to(root).as_posix()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
             inputs=[check_case(i) for i in (2048,4096)],
             real_qmm=False,model_loaded=False,qualification_granted=False)
    b=(json.dumps(doc,indent=2,sort_keys=True)+'\n').encode()
    (out/'row10-cpu.json').write_bytes(b)
    for case in doc['inputs']:
        print(case['width'],[(r['mode'],r['zeros_used'],r['merged_normal_pairs']) for r in case['results'] if r['gain'] in (1,64)])


if __name__=='__main__':main()
