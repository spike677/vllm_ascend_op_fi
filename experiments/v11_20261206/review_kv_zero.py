"""Replay the fixed CPU inputs; diagnose only, never relax a trace gate."""
import hashlib,json,sys,os,pathlib
if os.name=='nt':
    dll=pathlib.Path(r'C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\jxrlib\jxrlib\bin')
    handle=os.add_dll_directory(str(dll)) if dll.exists() else None
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from fault_injection.b3.primitives import key_quant


def digest(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def review(path):
    document=json.loads(pathlib.Path(path).read_bytes());generator=torch.Generator(device='cpu');generator.manual_seed(42)
    results=[];source=iter(document['results'])
    for device in ('npu:0','npu:1'):
        for count in (1,23):
            value=(torch.randn((count,2,256),generator=generator)*3).to(torch.bfloat16);pre=value.mul(0.75)
            for granularity in ('token','head'):
                for format in ('integer','floating'):
                    for phase in ('post','pre'):
                        actual=next(source);assert (actual['device'],actual['rows'],actual['granularity'],actual['format'],actual['scale_source'])==(device,count,granularity,format,phase)
                        reference,_=key_quant(value,granularity=granularity,format=format,pre_rope=pre if phase=='pre' else None)
                        assert digest(value)==actual['input_sha256'] and digest(reference)==actual['reference_sha256']
                        normalized=torch.where(reference==0,torch.zeros_like(reference),reference)
                        results.append(dict(device=device,rows=count,granularity=granularity,format=format,scale_source=phase,
                            original_match=actual['reference_sha256']==actual['actual_sha256'],zero_normalized_match=digest(normalized)==actual['actual_sha256']))
    assert next(source,None) is None
    return dict(status='DIAGNOSTIC_REVIEW',source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),cases=len(results),
                signed_zero_only=all(r['original_match'] or r['zero_normalized_match'] for r in results),
                results=results,formal_trace_accepted=False,product_or_reference_changed=False)


if __name__=='__main__':
    document=review(sys.argv[1]);pathlib.Path(sys.argv[2]).write_text(json.dumps(document,indent=2)+'\n');print(json.dumps({k:v for k,v in document.items() if k!='results'}))
