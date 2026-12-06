"""Read-only LM-head shard plus synthetic hidden values; no model instance."""
import hashlib,json,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import torch,torch_npu
from safetensors import safe_open
from fault_injection.b3.matmul import reverse_head_row
from head_reference_diagnostic import independent,sha


def main(model,output):
    model=pathlib.Path(model);output=pathlib.Path(output);output.parent.mkdir(exist_ok=False)
    index=model/'quant_model_weights.safetensors.index.json';mapping=json.loads(index.read_bytes())['weight_map']
    key='lm_head.weight';file=model/mapping[key]
    records=[];start=time.monotonic();g=torch.Generator().manual_seed(20261206)
    with safe_open(file,framework='pt',device='cpu') as archive:
        tensor=archive.get_slice(key);shape=tensor.get_shape();assert shape==[248320,5120],shape
        for rank in (0,1):
            torch.npu.set_device(rank);w=tensor[rank*124160:(rank+1)*124160].to(torch.bfloat16);dw=w.npu()
            for seed in (42,20261206):
                g.manual_seed(seed);x=torch.randn((1,5120),generator=g).to(torch.bfloat16);dx=x.npu()
                cpu=independent(x,w);actual=reverse_head_row(dx,dw);device=independent(dx,dw)
                a=actual.cpu();delta=(cpu.view(torch.int16)!=a.view(torch.int16)).nonzero().tolist()
                records.append(dict(rank=rank,seed=seed,input_sha256=sha(x),weight_shape=list(w.shape),
                    cpu=sha(cpu),actual=sha(actual),device_reference=sha(device),cpu_matches=sha(cpu)==sha(actual),device_matches=sha(device)==sha(actual),
                    differing_columns=[v[1] for v in delta[:16]],difference_count=len(delta)))
                (output.parent/'partial.json').write_text(json.dumps(records,indent=2))
            del w,dw,dx,actual,device
            torch.npu.empty_cache()
    report=dict(schema='b3.readonly_artifact_head_diagnostic.v1',model_instance_loaded=False,weights_written=False,weights_exported=False,
                model_path=str(model),index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),artifact=file.name,artifact_bytes=file.stat().st_size,
                tensor=key,cases=records,seconds=time.monotonic()-start)
    output.write_text(json.dumps(report,indent=2));print(json.dumps(dict(cases=len(records),cpu_differ=sum(not r['cpu_matches'] for r in records),device_differ=sum(not r['device_matches'] for r in records),seconds=report['seconds'])))


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
