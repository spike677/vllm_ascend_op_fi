"""Calibrate new acceptance references against captured actual failure inputs."""
import importlib.util,json,pathlib,sys,time
import torch,torch_npu
from safetensors import safe_open
folder=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(folder))
from actual_reference_replay import decode,device,sha
import fault_injection.b3
for name in ('acceptance_semantics','acceptance_reference','acceptance_copy_reference','acceptance_head_reference'):
    full='fault_injection.b3.'+name;spec=importlib.util.spec_from_file_location(full,folder/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[full]=module;spec.loader.exec_module(module)
from fault_injection.b3.acceptance_head_reference import head_reference
from fault_injection.b3.acceptance_reference import communication_reference
from fault_injection.b3.acceptance_copy_reference import mapped_reference

def main(index,output,model):
    d=json.loads(pathlib.Path(index).read_bytes());output=pathlib.Path(output);rows=[];start=time.monotonic();torch.set_num_threads(8)
    def save():output.write_text(json.dumps(dict(rows=rows,seconds=time.monotonic()-start,qualification_granted=False,product_changed=False),indent=2))
    for name,entry in d['items'].items():
        if name.startswith('kv.'):
            for s in entry['samples']:
                diag=s['diagnostic']
                if s['field']!='failure_input_diagnostic' or 'raw_base64' not in diag['expected_write']:continue
                torch.npu.set_device(s['rank']);source=decode(diag['expected_write']);actual=decode(diag['actual_write']);fallback=device(torch.zeros_like(source))
                got=mapped_reference(source,fallback,torch.tensor(True,device=fallback.device))
                rows.append(dict(item=name,rank=s['rank'],sequence=s['sequence'],stage=diag['stage'],reference_sha256=sha(got),actual_sha256=sha(actual),passed=sha(got)==sha(actual)));save()
        if name=='comm.allreduce_quant.entry':
            for s in entry['samples']:
                diag=s['diagnostic'];torch.npu.set_device(s['rank'])
                if 'raw_base64' not in diag['original_region']:raise ValueError('FULL_COMM_INPUT_REQUIRED')
                source=decode(diag['original_region']);got=communication_reference(device(source),evidence=True)
                target=s['event_tensors']['replacement']['logical_sha256']
                rows.append(dict(item=name,rank=s['rank'],reference_sha256=sha(got.value),actual_sha256=target,semantics=got.semantics,passed=sha(got.value)==target));save()
    model=pathlib.Path(model);mapping=json.loads((model/'quant_model_weights.safetensors.index.json').read_bytes())['weight_map']
    with safe_open(model/mapping['lm_head.weight'],framework='pt',device='cpu') as f:
        weights=f.get_slice('lm_head.weight')
        for s in d['items']['lm_head.accumulation_precision']['samples']:
            q=s['diagnostic']
            if q['kind']!='LM_HEAD_ACTUAL_FAILED_INPUT':continue
            rank=s['rank'];torch.npu.set_device(rank);x=decode(q['input_last_row']);w=weights[rank*124160:(rank+1)*124160].to(torch.bfloat16)
            assert sha(w[q['difference_columns']])==q['weight_rows']['logical_sha256']
            dw=device(w);got=head_reference(device(x),dw,evidence=True);target=s['event_tensors']['replacement']['logical_sha256']
            rows.append(dict(item='lm_head.accumulation_precision',rank=rank,reference_sha256=sha(got.value),actual_sha256=target,semantics=got.semantics,passed=sha(got.value)==target));save()
            del w,dw,got;torch.npu.empty_cache()
    assert all(r['passed'] for r in rows)
    print(json.dumps(dict(passed=len(rows),seconds=time.monotonic()-start)))
if __name__=='__main__':main(*sys.argv[1:])
