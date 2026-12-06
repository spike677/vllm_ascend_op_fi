"""Read captured failure bytes and replay isolated operations, never a model."""
import base64,hashlib,json,pathlib,sys,time
import torch,torch_npu
from safetensors import safe_open

def raw(t):return t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
def sha(t):return hashlib.sha256(raw(t)).hexdigest()
def decode(r):
    data=base64.b64decode(r['raw_base64'],validate=True)
    assert len(data)==r['logical_bytes'] and hashlib.sha256(data).hexdigest()==r['logical_sha256']
    return torch.frombuffer(bytearray(data),dtype=torch.uint8).view(getattr(torch,r['dtype'].removeprefix('torch.'))).reshape(r['shape'])
def device(t):return t.contiguous().reshape(-1).view(torch.uint8).npu().view(t.dtype).reshape(t.shape)
def truncate(t):
    bits=t.contiguous().view(torch.int16)
    return torch.where((bits&0x7f80)!=0x7f80,bits&-128,bits).view(torch.bfloat16)
def head(x,w,*,fp32=False):
    out=torch.zeros((1,w.shape[0]),dtype=torch.bfloat16,device=x.device)
    for i in range(31,-1,-1):
        a,b=i*x.shape[1]//32,(i+1)*x.shape[1]//32
        left,right=x[:,a:b],w[:,a:b].T
        part=(left.float()@right.float()).to(torch.bfloat16) if fp32 else left@right
        out=truncate(out+truncate(part))
    return out

def main(index,output,model):
    index=pathlib.Path(index);output=pathlib.Path(output);start=time.monotonic()
    d=json.loads(index.read_bytes());rows=[];torch.set_num_threads(8)
    def save():output.write_text(json.dumps(dict(index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),model_instance_loaded=False,product_changed=False,rows=rows,seconds=time.monotonic()-start),indent=2))
    for name,entry in d['items'].items():
        if not name.startswith('kv.'):continue
        for s in entry['samples']:
            diag=s['diagnostic']
            if s['field']!='failure_input_diagnostic':continue
            if 'raw_base64' not in diag['expected_write']:continue
            torch.npu.set_device(s['rank']);expected=decode(diag['expected_write']);actual=decode(diag['actual_write']);v=device(expected)
            stages={'byte_upload':v,'clone':v.clone(),'where_true':torch.where(torch.tensor(True,device=v.device),v,torch.zeros_like(v))}
            r=dict(item=name,rank=s['rank'],sequence=s['sequence'],stage=diag['stage'],expected_sha256=sha(expected),actual_sha256=sha(actual),replay={k:sha(t) for k,t in stages.items()})
            r['where_matches_actual']=r['replay']['where_true']==r['actual_sha256'];rows.append(r);save()
    mapping=json.loads((pathlib.Path(model)/'quant_model_weights.safetensors.index.json').read_bytes())['weight_map']
    with safe_open(pathlib.Path(model)/mapping['lm_head.weight'],framework='pt',device='cpu') as f:
        weights=f.get_slice('lm_head.weight');assert weights.get_shape()==[248320,5120]
        for s in d['items']['lm_head.accumulation_precision']['samples']:
            q=s['diagnostic']
            if q['kind']!='LM_HEAD_ACTUAL_FAILED_INPUT':continue
            rank=s['rank'];torch.npu.set_device(rank);x=decode(q['input_last_row']);w=weights[rank*124160:(rank+1)*124160].to(torch.bfloat16)
            assert sha(w[q['difference_columns']])==q['weight_rows']['logical_sha256'];assert q['bias_columns'] is None
            dx,dw=device(x),device(w);a=head(x,w);b=head(dx,dw);c=head(x,w,fp32=True)
            # General diagnostic for this same event has full replacement/reference hashes.
            event=s['event_tensors'];r=dict(item='lm_head.accumulation_precision',rank=rank,weight_rows_match=True,input_sha256=sha(x),weight_shape=list(w.shape),
                actual_event_sha256=event['replacement']['logical_sha256'],cpu_event_sha256=event['reference']['logical_sha256'],
                cpu_bf16_replay=sha(a),device_independent_replay=sha(b),cpu_fp32_replay=sha(c),
                device_matches_actual=sha(b)==event['replacement']['logical_sha256'],cpu_reproduces_failure=sha(a)==event['reference']['logical_sha256'],fp32_matches_actual=sha(c)==event['replacement']['logical_sha256'])
            rows.append(r);save();del w,dw,dx,a,b,c;torch.npu.empty_cache()
    print(json.dumps(dict(rows=len(rows),seconds=time.monotonic()-start)))

if __name__=='__main__':main(*sys.argv[1:])
