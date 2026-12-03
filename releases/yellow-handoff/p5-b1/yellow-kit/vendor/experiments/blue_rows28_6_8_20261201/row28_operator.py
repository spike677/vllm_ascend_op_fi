"""Native-only legal query partition controls on immutable real model Q/K/V."""
import ctypes, hashlib, json, os, subprocess, sys, traceback, uuid
from pathlib import Path


def run(rank):
    import torch, torch_npu
    torch.npu.set_device(rank)
    lib=ctypes.CDLL('/evidence/libobserver.so')
    lib.dcat_attention_observer_begin_v1.argtypes=[ctypes.c_char_p]
    lib.dcat_attention_observer_last_launch_v1.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_size_t]
    report=dict(rank=rank,pid=os.getpid(),cases=[],qualification_granted=False,status='STARTED')
    path=Path(f'/evidence/operator-{rank}.json')
    def save():path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    def native(q,k,v,label,batch=1):
        ident=uuid.uuid4().hex.encode();assert lib.dcat_attention_observer_begin_v1(ident)==0
        try:
            y=torch_npu.npu_fused_infer_attention_score(q,k,v,atten_mask=mask,input_layout='TND',
                    actual_seq_lengths=[q.shape[0]//batch*(i+1) for i in range(batch)],actual_seq_lengths_kv=[k.shape[0]//batch*(i+1) for i in range(batch)],
                    num_heads=q.shape[1],num_key_value_heads=k.shape[1],scale=.0625,sparse_mode=3,block_size=128)[0]
            torch.npu.synchronize()
            buf=ctypes.create_string_buffer(65536)
            rc=lib.dcat_attention_observer_last_launch_v1(ident,buf,65536)
            observation=json.loads(buf.value) if rc==0 else None
            return y,dict(label=label,call_id=ident.decode(),launch=observation,readback_rc=rc)
        finally:assert lib.dcat_attention_observer_end_v1()==0
    mask=torch.ones((2048,2048),dtype=torch.int8,device=f'npu:{rank}').triu(1)
    try:
        sources=sorted(Path('/previous').glob(f'pair-{rank}-*-b1-r*-0.pt'))
        # Retain the last stable repetition per shape.
        byshape={}
        for p in sources:byshape[p.name.split('-')[2]]=p
        for shape,p in sorted(byshape.items()):
            material=torch.load(p,weights_only=True,map_location='cpu')
            q,k,v=[material[n].to(f'npu:{rank}') for n in ('q','k','v')]
            baseline,launch=native(q,k,v,'baseline')
            case=dict(shape=shape,source=p.name,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    dtype=str(q.dtype),baseline_equals_model=bool(torch.equal(baseline.cpu(),material['original'])),launch=launch,partitions=[])
            batched,batch_launch=native(q.repeat(8,1,1),k.repeat(8,1,1),v.repeat(8,1,1),'same_qkv_batch8',batch=8)
            case['same_qkv_batch8']=dict(launch=batch_launch,changed_elements=int((baseline!=batched[:q.shape[0]]).sum()),max_abs=float((baseline.float()-batched[:q.shape[0]].float()).abs().max()))
            report['cases'].append(case);save()
            for tile in (32,64,128,256):
                parts=[];launches=[]
                for start in range(0,q.shape[0],tile):
                    end=min(start+tile,q.shape[0])
                    # sparse_mode=3 is bottom-right causal: K_len-Q_len=start.
                    # Thus local query i still sees precisely global keys[0:start+i+1].
                    y,obs=native(q[start:end],k[:end],v[:end],f'm{tile}:{start}:{end}')
                    parts.append(y);launches.append(obs)
                result=torch.cat(parts,dim=0);delta=(result.float()-baseline.float()).abs()
                case['partitions'].append(dict(query_tile=tile,changed_elements=int((result!=baseline).sum()),
                    last_row_changed_elements=int((result[-1]!=baseline[-1]).sum()),max_abs=float(delta.max()),
                    finite=bool(torch.isfinite(result).all()),same_key_set=True,launches=launches))
                save()
        report['status']='CONTROLS_COMPLETE_NOT_ACCEPTED';save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise


if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        children=[subprocess.Popen([sys.executable,__file__,str(r)]) for r in (0,1)]
        codes=[p.wait() for p in children]
        Path('/evidence/report.json').write_text(json.dumps(dict(exit_codes=codes,qualified=False)))
        raise SystemExit(int(any(codes)))
