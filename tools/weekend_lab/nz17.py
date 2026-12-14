"""Isolated allocation on device 0 of this job only. No model or cache references."""
import json,torch,torch_npu,traceback
from pathlib import Path
from fault_injection.b3.storage import Snapshot
from control import first_failure

def probe():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    results=[]
    def check(label,op):
        row=dict(operation=label)
        results.append(row)
        try:
            value=op()
            torch.npu.synchronize()
            row.update(ok=True)
            return value
        except Exception as exc:
            row.update(ok=False,**first_failure(exc))
            raise
    try:
        origin=torch.arange(1280*4096,dtype=torch.int32).reshape(1280,4096).to(torch.int8)
        base=check('ND allocation',lambda:origin.npu())
        w=check('npu_format_cast(ND,29)',lambda:torch_npu.npu_format_cast(base,29))
        assert torch_npu.get_npu_format(w)==29
        snap=check('snapshot',lambda:Snapshot(w,1<<26))
        assert snap.size==w.numel()
        try:
            x=check('INT8 NZ to int16',lambda:w.to(torch.int16))
            y=check('int16 + 96',lambda:x+96)
            z=check('clamp',lambda:y.clamp(-128,127))
            out=check('to int8',lambda:z.to(torch.int8))
            check('count changed',lambda:(w!=out).count_nonzero().item())
            check('original copy',lambda:w.copy_(out))
            check('original comparison',lambda:torch.equal(w,out))
        except Exception:pass
        finally:results.append(dict(original_restore=snap.restore()))
        for name,region in [('row',slice(10,13)),('slot',slice(34,35))]:
            try:
                nd=check(name+' npu_format_cast NZ to ND',lambda:torch_npu.npu_format_cast(w,2))
                assert nd.data_ptr()!=w.data_ptr() and torch_npu.get_npu_format(nd)==2
                expected=origin.clone()
                expected[region].zero_()
                check(name+' logical zero',lambda:nd[region].zero_())
                back=check(name+' convert to NZ',lambda:torch_npu.npu_format_cast(nd,29))
                assert torch_npu.get_npu_format(back)==29 and back.dtype==w.dtype and back.shape==w.shape
                check(name+' original storage copy',lambda:w.copy_(back))
                snap.check()
                assert snap.digest()!=snap.before_sha256
                actual=check(name+' logical readback',lambda:torch_npu.npu_format_cast(w,2).cpu())
                assert torch.equal(actual,expected)
                results.append(dict(verified=name))
            except Exception as exc:
                results.append(dict(region=name,**first_failure(exc)))
            finally:results.append(dict(region=name,restore=snap.restore()))
    except Exception as exc:results.append(first_failure(exc))
    finally:
        Path('/evidence/nz17.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':probe()
