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
        for name,region in [('row',slice(10,13)),('slot',slice(34,35))]:
            try:
                nd=check(name+' npu_format_cast NZ to ND',lambda:torch_npu.npu_format_cast(w,2))
                assert nd.data_ptr()!=w.data_ptr() and torch_npu.get_npu_format(nd)==2
                expected=origin.clone()
                expected[region].zero_()
                check(name+' logical zero',lambda:nd[region].zero_())
                assert torch.equal(nd.cpu(),expected),'ND_LOGICAL_DRIFT'
                back=check(name+' convert to NZ',lambda:torch_npu.npu_format_cast(nd,29))
                assert torch_npu.get_npu_format(back)==29 and back.dtype==w.dtype and back.shape==w.shape
                replica=Snapshot(back,1<<26)
                results.append(dict(before=snap.before_sha256,updated=replica.before_sha256))
                assert torch.equal(torch_npu.npu_format_cast(back,2).cpu(),expected),'CONVERSION_DRIFT'
                assert replica.before_sha256!=snap.before_sha256 and replica.size==snap.size,'PHYSICAL_DRIFT'
                check(name+' original storage copy',lambda:w.copy_(back))
                assert snap.digest()==replica.before_sha256,'COPY_DRIFT'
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
        Path('/evidence/layout17.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':probe()
