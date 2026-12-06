"""No-device checks of newly added request/queue boundaries."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from campaign import audit_clean,require_transport
from profile_executor import ProfileBoundary


class Next:
    def begin(self,step,control=None):return step,control
    def cli(self,path,label,verb,name):return name


class Adapter(ProfileBoundary,Next):pass


class Tests(unittest.TestCase):
    def test_transport_rejects_default_port_for_different_service(self):
        require_transport('http://127.0.0.1:18951\n','http://127.0.0.1:18951')
        with self.assertRaisesRegex(ValueError,'CFE_CONTROL_URL_MISMATCH'):
            require_transport('http://127.0.0.1:18949','http://127.0.0.1:18951')

    def test_names_keep_explicit_mapping(self):
        x=Adapter();x.plan={'public_names':{'b3.row17.spatial_padding':'vision.spatial_padding'}}
        self.assertEqual(x.cli(None,None,'inject','b3.row17.spatial_padding'),'vision.spatial_padding')
        self.assertEqual(x.cli(None,None,'list',''),'fault')
        self.assertEqual(x.cli(None,None,'inject','unknown'),'unknown')

    def test_deadline_allows_clean_and_audit_only(self):
        with tempfile.TemporaryDirectory() as d:
            x=Adapter();x.root=Path(d)
            (x.root/'window-state.json').write_text(json.dumps({'stop_new_work_epoch':time.time()-1}))
            self.assertEqual(x.begin('clean','clean'),('clean','clean'))
            self.assertEqual(x.begin('audit','audit'),('audit','audit'))
            for control in (None,'enable','measurement'):
                with self.assertRaisesRegex(RuntimeError,'WINDOW_SAFE_BOUNDARY_REACHED'):x.begin('next',control)

    def test_audit_requires_both_ranks_and_hccl_zero(self):
        value=dict(owner=None,recovery_required=False,**{k:0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions','hccl_state','hccl_buffer_bytes')})
        a=dict(exit_code=0,ranks=[dict(rank=i,ok=True,value=dict(value)) for i in (0,1)])
        self.assertTrue(audit_clean(a));a['ranks'][1]['value']['hccl_state']=1;self.assertFalse(audit_clean(a))
        a['ranks'].pop();self.assertFalse(audit_clean(a))


if __name__=='__main__':unittest.main()
