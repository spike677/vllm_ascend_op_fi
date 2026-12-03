import sys
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from dcatpfi_effect.observer import SafeObserver,MAXIMUM_BYTES
from dcatpfi_effect.worker import control,ATTRIBUTE,State


class SafeObserverTests(unittest.TestCase):
    def test_package_import_does_not_load_observers_or_torch(self):
        p=subprocess.run([sys.executable,'-c',"import sys,dcatpfi_effect; assert 'torch' not in sys.modules; assert 'dcatpfi_effect.observer' not in sys.modules"],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_one_rank_error_preserves_outputs_and_reports_failure_at_control_boundary(self):
        a,b=[SafeObserver(SimpleNamespace(),owner='o',rank=rank) for rank in (0,1)]
        a.begin('baseline');b.begin('baseline');output=object()
        def bad(*args):raise ValueError('NO_ROW_JOIN')
        self.assertIsNone(a._hook('logits',bad,None,(),output))
        self.assertIsNone(a.sample(None,(),output))
        self.assertEqual(a.end()['failure']['reason'],'NO_ROW_JOIN')
        self.assertIsNone(b.first_failure)
        self.assertEqual(a.close()['retained_tensor_bytes'],0)
        b.close()

    def test_cleanup_clears_ram_even_if_handle_removal_fails(self):
        observer=SafeObserver(None,owner='o',rank=0)
        observer.statistics.saved['x']=object();observer.statistics.bytes=100
        def bad():raise RuntimeError('REMOVE_FAILED')
        observer.hooks=[SimpleNamespace(remove=bad)]
        row=observer.close()
        self.assertFalse(row['cleanup_complete']);self.assertEqual(row['retained_tensor_bytes'],0)
        self.assertEqual(observer.statistics.saved,{})

    def test_authority_and_owner_checked_before_close_and_budget_is_bounded(self):
        worker=SimpleNamespace(rank=0,model_runner=SimpleNamespace(model=object()))
        module='demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization.authority_for'
        with patch(module,return_value=None),self.assertRaises(PermissionError):
            control(worker,operator='user',owner='o',action='close')
        authority=SimpleNamespace(authorize_operator=lambda *args:True)
        setattr(worker,ATTRIBUTE,State(authority,worker.model_runner,worker.model_runner.model,'other',object()))
        with patch(module,return_value=authority),self.assertRaisesRegex(RuntimeError,'OWNER'):
            control(worker,operator='trusted',owner='o',action='close')
        for value in (True,MAXIMUM_BYTES+1,0):
            with self.assertRaises(ValueError):SafeObserver(None,owner='o',rank=0,maximum_bytes=value)
