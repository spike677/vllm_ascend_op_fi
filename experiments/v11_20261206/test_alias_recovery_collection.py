import pathlib
import tempfile
import unittest
from unittest.mock import patch
import contract_c_alias_cases as cases


class AliasRecoveryCollectionTests(unittest.TestCase):
    def run_case(self, *, mismatch=True, clean_error=False, recovery_error=False):
        record=dict(requests=[{},{}],stages=dict(baseline=['base','base'],
            fault=['fault','old' if mismatch else 'new'],restored=['base','base']))
        calls=[];saved={}
        def cli(folder,verb,name):
            calls.append(verb)
            if verb=='inject':return dict(verification=dict(status='HIT_AND_CONSUMER_PROVEN',fault=dict(output=['fault'])))
            if verb=='query':return dict(ranks=[dict(ok=True,value=dict(failure=None,
                targets=[dict(applied=2,consumed=2,failed=0)]))])
            if verb=='clean' and clean_error:raise RuntimeError('CLEAN_FAILED')
            return {}
        def generate(folder,index,body):
            calls.append(folder.name)
            if folder.name=='restored' and recovery_error:return ['wrong']
            return ['new' if folder.name=='fault' else 'base']
        with tempfile.TemporaryDirectory() as tmp, patch.object(cases.w,'ROOT',pathlib.Path(tmp)), \
            patch.object(cases.w,'STATE',dict(source_manifest_sha256='test')), \
            patch.object(cases.w,'state'),patch.object(cases.w,'save',side_effect=lambda n,v:saved.update({n.replace('\\','/'):v})), \
            patch.object(cases,'cli',side_effect=cli),patch.object(cases,'generate',side_effect=generate), \
            patch.object(cases,'flatten_output',side_effect=lambda x:x),patch.object(cases,'rpc',return_value=[]), \
            patch.object(cases,'zero'),patch.object(cases,'stop_capture'):
            error=None
            try:cases.checks('attention.alias_write_loss',record)
            except (AssertionError,RuntimeError) as exc:error=str(exc)
            return calls,saved,error,list(cases.w.STATE.get('completed',[]))

    def test_fault_mismatch_collects_recovery_but_remains_failed(self):
        calls,saved,error,completed=self.run_case()
        self.assertLess(calls.index('clean'),calls.index('restored'))
        self.assertEqual(calls.count('restored'),2)
        review=saved['items/attention_alias_write_loss/review.json']
        self.assertEqual(review['status'],'FAILED')
        self.assertTrue(review['baseline_restored_equal'])
        self.assertFalse(review['full_logits_equal_to_c22'])
        self.assertEqual(error,'C22_FAULT_DIFFER:attention.alias_write_loss')
        self.assertEqual(completed,[])

    def test_failed_clean_never_starts_recovery_requests(self):
        calls,saved,error,completed=self.run_case(clean_error=True)
        self.assertNotIn('restored',calls)
        self.assertEqual(error,'CLEAN_FAILED')
        self.assertEqual(completed,[])

    def test_recovery_mismatch_still_refuses(self):
        calls,saved,error,completed=self.run_case(recovery_error=True)
        self.assertEqual(error,'C22_RESTORED_DIFFER:attention.alias_write_loss')
        self.assertEqual(completed,[])

    def test_exact_fault_and_recovery_pass(self):
        calls,saved,error,completed=self.run_case(mismatch=False)
        self.assertIsNone(error)
        self.assertEqual(completed,['attention.alias_write_loss'])
        self.assertEqual(saved['items/attention_alias_write_loss/review.json']['status'],'PASSED')
