import copy,unittest
from shared_window_test import projection


class SharedReviewTests(unittest.TestCase):
    def test_repeat2_keeps_trusted_owner_and_observer_identity(self):
        import ast
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import Mock,patch
        from dcatpfi_effect.worker import State,ATTRIBUTE
        tree=ast.parse(Path(__file__).with_name('b2_fixture.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='b2_measurement')
        scope={};exec(compile(ast.Module(body=[method],type_ignores=[]),'<actual-test-RPC>','exec'),scope)
        authority=object();runner=NS(model=object());worker=NS(rank=1,model_runner=runner)
        observer=NS(begin=Mock());setattr(worker,ATTRIBUTE,State(authority,runner,runner.model,'owner',observer))
        with patch('dcatpfi_effect.worker._authorize',return_value=authority):
            with self.assertRaisesRegex(ValueError,'IDENTITY'):scope['b2_measurement'](worker,'other','begin',dict(phase='repeat2',teacher_forcing=False))
            observer.begin.assert_not_called()
            reply=scope['b2_measurement'](worker,'owner','begin',dict(phase='repeat2',teacher_forcing=False))
            observer.begin.assert_called_once_with('repeat2',teacher_forcing=False)
            self.assertEqual(reply['phase'],'repeat2')

    def test_request_join_ignores_batch_order_but_not_full_tensor_drift(self):
        before=dict(logits=[dict(logical_request=q,position=0,prefix_sha256='p'+q,sha256='l'+q) for q in ('a','b')],
            hidden_calls=[dict(request_tensors=[dict(logical_request=q,generation_position=0,tensors=[dict(sha256='h'+q)]) for q in ('a','b')])])
        after=copy.deepcopy(before);after['logits'].reverse();after['hidden_calls'][0]['request_tensors'].reverse()
        for r in after['logits']:r['statistics']=dict(fault_sha256=r.pop('sha256'))
        self.assertEqual(projection(before,True),projection(after,True))
        after['hidden_calls'][0]['request_tensors'][0]['tensors'][0]['sha256']='drift'
        self.assertNotEqual(projection(before,True),projection(after,True))

    def test_missing_duplicate_and_observation_errors_refuse(self):
        row=dict(logical_request='a',position=0,prefix_sha256='p',sha256='l')
        for data,reason in ((dict(logits=[row,row]),'DUPLICATE'),
            (dict(logits=[row],hidden_calls=[]),'JOIN_MISMATCH'),
            (dict(observation_errors=['missing']),'ASSOCIATION')):
            with self.assertRaisesRegex(ValueError,reason):projection(data,True)


if __name__=='__main__':unittest.main()
