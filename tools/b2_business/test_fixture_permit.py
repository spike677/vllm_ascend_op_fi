"""Exercise the test RPC with the real deployment permit authority, CPU only."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance,remove_deployment_acceptance_permit


class PermitTests(unittest.TestCase):
    def test_selected_ordinary_and_persistent_and_reject_unknown(self):
        tree=ast.parse(Path(__file__).with_name('b2_fixture.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='b2_acceptance_permit')
        scope={'authority_for':authority_for}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'<actual-test-rpc>','exec'),scope)
        call=scope['b2_acceptance_permit']
        worker=SimpleNamespace(rank=0,model_runner=SimpleNamespace(model=object()),_suite_mechanisms=('18.api_half','external.row14_int8_token_post'),_suite_active='18.api_half')
        authority=configure_deployment_acceptance(worker,source='BLUE_COMBINATION',authorize_operator=lambda op,action:op=='product-acceptance')
        for name in worker._suite_mechanisms:
            worker._suite_active=name
            result=call(worker,name,'cpu-test','a'*64)
            self.assertFalse(result['acceptance_granted'])
            self.assertEqual(result['mechanism'],name)
            remove_deployment_acceptance_permit(worker,authority=authority,operator='product-acceptance')
        for name in ('unknown','18.api_half'):
            with self.assertRaisesRegex(ValueError,'SELECTED_CONFIGURED'):
                call(worker,name,'cpu-test','a'*64)


if __name__=='__main__':unittest.main()
