import contextlib
import unittest
from types import SimpleNamespace
from dcatpfi_effect.host import MeasurementSession,MeasurementFailure


class HostCleanup(unittest.TestCase):
    def fixture(self, fail_action='end', fail_phase='fault', enable_error=False):
        events=[];state={'phase':None}
        client=SimpleNamespace(identity=SimpleNamespace(owner='owner'),bound=False)
        client.capabilities=lambda:[dict(mechanism='18.api_half',mode='PRODUCT_REGISTERED',
            product_qualified=True,registration_sha256='a'*64) for _ in (0,1)]
        def enable():
            events.append('enable');client.bound=True
            if enable_error:raise RuntimeError('PARTIAL_ENABLE')
            return {'enabled':True}
        def disable():events.append('disable');client.bound=False;return {'recovered':True}
        def detach():events.append('detach');return {'detached':True}
        client.enable,client.disable,client.detach=enable,disable,detach
        def rpc(**kw):
            action=kw['action'];events.append(action)
            if action=='begin':state['phase']=kw['options']['phase']
            rows=[]
            for rank in (0,1):
                value=dict(rank=rank,owner='owner',status='OK')
                if action=='end':value['phase']=dict(hidden=['exact'],logits=[dict(logical_request='p',position=0,sha256='a'*64)])
                if action=='close':value.update(retained_tensor_bytes=0,cleanup_complete=True)
                if action==fail_action and state['phase']==fail_phase and rank==1:
                    value.update(status='MEASUREMENT_FAILED',failure={'reason':'BUDGET'})
                rows.append(dict(ok=True,result=value))
            return rows
        session=MeasurementSession(clients={'18.api_half':client},rpc=rpc,
            send=lambda *args: {'text':'4','prompt_token_ids':[1]},exclusive=contextlib.nullcontext,
            authorize_operator=lambda p,a:p=='trusted',implementation_sha256='b'*64,operator='trusted')
        return session,client,events

    def test_one_rank_measurement_failure_still_disables_and_closes_both_ranks(self):
        session,client,events=self.fixture()
        with self.assertRaises(MeasurementFailure) as caught:
            session.run('18.api_half',principal='trusted')
        self.assertEqual(caught.exception.report['first_failure']['reason'],'EFFECT_ALL_RANK_MEASUREMENT_FAILED')
        self.assertFalse(client.bound)
        self.assertEqual(events[-3:],['disable','close','detach'])

    def test_uncertain_enable_with_owned_binding_is_recovered(self):
        session,client,events=self.fixture(enable_error=True)
        with self.assertRaises(MeasurementFailure):session.run('18.api_half',principal='trusted')
        self.assertEqual(events[-3:],['disable','close','detach']);self.assertFalse(client.bound)

    def test_failure_before_enable_never_disables_and_existing_owner_is_untouched(self):
        session,client,events=self.fixture(fail_phase='baseline')
        with self.assertRaises(MeasurementFailure):session.run('18.api_half',principal='trusted')
        self.assertNotIn('disable',events)
        events.clear();client.bound=True
        with self.assertRaisesRegex(ValueError,'IDLE'):session.run('18.api_half',principal='trusted')
        self.assertEqual(events,[]);self.assertTrue(client.bound)

    def test_public_user_cannot_install_observers(self):
        session,client,events=self.fixture()
        with self.assertRaises(PermissionError):session.run('18.api_half',principal='public')
        self.assertEqual(events,[])
