import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from dcatpfi_effect.host import MeasurementSession,MeasurementFailure


class HostCleanup(unittest.TestCase):
    def fixture(self,fail_action=None,fail_phase='fault'):
        events=[];state={'phase':None,'enabled':False}
        client=SimpleNamespace(identity=SimpleNamespace(owner='owner'))
        client.capabilities=lambda:[dict(mechanism='18.api_half',mode='PRODUCT_REGISTERED',product_qualified=True,registration_sha256='a'*64) for _ in (0,1)]
        client.status=lambda:dict(enabled=state['enabled'])
        def forbidden(*a,**k):raise AssertionError('Measurement must never control fault lifecycle')
        client.enable=client.disable=client.detach=forbidden
        def rpc(**kw):
            action=kw['action'];events.append(action)
            if action=='begin':state['phase']=kw['options']['phase']
            rows=[]
            for rank in (0,1):
                value=dict(rank=rank,owner='owner',status='OK')
                if action=='end':value['phase']=dict(hidden=['exact'],logits=[dict(logical_request='p',position=0,sha256='a'*64)])
                if action=='close':value.update(retained_tensor_bytes=0,cleanup_complete=True)
                if action==fail_action and state['phase']==fail_phase and rank==1:value.update(status='MEASUREMENT_FAILED',failure={'reason':'BUDGET'})
                rows.append(dict(ok=True,result=value))
            return rows
        session=MeasurementSession(clients={'18.api_half':client},rpc=rpc,send=lambda *args:dict(text='4',prompt_token_ids=[1]),exclusive=contextlib.nullcontext,authorize_operator=lambda p,a:p=='trusted',implementation_sha256='b'*64,operator='trusted')
        return session,state,events

    def test_phases_only_observe_external_lifecycle(self):
        session,state,events=self.fixture()
        self.assertEqual(session.command('baseline','18.api_half',principal='trusted')['status'],'BASELINE_COMPLETE')
        self.assertEqual(events[-1],'suspend')
        state['enabled']=True # dcat owns this transition
        self.assertEqual(session.command('measure','18.api_half',principal='trusted')['status'],'FAULT_COMPLETE')
        self.assertTrue(state['enabled'])
        state['enabled']=False # dcat clean, independent of effect command
        with patch.object(session,'_assemble',return_value={'status':'MEASURED'}):
            self.assertEqual(session.command('report','18.api_half',principal='trusted')['status'],'MEASURED')
        self.assertIsNone(session.pending)
        self.assertEqual(events[-2:],['suspend','close'])

    def test_one_rank_failure_closes_observer_but_leaves_fault_to_dcat(self):
        session,state,events=self.fixture('end')
        session.command('baseline','18.api_half',principal='trusted');state['enabled']=True
        with self.assertRaises(MeasurementFailure) as caught:session.command('measure','18.api_half',principal='trusted')
        self.assertEqual(caught.exception.report['first_failure']['reason'],'EFFECT_ALL_RANK_MEASUREMENT_FAILED')
        self.assertTrue(state['enabled']);self.assertIsNone(session.pending)
        self.assertEqual(events[-2:],['suspend','close'])

    def test_missing_clean_is_refused_without_disabling(self):
        session,state,events=self.fixture()
        session.command('baseline','18.api_half',principal='trusted');state['enabled']=True
        session.command('measure','18.api_half',principal='trusted')
        with self.assertRaises(MeasurementFailure) as caught:session.command('report','18.api_half',principal='trusted')
        self.assertIn('DCAT_ENABLE_OR_CLEAN',caught.exception.report['first_failure']['reason'])
        self.assertTrue(state['enabled'])

    def test_public_user_and_suite_change_do_not_touch_observers(self):
        session,state,events=self.fixture()
        with self.assertRaises(PermissionError):session.command('baseline','18.api_half',principal='public')
        self.assertEqual(events,[])
        session.command('baseline','18.api_half',principal='trusted');previous=list(events)
        with self.assertRaisesRegex(ValueError,'SUITE_CHANGED'):session.command('measure','18.api_half',principal='trusted',suite='extension8')
        self.assertEqual(events,previous)
        self.assertEqual(session.abort(principal='trusted')['status'],'MEASUREMENT_CLOSED')

    def test_old_run_command_is_absent(self):
        self.assertFalse(hasattr(MeasurementSession,'run'))
