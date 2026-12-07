import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.attention_contracts import AttentionContracts, original_method, review_fragment, NAME
from fault_injection.b3.environment import fingerprint
from test_attention_fia_contract import fixture
from test_attention_contract_observer import Backend


def report():
    b,e,op=fixture()
    b['rows']=dict(status='OBSERVED',request_ids=['r'],request_to_row={'r':0})
    frame=dict(kind='frame_begin',sequence=0,frame=1,rows=dict(status='OBSERVED',request_ids=['r']),scheduler_notices=[{'r':7}])
    extra=dict(kind='metadata',sequence=3,frame=1)
    events=[frame,b,op,extra,e]
    page=dict(events=events,cursor=0,next_cursor=len(events),total_events=len(events),truncated=False,errors=[],complete=True,active_frames=0,capture_id='cpu',rank=0)
    page['sha256']=fingerprint(page)
    value=dict(complete=True,errors=[],phase='baseline',roles={'attention.full_attention_backend':['layer']},pages=[page])
    value['sha256']=fingerprint(value)
    return value


class AttentionContractTests(unittest.TestCase):
    def test_original_only_unwraps_live_owned_chain(self):
        obj=Backend();r=NS(permanent_bindings=[])
        self.assertIs(original_method(r,obj,'forward').__func__, Backend.forward)
        old=obj.forward
        def wrapper(*args,_original=old,**kwargs):return _original(*args,**kwargs)
        obj.forward=wrapper
        with self.assertRaisesRegex(ValueError,'FOREIGN_WRAPPER'):original_method(r,obj,'forward')
        r.permanent_bindings.append((obj,'forward',wrapper))
        self.assertIs(original_method(r,obj,'forward').__func__, Backend.forward)
        obj.forward=lambda *args:None
        with self.assertRaisesRegex(ValueError,'FOREIGN_WRAPPER'):original_method(r,obj,'forward')

    def test_baseline_capture_cannot_run_with_owner_or_fault_phase(self):
        r=NS(owner='active',in_step=False)
        c=AttentionContracts(r)
        with patch('fault_injection.b3.attention_contracts.current'):
            with self.assertRaisesRegex(ValueError,'OWNER_PHASE'):c.begin('baseline')
            r.owner=None
            with self.assertRaisesRegex(ValueError,'OWNER_PHASE'):c.begin('fault')
        self.assertIsNone(c.observer)

    def test_missing_targets_and_other_observer_refuse(self):
        r=NS(owner=None,in_step=False,audit=lambda:{'recovery_required':False},target_cache={})
        for n in ('module','quant','parameter','logits','vision','rope','sampling','collective','attention'):
            setattr(r,n+'_contracts',NS(observer=None))
        c=AttentionContracts(r)
        with patch('fault_injection.b3.attention_contracts.current'):
            with self.assertRaisesRegex(ValueError,'ACTUAL_TARGETS'):c.begin('baseline')
            r.collective_contracts.observer=object()
            with self.assertRaisesRegex(ValueError,'CAPTURE_BUSY'):c.begin('baseline')

    def test_fragment_never_grants_binding(self):
        value=review_fragment(report())
        self.assertFalse(value['binding_granted'])
        self.assertFalse(value['downstream_consumer_proven'])
        self.assertFalse(value['qualification_granted'])

    def test_entry_batch_may_be_empty_but_actual_attention_rows_must_join(self):
        r=report();r['pages'][0]['events'][0]['rows']=dict(status='OBSERVED',request_ids=[],request_to_row={})
        page=r['pages'][0];page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
        r['sha256']=fingerprint({k:v for k,v in r.items() if k!='sha256'})
        self.assertEqual(review_fragment(r)['status'],'INPUT_OUTPUT_FRAGMENT_ONLY')
        r['pages'][0]['events'][1]['rows']['request_to_row']={'other':0}
        page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
        r['sha256']=fingerprint({k:v for k,v in r.items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'ACTUAL_REQUEST_ROWS'):review_fragment(r)

    def test_missing_rows_target_or_page_tampering_refused(self):
        for mutate in (
            lambda r:r['pages'][0]['events'][0].update(scheduler_notices=[]),
            lambda r:r['roles']['attention.full_attention_backend'].append('missing'),
            lambda r:r.update(complete=False),
        ):
            r=report();mutate(r)
            r['sha256']=fingerprint({k:v for k,v in r.items() if k!='sha256'})
            with self.assertRaises(ValueError):review_fragment(r)


if __name__=='__main__':unittest.main()
