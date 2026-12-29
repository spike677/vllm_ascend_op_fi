from copy import deepcopy
from pathlib import Path
import unittest
from tools.service_validation.dedicated_review import check_pair, review_calls, check_apis


class Review(unittest.TestCase):
    def test_tokenizer_scope_before_seal(self):
        from tools.service_validation.build_dedicated import stage
        for model, root in [('v41', None), ('q4', Path('unused')), ('other', None)]:
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, 'DEDICATED_PROFILE'):
                stage(Path('unused'), Path('missing'), model=model, tokenizer_root=root)

    def test_plain_scope(self):
        from tools.service_validation.build_dedicated import stage
        for options in ({'qsa_plain':True}, {'grouped_activation':True}, {'grouped_scale':True},
                        {'api_count':2}, {'tp_sum':True}, {'paired_control':True},
                        {'model':'v41','tokenizer_root':Path('unused')}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'QSA_'):
                stage(Path('unused'), Path('missing'), **dict({'api_count':1},grouped_plain=True,**options))

    def test_common_prefix(self):
        from tools.service_validation.dedicated_effects import compare
        b=dict(image=0, request='abc', prompt='def', tokens=[12, 7, 9, 13],
               cached=0, top5_finite=True, logprob=[-1., -2., -3., -4.])
        a=dict(b, tokens=[12, 7, 8, 13], logprob=[-1., -1., -3., -4.])
        r=compare(b, a, b)
        self.assertEqual((r['on_first'], r['off_first'], r['scored_tokens']), (2,None,2))
        self.assertEqual(r['delta_nll'], [-.5, 0.])
        changed=dict(b, tokens=[2,7,9,13])
        self.assertEqual(compare(b,a,changed)['scored_tokens'],0)
        missing=dict(a, logprob=[None,-1.,-3.,-4.])
        self.assertNotIn('nll', compare(b,missing,b))
        for field in ('image', 'request', 'prompt'):
            with self.assertRaisesRegex(ValueError, 'UNPAIRED'):
                compare(b, dict(a, **{field: 'other'}), b)

    def test_no_v41_control(self):
        from tools.service_validation.build_dedicated import stage
        with self.assertRaisesRegex(ValueError, 'CONTROL_SCOPE'):
            stage(Path('no'), Path('missing'), model='v41',tokenizer_root=Path('unused'),paired_control=True)

    def test_invalid_entrance_count(self):
        from tools.service_validation.build_dedicated import stage
        for n in (True, 0, 3, '1'):
            with self.assertRaisesRegex(ValueError, 'API_COUNT'):
                stage(Path('no'),Path('missing'),api_count=n)
        with self.assertRaisesRegex(ValueError, 'API_COUNT'):
            stage(Path('no'),Path('missing'),api_count=1,paired_control=True)

    def test_calls(self):
        state = [('is_scheduler_paused',False), ('is_running',True), ('has_work',False)]
        held = [('is_scheduler_paused',True), *state[1:]]
        worker = ('collective_rpc',None)
        plan = [*state,('pause_generation',None),*held,worker,worker,
                ('reset_prefix_cache',True),('reset_encoder_cache',None),worker,
                *held,('resume_scheduler',None),*state]
        calls = [dict(start=i,end=i+0.1,method=n,results=[v,v]) for i,(n,v) in enumerate(plan)]
        review_calls(calls)
        extra = [dict(start=0,end=0,method=n,results=[v,v]) for n,v in state]
        extra[-1]['results']=[True,False]
        review_calls(extra+calls)
        with self.assertRaisesRegex(ValueError,'RETRY_NOT_READ_ONLY'):
            review_calls([extra[0],dict(extra[1],method='pause_generation'),extra[2]]+calls)
        with self.assertRaisesRegex(ValueError,'RETRY_NOT_BUSY'):
            review_calls([*extra[:2],dict(extra[2],results=[False,False])]+calls)
        for i,result in ((9,[True,False]),(15,[None]),(16,[False,True]),(18,[False,0])):
            broken=deepcopy(calls)
            broken[i]['results']=result
            with self.subTest(i=i),self.assertRaisesRegex(ValueError,'ENGINE_RESULT'):
                review_calls(broken)
        with self.assertRaisesRegex(ValueError,'MISSING_CALL'):
            review_calls(calls[:15]+calls[16:])

    def test_apis(self):
        apis=[dict(api_pid=i+10,api_boot='boot'+str(i),frontend=dict(api_index=i, api_count=2, engines=[0,1])) for i in range(2)]
        ev=dict(operation='op',engines=[0,1])
        for step in ('before','drained_apis','release_apis','after'):
            token=dict(operation='op',run='r',nonce=step)
            ev[step]={str(i):dict(run='r',api=i,query=token,boot=x['api_boot'],pid=x['api_pid'],
                                  accepted=i,complete=i,inflight=0,unfinished=0,failed=False)
                      for i,x in enumerate(apis)}
        self.assertEqual(check_apis(ev,apis,'r'),[0,1])
        one=deepcopy(apis[:1])
        one[0]['frontend']['api_count']=1
        receipts=deepcopy(ev)
        for step in ('before','drained_apis','release_apis','after'):
            del receipts[step]['1']
        self.assertEqual(check_apis(receipts,one,'r'),[0])
        with self.assertRaisesRegex(ValueError,'API_COUNT'):
            check_apis(dict(receipts,engines=[0]),one,'r')
        with self.assertRaisesRegex(ValueError,'API_COUNT'):
            check_apis(receipts,apis[:1],'r')
        with self.assertRaisesRegex(ValueError,'API_SET'):
            check_apis(ev,one,'r')
        for change in ({'unfinished':1},{'boot':'old'},{'complete':0},{'complete':2,'accepted':2},
                       {'query':ev['before']['0']['query']}):
            other=deepcopy(ev)
            other['after']['1'].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                check_apis(other,apis,'r')

    def test_pair(self):
        pair=[dict(boot='a',rank=0,ok=True),dict(boot='b',rank=1,ok=True)]
        check_pair(pair,['a','b'])
        for rows in (pair[:1],pair[::-1],pair[:1]*2,[pair[0],dict(pair[1],boot='a')]):
            with self.assertRaises(ValueError):
                check_pair(rows,['a','b'])
