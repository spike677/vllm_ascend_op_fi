"""Small counterexamples for the non-SP, two-engine Qwen4 observations."""
from copy import deepcopy
import unittest

from ep_observation_review import pair, one, boot_map


def record(index):
    dsp='TokenDispatcherWithAllGather'
    calls=[]
    def event(name,**fields):
        calls.append(dict(call=name,**fields))
    for width in (2048,256):
        event('all_gather',group=[1,0],dim=0,before=[2,width],after=[4,width])
    for key in ('_prepare_with_dp_group','prepare','_select_experts'):
        event(key)
    event('token_dispatch',method=dsp,shape=[4,8])
    for key in ('apply_gmm1_act_quant','apply_gmm2','apply_moe_mlp'):
        event(key)
    event('npu_moe_token_unpermute',dtype='torch.bfloat16',
          effective=[[bool(i//4==index) for i in range(8)] for _ in range(4)])
    event('token_combine',method=dsp,shape=[4,2048])
    event('fused_experts',ids=[list(range(4))+list(range(128,132)) for _ in range(4)],
          counts=[4]*4+[0]*124, count_type=1,same_counts=True,same_combine=True,
          combine_shape=[4,2048])
    event('reduce_scatter',group=[1,0],dim=0,before=[4,2048],after=[2,2048])
    event('_finalize_with_dp_group')
    event('finalize')
    extent=1 if index else 2
    return dict(events=calls, method='AllGatherCommImpl', dispatcher=dsp, profile=False, sequence=1,
                local=extent, ready=4, returned=extent, scheduler=dict(counts=[extent],total=extent, requests=['q'],
                                                        dummy=bool(index),profile=False))


class Step(unittest.TestCase):
    def setUp(self):
        self.pair = [record(0),record(1)]

    def replay(self, rows):
        return pair(rows,[1,0],{1:list(range(128)),0:list(range(128,256))},1)

    def test_cross_dp_with_idle_participant(self):
        proof=self.replay(self.pair)
        self.assertEqual(proof['valid'],[2,0])
        self.assertEqual(proof['remote_to_idle'],8)
        self.assertEqual(proof['effective'],[[8,8],[0,0]])
        self.assertEqual(proof['excluded'],[[0,0],[8,8]])

    def test_boot_keys_replay(self):
        for boots in ({0:'a',1:'b'}, {'0':'a','1':'b'}):
            self.assertEqual(boot_map(dict(boots=boots,ep=[1,0])),{0:'a',1:'b'})
        for boots in ({False:'a',1:'b'},{'0':'a',1:'b'},{'00':'a','1':'b'},{0:'a',1:'a'}):
            with self.assertRaisesRegex(ValueError,'EP_BOOT_MAP'):
                boot_map(dict(boots=boots,ep=[1,0]))

    def test_quarantine_only_the_exact_dummy_position(self):
        m=one(self.pair[0]['events'],'npu_moe_token_unpermute')['effective']
        m[2][6]=True
        out=self.replay(self.pair)
        self.assertEqual(out['dummy_nonlocal'],[[0,0],[1,0]])
        self.assertEqual(out['remote_to_idle'],8)
        m[3][6]=True
        with self.assertRaisesRegex(ValueError,'EP_NONLOCAL_WEIGHT'):
            self.replay(self.pair)

    def test_valid_owner_cannot_disappear(self):
        one(self.pair[1]['events'],'npu_moe_token_unpermute')['effective'][0][6]=False
        with self.assertRaisesRegex(ValueError,'EP_MISSING_WEIGHT'):
            self.replay(self.pair)

    def test_configuration_is_not_dispatch(self):
        for k in ('token_dispatch','apply_moe_mlp','token_combine','reduce_scatter'):
            rows=deepcopy(self.pair)
            events=rows[0]['events']
            events.remove(one(events,k))
            with self.assertRaisesRegex(ValueError, 'EP_EVENTS'):
                self.replay(rows)
        for action in ('wrong_member_order','opposite_owner','wrong_histogram','wrong_ids',
                       'unpaired','stale_schedule','dummy_profile','missing_rank'):
            rows=deepcopy(self.pair)
            values=rows[0]['events']
            if action=='wrong_member_order':
                one(values,'reduce_scatter')['group'].reverse()
            elif action=='opposite_owner':
                one(values,'npu_moe_token_unpermute')['effective'][0][6]=True
            elif action=='wrong_histogram':
                one(values,'fused_experts')['counts'].reverse()
            elif action=='wrong_ids':
                one(values,'fused_experts')['ids'][1].reverse()
            elif action=='unpaired':
                rows[1]['sequence']=2
            elif action=='stale_schedule':
                rows[0]['scheduler']['total']=1
            elif action=='dummy_profile':
                rows[1]['scheduler']['profile']=True
            else:
                rows.pop()
            with self.assertRaisesRegex(ValueError,'EP_'):
                self.replay(rows)
