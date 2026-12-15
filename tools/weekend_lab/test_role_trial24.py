"""Check experiment scope separately from the installed adapter and its reader tests."""
import unittest

import service_trial21 as t
from test_service_trial21 import records


def args(v41=False,long=False,measured=False):
    discovery,begin,build,profile=records(v41)
    build['sha256']=t.ROLE_WHEEL
    profile['operation']='roles'+('-long' if long else '')+('-measure' if measured else '')
    limit=2048 if v41 and not long else 8192
    for r in discovery['identity']:
        r.update(capacity=8,measure=measured,runtime=dict(
            max_model_len=limit,max_batched_tokens=limit,runner='v1' if v41 else 'v2',
            model_role='index_query' if v41 else 'qkv'))
    for name in t.TEXT_NAMES:
        norm=name in t.NORM_NAMES
        dispatch=dict(sources={str(i):'b'*64 for i in range(4)})
        if v41:
            site='language_model.model.layers.0.'+('input_layernorm' if norm else 'self_attn')
            dispatch.update(consumer='dsa_v41_forward' if norm else 'npu_sparse_flash_mla',
                            overlap=False,sequence_parallel=False,name='layer0')
            method='V41Norm' if norm else 'V41Rotary'
        else:
            site='language_model.model.layers.3.self_attn.'+('q_norm' if norm else 'rotary_emb')
            dispatch.update(consumer='rotary_emb.forward' if norm else '_forward_prepared',
                            qsa=t.QSA_PATH,hot=False,parent_fused=False)
            method='Q4Text'
        replica=(dict(shape=[5120 if v41 else 256],epsilon=1e-6,dtype='torch.bfloat16',sha256='3'*64)
                 if norm else dict(geometry=[600,128,1,512],dtype='torch.bfloat16',tables=[dict(sha256='5'*64)]*2)
                 if v41 else dict(shape=[8192,64],sha256='7'*64))
        group={}
        for i in range(2):
            own=dict(layout='replicated_hidden',width=5120,reader_heads=[32*i,32*i+32]) if v41 else dict(
                layout='q_k_heads',q=[i*8,i*8+8],kv=[i,i+1],dim=256)
            group[str(i)]=dict(site=site,dispatch=dict(dispatch),role='norm' if norm else 'rotary',
                               reason='ValueError SERVICE_READ_ONLY',method=method,
                               ownership=own,witness=t.digest(f'{name}{i}'.encode()),replica=dict(replica))
        discovery['sites'][name]=dict(discovery=group,reason='denied')
    return discovery,begin,build,profile


class RoleTrial(unittest.TestCase):
    def test_swa_impact_scope(self):
        for long in (False,True):
            for measured in (False,True):
                parts=args(True,long,measured)
                parts[2]['sha256']=t.SWA_WHEEL
                self.assertEqual(set(t.plan(*parts)['targets']),
                                 {t.CLIP if long else 'b3.row22.position_row_swap'})
            parts=args(True,long)
            parts[2]['sha256']=t.SWA_WHEEL
            parts[3]['operation']+='-load'
            self.assertEqual(set(t.plan(*parts)['targets']),set(t.ROLE_STRESS))
        for model,mode in [('q4','roles'),('v41','admission'),('v41','multi')]:
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                t.reviewed_scope(dict(sha256=t.SWA_WHEEL),dict(model=model,operation=mode))

    def test_immutable_scopes(self):
        for measured in (True,False):
            for v41,long in ((False,False),(True,False),(True,True)):
                parts=args(v41,long,measured)
                scope=set(t.plan(*parts)['targets'])
                self.assertEqual(scope,{t.CLIP} if long else t.TEXT_NAMES-{t.CLIP} if v41 else t.TEXT_NAMES)
                self.assertFalse(scope&t.REVIEWED)
        with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
            t.plan(*args(False,True))
        bad=args()
        bad[2]['sha256']=t.CONTRACT_WHEEL
        with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
            t.plan(*bad)

    def test_decline_partial_and_unexpected_grants(self):
        parts=args()
        r=parts[0]['sites'][t.CLIP]['discovery']['1']
        r['reason']='ValueError TEXT_SOURCE_DRIFT'
        self.assertEqual(set(t.plan(*parts)['targets']),t.TEXT_NAMES-{t.CLIP})
        r['permit']='unexpected'
        with self.assertRaisesRegex(ValueError,'PREMATURE_PERMIT'):
            t.plan(*parts)
        with self.assertRaisesRegex(ValueError,'NO_ELIGIBLE_TEXT_SITE'):
            parts=args(True,True)
            parts[0]['sites'][t.CLIP]['discovery']['1']['reason']='ValueError TEXT_SWA_LAYOUT'
            t.plan(*parts)

    def test_rank_dispatch_and_replica(self):
        for field,mutate,reason in [('dispatch',dict(hot=True),'TEXT_READER'),
                                    ('ownership',dict(q=[0,8]),'TEXT_SITE'),
                                    ('replica',dict(sha256='9'*64),'TEXT_REPLICA')]:
            parts=args()
            parts[0]['sites'][t.CLIP]['discovery']['1'][field].update(mutate)
            with self.assertRaisesRegex(ValueError,reason):
                t.plan(*parts)
        parts=args(True,True)
        parts[0]['identity'][0]['runtime']['max_model_len']=2048
        with self.assertRaisesRegex(ValueError,'TEXT_RUNTIME'):
            t.plan(*parts)

    def test_boundary_and_actual_request_count(self):
        waves=t.text_waves()
        self.assertEqual(list(map(len,waves)),[1,1,2,3])
        self.assertEqual(len({batch[0][0] for batch in waves}),4)
        for batch in waves:
            self.assertEqual(len(batch[0]),4098)
            self.assertLess(sum(map(len,batch)),8192)

class StressScope(unittest.TestCase):
    def test_long_roles_load_pinned_to_capacity(self):
        for micro,long_run,reason in [(True,False,'TEXT_RUNTIME'),(False,False,'NOT_THIS_EXPERIMENT')]:
            params=args(micro,long_run)
            params[-1]['operation']='roles-long-load'
            with self.assertRaisesRegex(ValueError,reason):
                t.plan(*params)
        params=args(True,True)
        params[-1]['operation']='roles-long-load'
        self.assertEqual(set(t.plan(*params)['targets']),set(t.ROLE_STRESS))

    def test_only_the_two_reader_paths(self):
        for micro in (True,False):
            discovery,begin,build,profile=args(micro)
            profile['operation']='roles-load'
            self.assertEqual(set(t.plan(discovery,begin,build,profile)['targets']),set(t.ROLE_STRESS))
            discovery['identity'][1]['measure']=True
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_GROUP'):
                t.plan(discovery,begin,build,profile)
            discovery['identity'][1]['measure']=False
            discovery['sites'][t.ROLE_STRESS[0]]['discovery']['1']['reason']='unavailable'
            with self.assertRaisesRegex(ValueError,'INCOMPLETE_REVIEWED_SCOPE'):
                t.plan(discovery,begin,build,profile)
            build['sha256']=t.CONTRACT_WHEEL
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                t.plan(discovery,begin,build,profile)
