import unittest
from copy import deepcopy

from joint_review36 import samples, wave
from service_trial21 import ALIAS_NAME,CACHE_NAMES,JOINT_NAMES,KEY_WHEEL,load_targets,reviewed_scope


class JointScope(unittest.TestCase):
    def test_single_build_separate_targets(self):
        for model,targets in [('v41',JOINT_NAMES),('q4',CACHE_NAMES)]:
            self.assertEqual(load_targets(KEY_WHEEL,model),targets)
            for op in ('roles','roles-load','roles-measure'):
                self.assertEqual(reviewed_scope(dict(sha256=KEY_WHEEL),dict(model=model,operation=op)),set(targets))
            with self.assertRaises(ValueError):
                reviewed_scope(dict(sha256=KEY_WHEEL),dict(model=model,operation='roles-long'))
        self.assertIn(ALIAS_NAME,JOINT_NAMES)
        with self.assertRaises(ValueError):
            load_targets(KEY_WHEEL)

    def test_later_reader_not_cumulative(self):
        totals=dict(changed=1,read_misdirected=1,writers=3,prefill=1)
        r=dict(mode='misdirect_k',role='main_cache',reader='npu_sparse_flash_mla',
               attempts=dict(attempts=4,consumed=4,failed=0,hits=1),first_failure=None,
               missing=0,readers=4,batches={'1-multi':1,'1-single':3},tracked=1,
               swa_band=dict(window=128,checked=4,expired_aliases=0,sample=None),joint_cache=totals)
        self.assertEqual(wave(r,{})['hits'],1)
        for prior in (r,{'joint_cache':dict(changed=1)},dict(joint_cache=dict(read_misdirected=1))):
            with self.assertRaises(ValueError):
                wave(r,prior)
        for changes in (dict(tracked=9),dict(reader='qsa'),dict(joint_cache=dict(totals,writers=4)),
                        dict(swa_band=dict(r['swa_band'],window=64))):
            with self.assertRaises(ValueError):
                wave(dict(r,**changes),{})

    def test_writer_private_and_visible(self):
        a,b,c='a'*64,'b'*64,'c'*64
        recipe=dict(mode='alias_lost_update',consumer='npu_sparse_flash_mla',role='alias',
                    gain=1,semantic_version='2.0.0')
        alias=dict(changed=5,changed_rows=1,changed_only_tail=True,writer=a,
                   original=b,updates=b,cache_read=b,mapping=[[5,2]])
        def call(m):
            s=dict(source=b,output=c,per_request_output=[c],step=4,
                   detail=dict(code='CHANGED',metrics=m))
            return samples(recipe,{'1-single':s})
        self.assertTrue(call(alias))
        for key,value in (('updates',a),('writer',b),('cache_read',c),('mapping',[[0,3]])):
            with self.assertRaises(ValueError):
                call(dict(alias,**{key:value}))
        recipe.update(role='main_cache',mode='misdirect_k',semantic_version='2.1.0')
        dst=dict(page=5,offset=8,position=136,normal=a,written=b)
        src=dict(page=5,offset=9,position=137,query=0,next_position=138,next_offset=10,
                 normal=b,written=a,destination=dst)
        joint=dict(changed=1,changed_rows=1,expected=c,cache_read=c,submitted=b,
                   reads=[src],writes={'read_misdirected':1})
        self.assertTrue(call(joint))
        for k,v in [('page',1),('normal',c),('written',c),('offset',7),('position',137)]:
            case=deepcopy(joint)
            case['reads'][0]['destination'][k]=v
            with self.assertRaises(ValueError):
                call(case)
        recipe['semantic_version']='2.0.0'
        with self.assertRaises(ValueError):
            call(joint)
