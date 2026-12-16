"""CPU-only controls for V4.1 row alignment. No hardware claim."""
import unittest
from index_review52 import (OPERANDS,contrast,digest,page_coordinates,row_proof,
                            selection_change,waves)


def witness(phase, *, visible=768, ids=None):
    ids=list(range(512)) if ids is None else ids
    table=[4,6,2,5,3,1]
    return dict(phase=phase,case=0,variant='v',prefix=digest([1]),deployment='a'*64,
                software='b'*64,topology='c'*64,layer=1,rank=0,forward=1,
                position=visible*2-1,span_start=0,span_end=visible*2,
                members=[digest([1])],batch=1,choice=0,
                raw=ids,prepared=sorted(ids),mla=sorted(ids),
                ratio=2,topk=512,end_cmp=visible,residual=0,cmp_table=table,
                page_count=7,page_size=128,selected_slots=page_coordinates(sorted(ids),table,128,7),
                qli_consumed=True,mla_consumed=True,**{k:digest(k) for k in OPERANDS})


class VisibleRows(unittest.TestCase):
    def test_effective_length_is_never_summed_across_requests(self):
        prompts=[list(range(30,94)),list(range(40,103))]
        single=waves(prompts,shared=False)
        pairs=waves(prompts,shared=True)
        self.assertEqual(single,[p[:1] for p in pairs])
        self.assertEqual(single[0],single[-1])
        self.assertEqual(single[4][0][:64],prompts[0])
        for batch,visible in zip(pairs,(32,512,512,513,768,32),strict=True):
            self.assertLessEqual(sum(map(len,batch)),2048)
            for seq,n in zip(batch,(visible,31),strict=True):
                ids=[*range(min(512,n))]+[-1]*max(0,512-n)
                proof=row_proof(len(seq)-1,2,512,ids,ids,ids)
                self.assertEqual(proof['visible'],n)
                self.assertEqual(proof['over_topk'],n>512)
                self.assertEqual(proof['full_set'],n<=512)

    def test_sorted_order_and_duplicates_differ(self):
        x=row_proof(7,2,4,[3,2,1,0],[0,1,2,3],[0,1,2,3])
        y=row_proof(7,2,4,[0,1,2,3],[0,1,2,3],[0,1,2,3])
        self.assertTrue(selection_change(x,y)['sorted_out'])
        z=row_proof(7,2,4,[0,1,2,2],[0,1,2,2],[0,1,2,2],length=4)
        self.assertEqual((z['duplicates'],z['valid'],z['distinct']),(1,4,3))
        self.assertEqual(selection_change(y,z)['removed'],[3])
        row_proof(6,2,4,[-1,3,2],[2,-1,-1],[2,-1,-1,-1],1)
        with self.assertRaisesRegex(ValueError,'LENGTH'):
            row_proof(7,2,4,[0,1,2,2],[0,1,2,2],[0,1,2,2],length=3)
        with self.assertRaisesRegex(ValueError,'CONSUMER'):
            row_proof(6,2,4,[-1,3,2],[2,-1,-1],[2,-1,-1,0])
        with self.assertRaisesRegex(ValueError,'FILTER'):
            row_proof(6,2,4,[-1,3,2],[2,3,-1],[2,3,-1,-1])

    def test_real_compressed_pages_not_swa_aliases(self):
        self.assertEqual(page_coordinates([0,127,128],[3,1],128,4),[[3,0],[3,127],[1,0]])
        for table in ([1,1],[1,-1],[1,4],[1],[0,1]):
            with self.assertRaises(ValueError):
                page_coordinates([0,128],table,128,4)

    def test_set_change_not_output_recovery_or_shared_write(self):
        a,b=witness('off'),witness('restored')
        m=witness('on',ids=[*range(511),767])
        m['qmm_output']='4'*64
        q=contrast(a,m,b,shared=True)
        self.assertEqual(q['changed'],['qmm_output'])
        self.assertEqual(q['selected']['added'],[767])
        self.assertEqual(q['selected']['removed'],[511])
        self.assertEqual(q['post_clean'],[])
        self.assertFalse(q['proves_recovery'] or q['proves_injection'] or q['trigger_eligible'])
        self.assertTrue(contrast(a,m,b,previous=True)['trigger_eligible'])
        c=dict(m,batch=2,members=[*m['members'],digest([2])])
        self.assertTrue(contrast(a,c,b,shared=True)['trigger_eligible'])
        self.assertFalse(contrast(a,c,b,shared=True)['same_batch'])
        for key,v in [('prefix','e'*64),('rank',1),('forward',2),('span_start',1),
                      ('selected_slots',a['selected_slots']),('end_cmp',769),('mla_consumed',False),
                      ('members',[m['prefix']]*2),('ratio',1),('choice',1),('software','d'*64)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                contrast(a,dict(c,**{key:v}),b)

class IndexDriver(unittest.TestCase):
    def test_only_verified_trial_in_exact_scope(self):
        from index_run52 import verify_plan
        from service_trial21 import REVIEWED,INDEX_WHEEL,reviewed_scope,catalogue
        plan=dict(wheel=INDEX_WHEEL,targets=sorted(REVIEWED))
        build=dict(sha256=INDEX_WHEEL)
        profile=dict(model='v41',operation='multi-measure')
        self.assertTrue(verify_plan(plan,build,flag='isolated',**profile))
        self.assertEqual(reviewed_scope(build,profile),REVIEWED)
        self.assertEqual((len(REVIEWED),len(catalogue(build))),(9,20))
        for args in (dict(profile,model='q4'),dict(profile,operation='roles-measure'),
                     dict(profile,operation='multi'),dict(profile,operation='multi-load')):
            with self.assertRaises(ValueError):
                reviewed_scope(build,args)
            with self.assertRaises(ValueError):
                verify_plan(plan,build,**args,flag='isolated')
        with self.assertRaises(ValueError):
            verify_plan(dict(plan,targets=sorted(catalogue(build))),build,**profile,flag='isolated')
        for bad,flag in [(None,'isolated'),(plan,None)]:
            with self.assertRaises(ValueError):
                verify_plan(bad,build,**profile,flag=flag)

    def test_failed_http_removes_only_current_marker(self):
        from index_run52 import request
        from service_trial21 import SHARED
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        calls=[]
        def fail(*args):
            calls.append(args)
            raise RuntimeError('HTTP')
        with TemporaryDirectory() as temp:
            marker=Path(temp)/'index-request.json'
            args=(SimpleNamespace(infer=fail),marker,'off',dict(deployment='f'*64,
                  variant=SHARED,phase='off',case=0),[[1],[2]],1)
            with self.assertRaisesRegex(RuntimeError,'HTTP'):
                request(*args)
            self.assertFalse(marker.exists())
            marker.write_bytes(b'other')
            with self.assertRaises(FileExistsError):
                request(*args)
            self.assertEqual(marker.read_bytes(),b'other')
            self.assertEqual(len(calls),1)
