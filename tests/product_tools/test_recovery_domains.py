"""Full-group receipt association and W8 rebind comparisons, host fixtures only."""
from types import SimpleNamespace as NS
from copy import deepcopy
import unittest

from dcatpfi_tools.service_reload_control import review
from fault_injection.b3.service_reload_evidence import snapshot
from tools.service_validation.reload_review import canonical, compare
from test_expert_w8 import pin, fixture


def capture(style, boot):
    item=pin(fixture(style))
    item.methods=(None,None,object())
    service=NS(view=lambda *args:dict(manifest='release',binding=boot,selection='scope',
                                       modules=1,declared=1,referenced=1),
               rejected={},pins={('experts',14):item},expert_formats={'W8A8_DYNAMIC'})
    return snapshot(service,None,None,boot)


def group(members):
    ids={str(rank):'boot-'+str(rank) for rank in members}
    ctrl=NS(members=members,service='dedicated',boots=ids,
            cache_ready=lambda v,empty:v['readers']==0)
    base=capture('stack','start')
    def phase(stage):
        return [dict(phase=stage,operation='one',run=ctrl.service,rank=r,
                     synchronized=True,boot=ids[str(r)],readers=0,writes_by_tester=0,
                     qualification_granted=False,source=dict(load='validated-local'),
                     slots=dict(deepcopy(base),binding=stage+str(r))) for r in members]
    return ctrl,phase('before'),phase('after')


class Replay(unittest.TestCase):
    def test_derived_clones_and_views(self):
        roles={'14.experts'}
        for style in ('list','stack','mega'):
            left=capture(style,'old')
            right=capture(style,'new')
            matched=compare(left,right,roles)
            self.assertTrue(matched['matched'])
            self.assertEqual(matched['physical'],sum('nbytes' in e for e in left['entries'].values()))
            target=next(k for k in right['entries'] if '.fused_w2_scale' in k and
                        'bias' not in k and 'view' not in right['entries'][k])
            right['entries'][target]['sha256']='ab'*32
            right['entries_sha256']=canonical(right['entries'])
            report=compare(left,right,roles)
            self.assertFalse(report['matched'])
            self.assertEqual(report['changes'],[target])

    def test_equal_but_incomplete_or_swapped(self):
        for style,part in (('list','w13_weight_scale_fp32_list.0'),('stack','w2_weight_scale'),
                           ('mega','cann_mega_moe_fused_w1_scale_list.1'),
                           ('mega','cann_mega_moe_w2_weight_list.0'),
                           ('mega','fused_w2_scale_bias.0')):
            data=capture(style,'a')
            key='14.experts.'+part
            row=data['entries'][key]
            if 'view' in row:
                row['slot']=1-row['slot']
            elif 'empty_bias' in row:
                row['empty_bias']=1
            else:
                data['read_bytes']-=row['nbytes']
                del data['entries'][key]
            data['entries_sha256']=canonical(data['entries'])
            with self.assertRaisesRegex(ValueError,'W8_'):
                compare(data,dict(data,binding='b'),{'14.experts'})

    def test_ordinal_and_world_rank_are_distinct(self):
        for n in (2,4,16):
            members=tuple(range(2*n,0,-2))
            ctrl,old,new=group(members)
            review(ctrl,new,'after','one',old)
            for fault in ('absent','reverse','boot','cache','phase','service','operation','drift','replicas'):
                stale=deepcopy(old)
                if fault=='absent':
                    stale.pop()
                elif fault=='reverse':
                    stale.reverse()
                elif fault=='boot':
                    stale[-1]['boot']='previous-run'
                elif fault=='cache':
                    stale[-1]['readers']=1
                elif fault=='phase':
                    stale[-1]['phase']='after'
                elif fault=='service':
                    stale[-1]['run']='other'
                elif fault=='operation':
                    stale[-1]['operation']='stale'
                elif fault=='drift':
                    stale[-1]['slots']['binding']=new[-1]['slots']['binding']
                elif fault=='replicas':
                    stale[-1]['slots']['expert_layouts']={}
                with self.assertRaises(ValueError,msg=fault):
                    review(ctrl,new,'after','one',stale)

class RestartBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_dedicated_identity_has_no_release_authority(self):
        from test_discovery_report import startup
        from dcatpfi_tools.service_replicas import capture_id
        from tools.service_validation.reload_review import replacement_pair
        from uuid import uuid4

        def receipts(view):
            run=uuid4().hex
            view['frontend']['run']=run
            view['operation']=capture_id(view['frontend'],'startup')
            view.update(dedicated=True,scheduler_sources={'core.py':'4'*64})
            status=[]
            for worker,site,check in zip(view['identity'],view['sites'],view['status'],strict=True):
                worker['replica']['run']=run
                worker['boot']=uuid4().hex
                for receipt in (site,check):
                    receipt.update(boot=worker['boot'],run=run)
                idle=dict(frame_count=0,owner=None,recipe={},report=dict(idle=True,pins=0),
                          request_count=0,targets=[],trace=None)
                status.append(dict(rank=worker['rank'],ok=True,value=idle))
            return [view],dict(qualification_granted=False,service=run,identity=view['identity'],
                            active_key=None,exit_code=0,inflight=0,sites={},ranks=status)

        for width in (1,2,8):
            left,right=receipts(await startup(width)),receipts(await startup(width))
            proof=replacement_pair(left,right)
            self.assertEqual(proof['workers'],2*width)
            self.assertFalse(proof['release_allowed'] or proof['recovery_proven'])
            with self.assertRaisesRegex(ValueError,'REPLACEMENT_STALE'):
                replacement_pair(left,left)
            for what in ('worker','api','software','scheduler','port','missing','pins','owner'):
                changed=deepcopy(right)
                view=changed[0][0]
                statuses=changed[1]['ranks']
                if what=='worker':
                    old=left[0][0]['identity'][0]['boot']
                    for key in ('identity','sites','status'):
                        view[key][-1]['boot']=old
                elif what=='api':
                    view['api_boot']=left[0][0]['api_boot']
                elif what=='software':
                    for row in view['identity']:
                        row['software']['sha256']='b'*64
                elif what=='scheduler':
                    view['scheduler_sources']['core.py']='5'*64
                elif what=='port':
                    view['frontend']['port']+=1
                    view['operation']=capture_id(view['frontend'],'startup')
                elif what=='missing':
                    statuses.pop()
                elif what=='pins':
                    statuses[-1]['value']['report']['pins']=1
                else:
                    statuses[-1]['value']['owner']='stale'
                with self.assertRaises(ValueError,msg=what):
                    replacement_pair(left,changed)
