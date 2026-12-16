"""Negative evidence tests. These are not TP8 device observations."""
import copy
import unittest

from moe_review50 import group_wave, domain_counts
from role_native24 import worker_pids
from service_trial21 import moe_domain, moe_wave
from test_moe_trial50 import pair


def topology(ep=True):
    tp=[11,10,13,12,15,14,17,16]
    experts=sorted(tp) if ep else []
    bounds={}
    for r in tp:
        first=experts.index(r)*48 if ep else 0
        bounds[str(r)]=dict(layout='expert_range',start=first,end=first+(48 if ep else 384))
    return dict(tp=tp,ep=experts,ownership=bounds)


def observations(m,step):
    rows=[]
    for rank,shard in moe_domain(True,m).items():
        item=copy.deepcopy(pair(step)[int(shard[0]<=198<shard[1])])
        item['routing']['local']=shard
        rows.append(dict(rank=rank,value=dict(report=item)))
    return rows


class TestGroupProof(unittest.TestCase):
    def test_actual_members_and_pid_map(self):
        for enabled in (False,True):
            m=topology(enabled)
            labels=['(Worker_TP%d%s pid=%d)'%(i,('_EP%d'%m['ep'].index(r)) if enabled else '',r+90)
                    for i,r in enumerate(m['tp'])]
            read=lambda log:worker_pids(' '.join(log),members=m['tp'],ep_members=m['ep'])
            self.assertEqual(read(labels*2),{r:r+90 for r in m['tp']})
            for bad in (labels[1:],labels+[labels[0].replace('101','201')],
                        labels[:-1]+[labels[-1].replace('106','101')]):
                with self.assertRaises(RuntimeError):
                    read(bad)
            with self.assertRaises(RuntimeError):
                worker_pids(' '.join(labels),members=m['tp'],ep_members=[] if enabled else m['tp'])

    def test_domain_is_not_rank_sum(self):
        for ep in (True,False):
            m=topology(ep)
            waves=[observations(m,i) for i in range(1,5)]
            result=domain_counts(waves,'expert_capacity',True,membership=m)
            self.assertEqual((result['calls'],result['changed_min'],result['changed_max']),(4,4,4))
            self.assertEqual(result['rank_writes'],4 if ep else 32)
            self.assertEqual(result['waves'][0]['members'],m['tp'])
            self.assertEqual(result['waves'][0]['by_rank'],[0,0,0,0,0,1,0,0] if ep else [1]*8)

    def test_unverified_or_ambiguous(self):
        m=topology()
        before={r:{} for r in m['tp']}
        rows=observations(m,1)
        for bad in [rows[:-1],rows+[rows[0]],rows[1:]+[rows[1]]]:
            with self.assertRaisesRegex(ValueError,"MOE_MEMBERS"):
                group_wave(bad,before,'expert_capacity',True,membership=m)
        for what in ('tp','ep','ownership'):
            item=copy.deepcopy(m)
            if what=='ownership':
                item[what]['11']['start']=0
            else:
                item[what][0]=item[what][1]
            with self.assertRaises(ValueError):
                moe_domain(True,item)
        reports={r['rank']:r['value']['report'] for r in rows}
        with self.assertRaises(ValueError):
            moe_wave(reports,before,micro=True,capacity=True)
        for field,value in [('order_sha256','7'*64),('local',[48,96]),('eligible',{'97':1})]:
            data=copy.deepcopy(reports)
            data[14]['routing'][field]=value
            with self.assertRaises(ValueError):
                moe_wave(data,before,micro=True,capacity=True,membership=m)

class TestReplaySelection(unittest.TestCase):
    def test_layer_and_artifact(self):
        from service_trial21 import MOE_NAMES, MOE_WHEEL, REPLAY_WHEEL, text_check
        from test_moe_trial50 import site_group
        for name in MOE_NAMES:
            group=site_group(True,name,True)
            text_check(name,group,True,artifact=MOE_WHEEL)
            with self.assertRaisesRegex(ValueError,'MOE_UNREVIEWED_DOMAIN'):
                text_check(name,group,True,artifact=REPLAY_WHEEL)
            for item in group.values():
                item['dispatch']['selection']=dict(axis='uncompressed',stop=3,replay=True)
            with self.assertRaisesRegex(ValueError,'MOE_SITE'):
                text_check(name,group,True,artifact=REPLAY_WHEEL)
            for item in group.values():
                item['site']='language_model.model.layers.2.mlp'
            text_check(name,group,True,artifact=REPLAY_WHEEL)
            with self.assertRaisesRegex(ValueError,'MOE_UNREVIEWED_DOMAIN'):
                text_check(name,group,True,artifact=MOE_WHEEL)
            group['1']['dispatch']['selection']['stop']=4
            with self.assertRaises(ValueError):
                text_check(name,group,True,artifact=REPLAY_WHEEL)


class TestHealthReference(unittest.TestCase):
    def test_matrix_and_collective_reference(self):
        from health_review65 import signature,reference,verify_numeric,compare
        for rank in (0,1):
            row=dict(rank=rank,device=rank,backend='hccl',qualification_granted=False,
                     checks=[dict(dtype=dtype,step=i,local=signature(reference(rank)),
                             total=signature(reference(0)+reference(1)),matrix_equal=True,sum_equal=True)
                             for dtype in ('torch.bfloat16','torch.float32') for i in range(3)])
            verify_numeric(row,rank)
            for k,v in (('step',5),('local',signature(reference(1-rank))),('total','b'*64),('matrix_equal',False)):
                bad=copy.deepcopy(row)
                bad['checks'][2][k]=v
                with self.assertRaisesRegex(ValueError,'NUMERIC_REFERENCE'):
                    verify_numeric(bad,rank)
        with self.assertRaisesRegex(ValueError,'CONTROL_DRIFT'):
            compare(dict(prompts=[[1]],tokens=[[2]]),dict(prompts=[[3]],tokens=[[2]]))
