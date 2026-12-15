import copy
import json
import unittest
from service_trial21 import digest, plan
from test_service_trial21 import records
from review_admission21 import check_scope, revoked_binding


def sample(v41=False, load=False):
    args=records(v41)
    if load:
        args[3]['operation']='admission-load'
    doc=plan(*args)
    grant=dict(expires=doc['expires'],targets=sorted(doc['targets']),qualification_granted=False,
               permit=digest(json.dumps(doc,sort_keys=True).encode()))
    initial=args[0]
    initial['service']='demo'
    enabled=copy.deepcopy(initial)
    for name,s in enabled['sites'].items():
        if name in doc['targets']:
            s.pop('reason')
            s['permit']=grant['permit']
            for v in s['discovery'].values():
                v.pop('reason')
                v['permit']=grant['permit']
                s['site']=v['site']
        elif load:
            for v in s['discovery'].values():
                v['reason']='ValueError SERVICE_TRIAL_TARGET'
    return initial,enabled,copy.deepcopy(initial),grant,doc


class Audit(unittest.TestCase):
    def test_replay(self):
        for case in ((False,False),(True,False),(False,True)):
            record=sample(*case)
            self.assertEqual(check_scope(*record),record[3]['permit'])

    def test_refuse_changed_document_or_members(self):
        for i in range(5):
            record=sample()
            name='b3.row2.weight_requant'
            if i==0:
                record[2]['identity'][1]['boot']='changed'
            if i==1:
                record[1]['sites'][name]['discovery']['1']['ownership']={}
            if i==2:
                record[3]['targets'].pop()
            if i==3:
                record[2]['sites'][name]['permit']='kept'
            if i==4:
                record[3]['expires']+=1
            with self.assertRaises((ValueError,RuntimeError)):
                check_scope(*record)

    def test_recovery_proof(self):
        key=dict(name='b3.row2.weight_requant',owner='o',key=['server','o',22])
        op=dict(active_key=key,evidence=dict(permit='p'))
        marker=dict(permit='p',owner='o',generation=22)
        stamp=dict(service='server',owner='o',generation=22,action='disable')
        rows=[dict(rank=i,owner='o',generation=22,restored=True,bytes_verified=True,idle_audit=True,
                   final=dict(physical_recovery=[dict(bytes=1,before_sha256='a',restored_sha256='a')]))
              for i in (0,1)]
        closed=dict(evidence=dict(stamp=stamp),recovery_proven=True,ranks=rows)
        args=('p',op,marker,closed,dict(active_key=None,inflight=0),[0,1])
        revoked_binding(*args)
        for k,bad in (('generation',23),('rank',1),('final',{'physical_recovery':[]}),('idle_audit',False)):
            wrong=copy.deepcopy(args)
            wrong[3]['ranks'][0][k]=bad
            with self.assertRaises((RuntimeError,ValueError)):
                revoked_binding(*wrong)


if __name__=='__main__':
    unittest.main()
