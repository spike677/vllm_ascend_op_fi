"""Validate the bounded blue trial driver against the actual installed test records."""
from pathlib import Path
import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch
import service_trial21 as trial
from source_review21 import U, read


def records(v41):
    base=read(U/('vn2-review.json' if v41 else 'n2-review.json'))
    cpu=read(U/'cpu-dev5-groups.json')
    good,=[s for s in cpu['tests'] if s['case']=='normal' and s['distinct_processes']==2 and
           s['expert_parallel']==v41]
    profiles=copy.deepcopy(base['profiles'])
    for p in profiles:
        p.update(boot=base['workers'][p['rank']]['boot_sha256'][:32],plugin=True,measure=False)
    result={}
    for name in trial.REVIEWED:
        why='SERVICE_SINGLE_SEQUENCE' if v41 and name==trial.SHARED else 'SERVICE_READ_ONLY'
        facts={str(i):dict(method='SqueezeV1' if v41 else 'SqueezeV2',site=good['site'],
                   ownership=ownership,reason='ValueError '+why,replica='same' if v41 else None,
                   witness=trial.digest(str(i).encode())) for i,ownership in enumerate(good['ownership'])}
        result[name]=dict(reason='denied',discovery=facts)
    return (dict(identity=profiles,sites=result,exit_code=0,active_key=None,inflight=0,qualification_granted=False),
            dict(phase='RUNNING',devices_used=True,image=base['device']['image'],model=base['model'],
                 qualification_granted=False),read(U/'build-dev5.json'),
            dict(operation='admission',model='v41' if v41 else 'q4'))


class Driver(unittest.TestCase):
    def test_exact_reviewed_instances(self):
        for v in (True,False):
            grant=trial.plan(*records(v))
            self.assertEqual(set(grant['targets']),trial.REVIEWED-({trial.SHARED} if v else set()))
            self.assertEqual(set(grant['boots']),{'0','1'})

    def test_preflight_grant_scopes(self):
        for v41 in (True,False):
            args=records(v41)
            self.assertEqual(trial.reviewed_scope(*args[2:]),set(trial.plan(*args)['targets']))
            args[2]['sha256']=trial.QSA_WHEEL
            if v41:
                with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                    trial.reviewed_scope(*args[2:])
            else:
                self.assertEqual(trial.reviewed_scope(*args[2:]),{trial.QSA_TARGET})
            for invalid in (dict(args[3],operation='admission-load'),dict(args[3],targets=['all'])):
                with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                    trial.reviewed_scope(args[2],invalid)

    def test_only_reviewed_reader_pair(self):
        args=records(False)
        args[2]['sha256']=trial.QSA_WHEEL
        group=args[0]['sites'][trial.QSA_TARGET]['discovery']
        with self.assertRaisesRegex(ValueError,'QSA_SCOPE'):
            trial.plan(*args)
        for row in group.values():
            row['dispatch']=dict(adapter='qsa-input.1',qsa=trial.QSA_PATH,branch='direct_apply',
                                 hot=False,shared_eligible=True,fused=False,
                                 index=trial.Q4[2].rsplit('.',1)[0]+'.indexer.index_qk_proj')
        self.assertEqual(set(trial.plan(*args)['targets']),{trial.QSA_TARGET})
        group['0']['dispatch']['hot']=True
        with self.assertRaisesRegex(ValueError,'QSA_SCOPE'):
            trial.plan(*args)
        args[3]['operation']='admission-load'
        with self.assertRaises(ValueError):
            trial.plan(*args)
        args=records(True)
        args[2]['sha256']=trial.QSA_WHEEL
        with self.assertRaises(ValueError):
            trial.plan(*args)

    def test_reviewed_contract_build(self):
        for expert in (False,True):
            args=records(expert)
            args[2]['sha256']=trial.CONTRACT_WHEEL
            if not expert:
                with self.assertRaisesRegex(ValueError,'QSA_SCOPE'):
                    trial.plan(*args)
                rows=args[0]['sites'][trial.QSA_TARGET]['discovery']
                for row in rows.values():
                    row['dispatch']=dict(adapter='qsa-input.1',qsa=trial.QSA_PATH,branch='direct_apply',
                         hot=False,shared_eligible=True,fused=False,
                         index=trial.Q4[2].rsplit('.',1)[0]+'.indexer.index_qk_proj')
            targets=trial.REVIEWED-({trial.SHARED} if expert else set())
            self.assertEqual(set(trial.plan(*args)['targets']),targets)
            if not expert:
                rows['1']['dispatch']['fused']=True
                with self.assertRaisesRegex(ValueError,'QSA_SCOPE'):
                    trial.plan(*args)
                rows['1']['dispatch']['fused']=False
                args[3]['operation']='admission-load'
                self.assertEqual(set(trial.plan(*args)['targets']),trial.LOAD_TARGETS)
            args[2]['sha256']='1'*64
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                trial.plan(*args)

    def test_multi_requires_its_own_profile_and_proof(self):
        for op in ('multi','multi-measure','multi-load'):
            args=records(True)
            args[3]['operation']=op
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                trial.plan(*args)
            args[2]['sha256']=trial.CONTRACT_WHEEL
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_GROUP'):
                trial.plan(*args)
            for r in args[0]['identity']:
                r.update(capacity=8,measure=op=='multi-measure')
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_SITE'):
                trial.plan(*args)
            for v in args[0]['sites'][trial.SHARED]['discovery'].values():
                v['reason']='ValueError SERVICE_READ_ONLY'
            self.assertEqual(set(trial.plan(*args)['targets']),
                             trial.LOAD_TARGETS if op=='multi-load' else trial.REVIEWED)
            args[0]['identity'][0]['measure']=op!='multi-measure'
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_GROUP'):
                trial.plan(*args)
            args[3]['model']='q4'
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                trial.plan(*args)

    def test_only_three_load_targets(self):
        for v41 in (True,False):
            args=records(v41)
            args[3]['operation']='admission-load'
            if v41:
                with self.assertRaises(ValueError):
                    trial.plan(*args)
            else:
                self.assertEqual(set(trial.plan(*args)['targets']),trial.LOAD_TARGETS)

    def test_other_deployment(self):
        for i,k,x in ((0,'active_key','other'),(0,'inflight',1),(1,'devices_used',False),
                      (1,'image','unrelated'),(1,'model','unrelated'),(2,'sha256','changed'),
                      (3,'operation','sweep')):
            args=records(False)
            args[i][k]=x
            with self.assertRaises(ValueError):
                trial.plan(*args)

    def test_rank_mismatch(self):
        for k,x in (('site','other'),('method','other'),('witness','missing'),
                    ('replica','mismatch'),('ownership',{}),('reason','unexpected')):
            args=records(True)
            args[0]['sites']['b3.row2.weight_requant']['discovery']['1'][k]=x
            with self.assertRaises(ValueError):
                trial.plan(*args)

    @unittest.skipIf(os.name=='nt','POSIX file checks run inside the target image')
    def test_explicit_revoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'only'
            with patch.object(trial,'PERMIT',path),patch.dict(os.environ,{'DCAT_SERVICE_TRIAL_FILE':str(path)}):
                token=trial.stage(trial.plan(*records(False)))
                self.assertEqual(path.stat().st_mode & 0o777,0o400)
                with self.assertRaises(ValueError):
                    trial.revoke('bad')
                trial.revoke(token)
                self.assertFalse(path.exists())


if __name__=='__main__':
    unittest.main()
