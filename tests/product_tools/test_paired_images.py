"""Independent tests for the matched CFE and Qwen4 image collector."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_snapshot_ownership import Owners
from tools.service_validation import paired_images as subject
import test_dedicated_qsa_tp as four
import test_paired_commands as cli
import test_paired_expert_io as ep
import test_replica_switch as vision


class Inputs(unittest.TestCase):
    def test_installed_selections(self):
        seen=set()
        for task,names in subject.SCOPES.items():
            with patch.dict(os.environ,cli.environment(task)):
                rows=cli.bound(task)
            self.assertEqual(set(names),{r['internal'] for r in rows})
            for row in rows:
                layers=subject.selection(row)
                seen.add((task,row['public']))
                self.assertEqual(layers,(3,) if row['internal'] in subject.qsa.WEIGHTS else None)
                with self.assertRaisesRegex(ValueError,'PAIRED_IMAGE_VARIANT'):
                    subject.selection(dict(row,task='q4-ep-stack'))
                with self.assertRaisesRegex(ValueError,'PAIRED_IMAGE_FILTER'):
                    subject.selection(dict(row,recovery='RESTART_REQUIRED'))
                with self.assertRaisesRegex(ValueError,'PAIRED_IMAGE_FILTER'):
                    subject.selection(dict(row,target_filter=dict(row['target_filter'],module_glob='*')))
        self.assertEqual(len(seen),14)

    def test_two_branches_match_their_own_first_joint_wave(self):
        controls=ep.Effects()
        controls.setUp()
        self.addCleanup(controls.doCleanups)
        result=dict(requests=controls.result['requests'],waves=[])
        for i,w in enumerate(controls.result['waves']):
            q=dict(w,joint_slots=int(i==2),joint_by_owner=[0,0,0,int(i==2)])
            result['waves'].append(dict(shared=dict(qsa=q,expert=deepcopy(w))))
        roles={'qsa','expert'}
        subject.join_branches(controls.doc,'c',result,roles)
        effects=result['shared_by_branch']
        self.assertEqual({k:e['first_joint_wave'] for k,e in effects.items()},
                         {'qsa':2,'expert':3})
        for change in ('role','owner','joint'):
            invalid=deepcopy(result)
            wave=invalid['waves'][2]['shared']
            if change=='role':
                del wave['expert']
            elif change=='owner':
                wave['qsa']['joint_by_owner']=[1,0,0,0]
            else:
                wave['qsa'].update(joint_slots=0,joint_by_owner=[0]*4)
            with self.assertRaisesRegex(ValueError,'PAIRED_'):
                subject.join_branches(controls.doc,'c',invalid,roles)

    def test_joint_is_not_a_scale_change_or_an_old_step(self):
        controls=ep.Effects()
        controls.setUp()
        self.addCleanup(controls.doCleanups)
        docs=controls.fixture.docs
        result=controls.result
        task='q4-dp-queries'
        samples=subject.waves(task)
        self.assertEqual(subject.references(controls.name,samples),[2,3,4])
        result['requests']=subject.paired_routes.check_requests(controls.doc,'c',name=controls.name,task=task)
        steps=[[] for _ in range(4)]
        for i in range(len(samples)):
            if i>=2:
                steps[3].append(dict(shared_fields={'q':[int(i==3),1,int(i==3)]}))
            docs[f'c-query-{i}']=dict(ranks=[dict(value=dict(report=dict(replica_axis=dict(
                steps=deepcopy(v))))) for v in steps])
        subject.join_shared(controls.doc,'c',result)
        self.assertEqual(result['first_joint_wave'],3)
        self.assertEqual([r['joint_slots'] for r in result['waves']],[0,0,0,1,0])
        self.assertEqual(result['matched_effect']['status'],'MATCHED_INPUTS')
        with self.assertRaises(KeyError):
            subject.join_shared(lambda key: {}[key] if key=='c-shared-base-3' else docs[key],'c',result)
        docs['c-query-4']['ranks'][-1]['value']['report']['replica_axis']['steps'][0]={}
        with self.assertRaisesRegex(ValueError,'STEP_PREFIX'):
            subject.join_shared(controls.doc,'c',result)

    def test_visual_witness_and_partition(self):
        pair=vision.Pair(vision.Q)
        census=pair.census
        ids,sites=vision.targets(census,pair.modules)
        ranks=list(ids)
        owners=Owners.bind(dict(census,api_count=1,apis=[0],lb='internal',phase='startup',width=2),
                           list(ids.values()))
        with patch.dict(os.environ,cli.environment('visual')):
            rows=cli.bound('visual')
        for row in rows:
            name=row['internal']
            view=dict(identity=list(ids.values()),sites=[
                dict(rank=r,boot=ids[r]['boot'],ok=True,sites={name:dict(sites[r],
                    candidate_only=True,reason='DP2_READ_ONLY')}) for r in ranks])
            grant=dict(scope='isolated-development',boots={str(r):ids[r]['boot'] for r in ranks},
                       expires=100,targets={name:{str(r):sites[r]['witness'] for r in ranks}})
            grant['sha256']=hashlib.sha256(json.dumps(grant,sort_keys=True).encode()).hexdigest()
            entry=subject.bind(view,census,owners,row,grant)
            self.assertTrue(entry.visual)
            for program,family in (('dcat','dcat'),('dcatpfi-registry','registry')):
                self.assertEqual(entry.commands(program)[1]['open'],row[family]['enable'])
            view['sites'][-1]['sites'][name]['witness']='c'*64
            with self.assertRaisesRegex(ValueError,'IMAGE_WITNESS'):
                subject.bind(view,census,owners,row,grant)
            data={}
            for i,live in enumerate(((2,0),(2,2),(3,4))):
                reports=[]
                for r in ranks:
                    n=live[ids[r]['replica']['engine']]
                    desc=subject.CONTRACTS[name]
                    payload=dict(membership_sha256=str(n),batches={},role=desc.role.key,steps=n,
                        reader=desc.role.reader('q4'),readers=n,missing=0,attempts=dict(consumed=n),
                        visual=dict(images=n,patches=9*n,pairs=n if desc.mode=='image_previous' else 0))
                    reports.append(dict(rank=r,value=dict(report=payload)))
                data[f'v-query-{i}']=dict(ranks=reports)
            def replay():
                return subject.image_reads(data.__getitem__,'v',subject.waves('visual'),owners,name)
            result=replay()
            self.assertTrue(result['each_engine_read'])
            self.assertEqual((result['images_read'],result['projection_calls']),(7,7))
            self.assertEqual(result['operand_mode'],desc.mode)
            if desc.mode=='image_previous':
                self.assertEqual((result['same_image_pairs'],result['retained_pairs']),(7,0))
            if desc.mode=='patch_truncate_fp16':
                self.assertFalse(result['kernel_accumulator_proven'])
            if desc.mode=='patch_asymmetric':
                self.assertFalse(result['transposed_convolution_proven'])
            merged=deepcopy(data)
            for rank in merged['v-query-2']['ranks']:
                if rank['rank'] in owners.tp[1]:
                    rank['value']['report'].update(steps=3,attempts=dict(consumed=3))
            counts=subject.image_reads(merged.__getitem__,'v',subject.waves('visual'),owners,name)
            self.assertEqual((counts['images_read'],counts['projection_calls']),(7,6))
            self.assertEqual([[x['images'] for x in wave] for wave in result['waves']],[[2,0],[0,2],[1,2]])
            if desc.mode=='image_previous':
                original=deepcopy(data)
                def change(group,wave,**counts):
                    for receipt in data['v-query-'+str(wave)]['ranks']:
                        if receipt['rank'] in owners.tp[group]:
                            receipt['value']['report']['visual'].update(counts)
                # Third wave has only one new image here. Check the delta,
                # even when both members give the same inflated pair count.
                for counts in (dict(pairs=4),dict(patches=19,pairs=3)):
                    change(0,2,**counts)
                    with self.assertRaisesRegex(ValueError,'VISUAL_BOUNDS'):
                        replay()
                    data=deepcopy(original)
                change(0,2,patches=19,pairs=2)
                singleton=replay()['waves'][2][0]
                self.assertEqual((singleton['pairs'],singleton['no_donor_from_counts']),(0,1))
                data=deepcopy(original)
                change(1,2,patches=21,pairs=3)
                for receipt in data['v-query-2']['ranks']:
                    if receipt['rank'] in owners.tp[1]:
                        receipt['value']['report']['examples']={'2-multi':dict(step=4,
                            read=dict(images=2,patches=3,pairs=1,spans=[[0,1],[1,3]],swaps=[[1,2]]))}
                sampled=replay()['waves'][2][1]
                self.assertEqual((sampled['sampled_pairs'],sampled['sampled_singletons']),(1,1))
                for receipt in data['v-query-2']['ranks']:
                    if receipt['rank'] in owners.tp[1]:
                        receipt['value']['report']['examples']['2-multi']['read']['swaps']=[[0,1]]
                with self.assertRaisesRegex(ValueError,'VISUAL_SPANS'):
                    replay()
                data=original
            data['v-query-1']['ranks'][-1]['value']['report']['readers']=0
            with self.assertRaisesRegex(ValueError,'VISUAL_REPLICA'):
                replay()


class Bindings(unittest.IsolatedAsyncioTestCase):
    async def test_real_paired_discovery_and_grant(self):
        original=four.FourWorkers.replay
        checked=[]
        async def inspect(fixture,shown,apis,control,sim,opened,grant,layers,criteria,idle):
            task=os.environ['DCAT_DEDICATED_TASK']
            name=opened['active_key']['name']
            row,=[r for r in cli.bound(task) if r['internal']==name]
            raw=Path(os.environ['DCAT_SERVICE_TRIAL_FILE']).read_bytes()
            def bind(record,wire=raw):
                return subject.bind(apis[0],merge_views(apis),control.owners,row,record,wire=wire)
            with self.assertRaisesRegex(ValueError,'IMAGE_GRANT_SHA'):
                bind(grant,raw+b' ')
            verify=bind(grant)
            self.assertEqual(verify.layers,layers)
            self.assertEqual(verify.sites,opened['evidence']['discovery'])
            self.assertEqual(verify.ticket,shown['sites'][name]['target'])
            self.assertEqual(verify.row['target_filter'],criteria)
            wrong=deepcopy(grant)
            wrong['boots'][str(control.owners.members[-1])]='stale'
            with self.assertRaisesRegex(ValueError,'IMAGE_GRANT'):
                bind(wrong)
            checked.append(task)
            await original(fixture,shown,apis,control,sim,opened,grant,layers,criteria,idle)
        with patch.object(four.FourWorkers,'replay',inspect):
            for weight in (True,False):
                await four.FourWorkers().run_cycle(weight,commands=True,idle=not weight)
        self.assertEqual(checked,['q4-dp-persistent','q4-dp-scales'])
