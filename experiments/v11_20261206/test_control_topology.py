import copy
import sys
import types
import unittest
from unittest.mock import patch
from fault_injection.b3.control_topology import actual_members,review_identities
from fault_injection.b3.group import Group
from fault_injection.b3.control_contract import validate
from fault_injection.b3.sharding_facts import review_control_catalogue


class ControlTopologyTests(unittest.TestCase):
    def rows(self):
        return [dict(ok=True,rank=r,value=dict(members=[3,7,11,15],
            data_members=[3,7] if r<10 else [11,15],local_rank=i%2))
            for i,r in enumerate((3,7,11,15))]

    def test_all_control_workers_and_independent_data_partitions(self):
        self.assertEqual(review_identities(list(reversed(self.rows()))),(3,7,11,15))
        rows=self.rows()[:2]
        for r in rows:r['value']['members']=[3,7]
        self.assertEqual(review_identities(rows),(3,7))

    def test_missing_duplicate_foreign_worker_and_reordered_group_rejected(self):
        for rows in (self.rows()[:-1],self.rows()[:3]+self.rows()[:1]):
            with self.assertRaisesRegex(ValueError,'ALL_WORKERS'):review_identities(rows)
        rows=self.rows();rows[1]['value']['members']=[7,3,11,15]
        with self.assertRaisesRegex(ValueError,'WORLD_CHANGED'):review_identities(rows)
        rows=self.rows();rows[1]['rank']=99
        with self.assertRaisesRegex(ValueError,'ALL_WORKERS'):review_identities(rows)

    def test_overlapping_and_disagreeing_data_groups_rejected(self):
        rows=self.rows();rows[1]['value'].update(data_members=[3,7,11],local_rank=1)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_OR_OVERLAP'):review_identities(rows)
        rows=self.rows();rows[1]['value']['local_rank']=0
        with self.assertRaisesRegex(ValueError,'LOCAL_RANK'):review_identities(rows)

    def test_live_world_read_never_calls_a_global_collective(self):
        world=types.SimpleNamespace(ranks=[3,7,11,15],rank_in_group=1,cpu_group=object())
        parallel=types.ModuleType('vllm.distributed.parallel_state')
        parallel.get_world_group=lambda:world
        with patch.dict(sys.modules,{'vllm.distributed.parallel_state':parallel}), \
                patch('torch.distributed.get_world_size',return_value=4), \
                patch('torch.distributed.all_gather_object',side_effect=AssertionError('NO_GLOBAL_COLLECTIVE')):
            self.assertEqual(actual_members(types.SimpleNamespace(rank=7),Group((3,7),1)),(3,7,11,15))
            world.rank_in_group=0
            with self.assertRaisesRegex(ValueError,'RUNTIME_MISMATCH'):
                actual_members(types.SimpleNamespace(rank=7),Group((3,7),1))

    def test_control_contract_requires_all_workers_not_just_local_tp(self):
        r=types.SimpleNamespace(group=Group((11,15),0),control_members=(3,7,11,15),rank=11,
            mode='daily',boot_id='eleven')
        c=dict(call_id='1'*32,mode='daily',recipe_sha256='a'*64,members=[3,7,11,15],
            boot_ids={'3':'three','7':'seven','11':'eleven','15':'fifteen'})
        self.assertEqual(validate(r,c,digest='a'*64)['boot_id'],'eleven')
        c['members']=[11,15];c['boot_ids']={'11':'eleven','15':'fifteen'}
        with self.assertRaisesRegex(ValueError,'GROUP_CHANGED'):validate(r,c,digest='a'*64)

    def shards(self):
        return [dict(kind='vocabulary',sites={'head':dict(rank=r,members=[3,7] if i<2 else [11,15],
            vocabulary_size=8,start=4*(i%2),end=4*(i%2+1))}) for i,r in enumerate((3,7,11,15))]

    def test_vocabulary_is_complete_per_data_group_not_whole_world(self):
        result=review_control_catalogue(self.shards(),(3,7,11,15))
        self.assertEqual([x['data_members'] for x in result],[[3,7],[11,15]])
        self.assertEqual(len(result[0]['sites']['head']['facts']),2)

    def test_shard_missing_worker_gap_foreign_group_and_cross_site_identity_rejected(self):
        with self.assertRaisesRegex(ValueError,'ALL_RANKS'):
            review_control_catalogue(self.shards()[:-1],(3,7,11,15))
        rows=self.shards();rows[3]['sites']['head']['start']=5
        with self.assertRaisesRegex(ValueError,'GAP_OR_OVERLAP'):review_control_catalogue(rows,(3,7,11,15))
        rows=self.shards();rows[1]['sites']['head']['members']=[3,7,11]
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_OR_OVERLAP'):review_control_catalogue(rows,(3,7,11,15))
        rows=self.shards();rows[0]['sites']['other']=copy.deepcopy(rows[0]['sites']['head']);rows[0]['sites']['other']['rank']=7
        with self.assertRaisesRegex(ValueError,'WORKER_GROUP_CHANGED'):review_control_catalogue(rows,(3,7,11,15))

    def test_stage_local_targets_may_differ_only_between_complete_tp_groups(self):
        rows=self.shards()
        for row in rows[2:]:row['sites']={'stage1.head':row['sites'].pop('head')}
        self.assertEqual(len(review_control_catalogue(rows,(3,7,11,15))),2)
        rows[3]['sites']={'different':rows[3]['sites'].pop('stage1.head')}
        with self.assertRaisesRegex(ValueError,'TARGET_SET_CHANGED'):review_control_catalogue(rows,(3,7,11,15))


class DeploymentObservationTests(unittest.TestCase):
    def test_eight_distinct_workers_and_independent_ep(self):
        from fault_injection.b3.control_topology import deployment_observation
        members=list(range(8))
        for rank in members:
            worker=types.SimpleNamespace(rank=rank)
            proof={'checks': ['original']}
            runtime=types.SimpleNamespace(rank=rank, worker=worker, control_members=members, boot_id=str(rank),
                _identity_current=lambda:None, audit=lambda:{'rank':rank},
                runner_adapter=types.SimpleNamespace(kind='stored_batch',source_proof=proof))
            groups={'tp':{'value':{'members':members}}, 'ep':{'status':'unknown'}}
            with patch('fault_injection.b3.capability_inventory.collect_topology',return_value=groups) as collect:
                row=deployment_observation(runtime)
                collect.assert_called_once_with(worker)
            self.assertEqual(row['rank'],rank)
            self.assertEqual(row['topology']['ep'],{'status':'unknown'})
            row['source']['checks'].clear()
            self.assertEqual(proof['checks'],['original'])
            self.assertFalse(row['qualification_granted'])
            def stale():raise ValueError('IDENTITY_CHANGED')
            runtime._identity_current=stale
            with self.assertRaisesRegex(ValueError,'IDENTITY_CHANGED'):deployment_observation(runtime)
