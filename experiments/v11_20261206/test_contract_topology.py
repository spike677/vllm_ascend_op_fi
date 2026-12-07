"""CPU policy fixtures; synthetic proof digests never grant deployed qualification."""
import unittest
from collections import Counter
from fault_injection.b3.capability_inventory import build_inventory, fact
from fault_injection.b3.deployment_bindings import DeploymentBindings
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.entry_contract_catalog import REGISTRY
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import RECIPES
from test_shared_contracts import Model, groups, pass_contract

def fixture(size, *, capacity=8, hidden=5120, ep=False):
    topology=groups(size=size)
    if ep:topology['ep']=fact(dict(topology['tp']['value']), ['actual-ep-cpu-fixture'])
    env={'cpu_fixture':True,'launch':{'max_num_seqs':capacity,'enforce_eager':True}}
    inventory=build_inventory(Model(visual=True,hidden=hidden),topology=topology,environment=env)
    # State-policy isolation: physical probes have independent tests; these
    # explicit synthetic facts are never serialized to a deployment input.
    inventory['features']['w8a8']=fact(True,['CPU policy fixture'])
    inventory['features']['vocabulary_parallel']=fact([{'cpu_fixture':True}],['CPU policy fixture'])
    inventory['sha256']=fingerprint({k:v for k,v in inventory.items() if k!='sha256'})
    d=DeploymentBindings(env,inventory,'CPU-only')
    for cid in REGISTRY['contracts']:
        if cid!='C20':pass_contract(d,cid)
    d.observe_failure('C20','TOPOLOGY_VALIDATION_REQUIRED:kv_page_release')
    for name,r in REGISTRY['recipes'].items():
        for role in r['roles']:d.record_role(role,sites=['cpu-only'],proof_sha256=['a'*64])
        for branch in r['branch_contracts']:
            d.select_branch(name,branch['selection'],branch['contract_ids'],['b'*64])
    return d

class TopologyTests(unittest.TestCase):
    def test_unknown_foundation_does_not_hide_proven_impossibility(self):
        env={'cpu_fixture':True,'launch':{'max_num_seqs':1}}
        inventory=build_inventory(Model(visual=False,hidden=4096),topology=groups(size=1),environment=env)
        d=DeploymentBindings(env,inventory,'CPU-only-no-binding')
        report=d.report(RECIPES)
        self.assertEqual(report['foundation']['status'],'UNKNOWN')
        for name in ('comm.allreduce_quant.entry','comm.allreduce_quant.native',
                     'quant.batch_scale_crowding','attention.destination_misdirect','vision.spatial_padding'):
            self.assertEqual(report['public_names'][name]['state'],'unavailable',name)
        self.assertTrue(all(not row['allowed'] for row in report['public_names'].values()))
        self.assertEqual(report['public_names']['norm.output_gain']['state'],'unknown')

    def test_tp1_tp4_tp8_ep_all_65_states_and_c20_isolation(self):
        for size,ep in ((1,False),(4,False),(8,True)):
            with self.subTest(size=size,ep=ep):
                d=fixture(size,ep=ep);report=d.report(RECIPES)
                self.assertEqual(sum(report['name_states'].values()),65)
                self.assertEqual(report['foundation']['status'],'PASS')
                self.assertEqual(report['public_names']['norm.output_gain']['state'],'available_unvalidated')
                for name,recipe in REGISTRY['recipes'].items():
                    row=report['public_names'][recipe['public_name']]['recipes'][name]
                    sharding=RECIPES[name]['sharding']
                    if size==1 and sharding=='communication':
                        self.assertEqual((row['state'],row['reason']),('unavailable','COMMUNICATION_REQUIRES_MULTIPLE_RANKS'))
                    elif sharding in ('vocabulary','kv_head','communication','batch_shared'):
                        self.assertEqual(row['state'],'unknown')
                        self.assertIn('TOPOLOGY_VALIDATION_REQUIRED',row['reason'])
                    elif 'C20' in recipe['required_contract_ids']:
                        self.assertEqual(row['state'],'unknown')
                    else:
                        self.assertEqual(row['state'],'available_unvalidated',name)
                        self.assertNotIn('C20',row['blocking_contracts'])
                self.assertEqual(report['name_states']['validated'],0)

    def test_proven_impossibility_is_unavailable_not_unverified(self):
        d=fixture(4,capacity=1,hidden=4096);report=d.report(RECIPES)
        for name,definition in RECIPES.items():
            row=d.recipe_state(name,definition)
            if definition['sharding']=='batch_shared':
                self.assertEqual(row['reason'],'BATCH_SHARED_REQUIRES_MULTIPLE_SEQUENCES')
                self.assertEqual(row['state'],'unavailable')
            if definition['kind']=='native_attention':
                self.assertEqual(row['state'],'unavailable')
                self.assertIn('WIDTH',row['reason'])
        self.assertEqual(sum(report['name_states'].values()),65)

    def test_tp2_existing_admission_and_formal_qualification_do_not_change(self):
        for kind in ('replicated','row_sharded','column_sharded','vocabulary','kv_head','communication','batch_shared'):
            result=Group((2,5),0).applicability(kind,max_num_seqs=8)
            self.assertTrue(result['applicable']);self.assertFalse(result['qualified'])
        self.assertEqual(Group((2,),0).applicability('communication')['state'],'unavailable')
        self.assertEqual(Group((2,4,6,8),0).applicability('vocabulary')['state'],'unknown')

    def test_missing_rank_still_rejected_for_noncontiguous_n_rank_members(self):
        group=Group((1,3,5,7,9,11,13,15),2)
        replies=[dict(rank=r,members=group.members,sequence=4,owner='test') for r in group.members]
        self.assertEqual(len(group.checked_replies(replies,sequence=4,owner='test')),8)
        with self.assertRaisesRegex(ValueError,'RANK_REPLY'):
            group.checked_replies(replies[:-1],sequence=4,owner='test')

if __name__=='__main__':unittest.main()
