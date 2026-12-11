import copy
import unittest
from fault_injection.b3.composition_gate import assess,from_protocols,patterns_for_role,ADAPTERS,CONDITIONS
from fault_injection.b3.sharding_facts import review,review_catalogue


class CompositionGateTests(unittest.TestCase):
    def fact(self):
        ref=dict(path='model.py',sha256='a'*64)
        return dict(public_name='norm',internal_name='test',
            composition_patterns=patterns_for_role('decoder.input_and_post_attention_norm'),
            conditions={k:dict(state='MATCHED',evidence=[ref]) for k in CONDITIONS})
    def test_same_gate_is_role_trial_only(self):
        r=assess(self.fact(),ADAPTERS)
        self.assertTrue(r['eligible_for_role_trial']);self.assertFalse(r['open']);self.assertFalse(r['qualification_granted'])
    def test_each_condition_and_unrecognized_combination_is_local(self):
        for key in CONDITIONS:
            f=self.fact();f['conditions'][key]['state']='UNKNOWN'
            self.assertEqual(assess(f,ADAPTERS)['missing'],[key])
        for field,value in [('unresolved_dynamic_branches',['new switch']),('unconfirmed_correspondence',['GLM name'])]:
            f=self.fact();f[field]=value;self.assertFalse(assess(f,ADAPTERS)['eligible_for_role_trial'])
        f=self.fact();f['composition_patterns'][0]['pattern']='unknown_norm_chain'
        self.assertIn('UNDECLARED_COMPOSITION:unknown_norm_chain',assess(f,ADAPTERS)['missing'])
        self.assertTrue(assess(self.fact(),ADAPTERS)['eligible_for_role_trial'])
    def test_source_declaration_needs_consumers_and_recovery(self):
        ref=dict(path='norm.py',sha256='a'*64)
        p=dict(producer='norm',consumers=['linear'],binding='after_load',recovery='private_output',boundary='forward_oot',source_evidence=[ref])
        args=dict(definition={'scope':'decoder.input_and_post_attention_norm'},model_evidence=[ref],patterns=patterns_for_role('decoder.input_and_post_attention_norm'),adapters=ADAPTERS,sharing_proven=True,targets_unique=True)
        self.assertTrue(from_protocols(rule={'protocols':[p]},**args)['eligible_for_role_trial'])
        for field,condition in [('consumers','producer_consumer'),('recovery','lifecycle_recovery')]:
            bad=copy.deepcopy(p);bad.pop(field)
            self.assertIn(condition,from_protocols(rule={'protocols':[bad]},**args)['missing'])


class ShardFactsTests(unittest.TestCase):
    def rows(self,n):
        members=tuple(2*i+3 for i in range(n))
        return members,[dict(rank=r,members=list(members),vocabulary_size=n*10,start=i*10,end=(i+1)*10,
            total_heads=2,local_heads=1,head_ids=[i//(n//2)],collective_members=list(members),max_num_seqs=8) for i,r in enumerate(members)]
    def test_arbitrary_n_uses_actual_shards(self):
        for n in (2,4,8):
            members,rows=self.rows(n)
            for kind in ('vocabulary','kv_head','communication','batch_shared'):
                r=review(kind,members,list(reversed(rows)))
                self.assertEqual(r['state'],'available_unvalidated');self.assertFalse(r['qualified'])
    def test_missing_duplicate_gap_overlap_and_wrong_collective_rejected(self):
        members,rows=self.rows(4)
        for bad in (rows[:-1],rows[:-1]+[rows[0]]):
            with self.assertRaisesRegex(ValueError,'ALL_RANKS'):review('vocabulary',members,bad)
        for change in (1,-1):
            bad=copy.deepcopy(rows);bad[1]['start']+=change
            with self.assertRaisesRegex(ValueError,'GAP_OR_OVERLAP'):review('vocabulary',members,bad)
        bad=copy.deepcopy(rows);bad[1]['head_ids']=[0];bad[2]['head_ids']=[0]
        with self.assertRaisesRegex(ValueError,'COVERAGE_OR_REPLICATION'):review('kv_head',members,bad)
        bad=copy.deepcopy(rows);bad[0]['collective_members']=[0,1]
        with self.assertRaisesRegex(ValueError,'COLLECTIVE_GROUP'):review('communication',members,bad)
    def test_pre_enable_catalogue_requires_all_matching_sites(self):
        members,rows=self.rows(4);entries=[dict(kind='vocabulary',sites={'head':r}) for r in rows]
        self.assertEqual(set(review_catalogue(entries,members)),{'head'})
        entries[1]['sites']={}
        with self.assertRaisesRegex(ValueError,'TARGET_SET'):review_catalogue(entries,members)

class PreEnableTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_partition_receipt_refuses_before_enable_rpc(self):
        from dcatpfi_tools.b3_control import Control
        calls=[]
        async def rpc(action,payload):calls.append(action);raise AssertionError('must refuse before RPC')
        control=Control(rpc,None,None,members=(3,5,7,9))
        members,rows=ShardFactsTests().rows(4)
        control.catalogue=[dict(rank=r['rank'],ok=True,value=dict(recipes={'vocab':dict(supported=True,
            recipe_sha256='a'*64,recipe=dict(kind='weight'),sharding_facts=dict(kind='vocabulary',sites={'head':r}))})) for r in rows]
        del control.catalogue[1]['value']['recipes']['vocab']['sharding_facts']
        reply=await control.command('enable',{'name':'vocab'})
        self.assertEqual(reply['exit_code'],4);self.assertIn('SHARD_CATALOGUE_ALL_RANKS',reply['code'])
        self.assertEqual(calls,[]);self.assertIsNone(control.active)

if __name__=='__main__':unittest.main()


class LiveBoundaryRegressionTests(unittest.TestCase):
    def test_rope_shared_cache_uses_distinct_parent_boundaries(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from fault_injection.b3.component_registry import ComponentRegistry
        ref=dict(path='rope.py',sha256='a'*64)
        proof=dict(producer='qkv',consumers=['q','k'],boundary='parent.forward',binding='after_load',recovery='private',source_evidence=[ref])
        shared=object();p0=NS(rotary_emb=shared);p1=NS(rotary_emb=shared)
        model=NS(named_modules=lambda:[('a',p0),('b',p1)])
        registry=ComponentRegistry('x',model=model)
        with patch.object(registry,'role',return_value={'protocols':[proof]}),patch.object(registry,'source',return_value=ref):
            good=registry.preflight({'scope':'attention.rope'},[('a.rotary_emb',shared),('b.rotary_emb',shared)])
            self.assertTrue(good['eligible_for_role_trial'])
            bad=registry.preflight({'scope':'attention.rope'},[('a.rotary_emb',shared),('a.rotary_emb',shared)])
            self.assertIn('unique_boundary',bad['missing'])
            p1.rotary_emb=object()
            bad=registry.preflight({'scope':'attention.rope'},[('a.rotary_emb',shared),('b.rotary_emb',shared)])
            self.assertIn('unique_boundary',bad['missing'])
            other=registry.preflight({'scope':'decoder.logits'},[('a',shared),('b',shared)])
            self.assertIn('unique_boundary',other['missing'])

    def test_sampling_uses_real_lm_head_shard_not_sampler_attributes(self):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from fault_injection.b3.sharding_facts import collect
        sampler=object()
        head=NS(org_vocab_size=19,shard_indices=NS(org_vocab_start_index=10,org_vocab_end_index=20))
        registry=NS(bind=Mock(return_value={'source':'reviewed'}))
        r=NS(rank=5,group=NS(members=(3,5)),runner=NS(sampler=sampler),
             model=NS(lm_head=head),modules={'lm_head':head},component_registry=registry)
        d=dict(sharding='vocabulary',scope='sampler.exponential_noise')
        result=collect(r,d,[('@runner.sampler',sampler)])['sites']['@runner.sampler']
        self.assertEqual((result['start'],result['end']),(10,19))
        self.assertEqual(result['producer_site'],'lm_head')
        self.assertEqual(result['operand_layout'],'gathered_vocabulary_noise')
        registry.bind.assert_called_once_with('decoder.logits',head)
        with self.assertRaisesRegex(ValueError,'SAMPLER_IDENTITY'):collect(r,d,[('@runner.sampler',object())])
