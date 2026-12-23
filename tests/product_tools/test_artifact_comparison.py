import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from artifact_comparison import inventory, compare, projection_delta, change_receipt, CONFIG, QUANT, INDEX, QUANT_INDEX


class TestArtifacts(unittest.TestCase):
    def setUp(self):
        parent = TemporaryDirectory()
        self.addCleanup(parent.cleanup)
        self.root=Path(parent.name)
        self.quant={'layers.2.attn.indexer.wq_b.weight':'W8A8_DYNAMIC',
                    'layers.3.ffn.experts.0.w1.weight':'W4A8_DYNAMIC', 'other':{'k':2}}
        self.write(CONFIG,dict(text_config=dict(num_hidden_layers=40,index_topk=512)))
        self.write(QUANT,self.quant)
        self.old=inventory(self.root)

    def write(self,name,record):
        (self.root/name).write_text(json.dumps(record), encoding='utf8')

    def test_missing_and_same_never_prove_weights(self):
        pending=compare(self.old)
        self.assertEqual(pending['status'],'TARGET_PENDING')
        self.write(QUANT,dict(reversed(list(self.quant.items()))))
        other=inventory(self.root)
        r=compare(self.old,other)
        self.assertNotEqual(r['target']['raw_sha256'],r['reference']['raw_sha256'])
        self.assertTrue(r['differences']['quant']['equal'])
        self.assertIsNone(r['differences']['weight_map'])
        self.assertFalse(r['weight_equality_proven'] or r['actual_routing_proven'])

    def test_changed_and_missing_key(self):
        q=self.quant
        q.pop('layers.2.attn.indexer.wq_b.weight')
        q['new']='FLOAT'
        q['layers.3.ffn.experts.0.w1.weight']='W8A8_DYNAMIC'
        self.write(QUANT,q)
        self.write(CONFIG,dict(text_config=dict(num_hidden_layers=40,index_topk=256)))
        d=compare(self.old,inventory(self.root))['differences']
        self.assertEqual([d['quant'][k]['count'] for k in ('added','removed','changed')],[1,1,1])
        self.assertEqual(d['text']['changed']['first'],['index_topk'])

    def test_shards_and_bound_facts(self):
        def proof(key,source):
            self.write(INDEX,dict(weight_map={'layer':key}))
            facts=dict(metadata=inventory(self.root)[0]['raw_sha256'],
                       effective_config=dict(first=source),patches='installed-sha')
            self.write('proof',facts)
            return inventory(self.root,self.root/'proof')
        old=proof('shardA',2)
        new=proof('shardB',1)
        report=compare(old,new)
        self.assertFalse(report['differences']['weight_map']['equal'])
        self.assertEqual(report['differences']['effective_config']['changed']['first'],['first'])
        self.assertEqual(report['facts']['readers'],'pending')
        self.assertEqual(report['facts']['patches'],'same_reported_value')
        self.write(CONFIG,{'num_hidden_layers':4})
        with self.assertRaisesRegex(ValueError,'METADATA_MISMATCH'):
            inventory(self.root,self.root/'proof')

    def test_per_key_precedence_and_conflicts(self):
        keys=['layers.1.engram.embed.weight','layers.14.engram.embed.weight']
        self.write(CONFIG,dict(engram_layer_ids=[1,14,16]))
        self.assertEqual(inventory(self.root)[0]['index_audit']['status'],'no_index')
        self.write('unrecognized.index.json',{'weight_map':{'unknown':'ignore'}})
        self.assertEqual(inventory(self.root)[0]['index_audit']['status'],'unknown_index')
        self.write(QUANT_INDEX,dict(weight_map={keys[0]:'a'}))
        report=inventory(self.root)[0]
        self.assertEqual(report['weight_index']['keys'],1)
        self.assertFalse(report['index_audit']['engram'][keys[1]]['found'])
        self.write(INDEX,dict(weight_map=dict(zip(keys,('a','b')))))
        report=inventory(self.root)[0]
        audit=report['index_audit']
        self.assertEqual([audit['engram'][k]['index'] for k in keys],[QUANT_INDEX,INDEX])
        self.assertEqual(audit['indices'][INDEX]['overlap'],1)
        self.assertEqual(report['weight_index']['keys'],2)
        self.assertFalse(audit['shards_read'])
        self.write('facts',dict(metadata=report['raw_sha256']))
        self.write(INDEX,dict(weight_map={keys[1]:'d'}))
        with self.assertRaisesRegex(ValueError,'FACTS_INDEX'):
            inventory(self.root,self.root/'facts')
        self.write(INDEX,dict(weight_map={keys[0]:'b'}))
        with self.assertRaisesRegex(ValueError,'CONFLICTING_WEIGHT_MAP'):
            inventory(self.root)

    def test_file_listing_is_not_a_loaded_shard(self):
        self.write(QUANT_INDEX,dict(weight_map={'key':'one.safetensors'}))
        files=[dict(Name=name,Size=(self.root/name).stat().st_size) for name in (CONFIG,QUANT,QUANT_INDEX)]
        listing=self.root/'manifest.json'
        self.write(listing.name,dict(files=files))
        out=inventory(self.root,manifest=listing)[0]['index_audit']
        self.assertEqual(out['missing_shards'],['one.safetensors'])
        self.assertIsNone(out['listed_shard_bytes'])
        files.append(dict(Name='one.safetensors',Size=128))
        self.write(listing.name,dict(files=files))
        out=inventory(self.root,manifest=listing)[0]['index_audit']
        self.assertEqual(out['listed_shard_bytes'],128)
        self.assertFalse(out['shards_read'])
        self.write(listing.name,dict(files=files+files))
        with self.assertRaisesRegex(ValueError,'MANIFEST_FILE'):
            inventory(self.root,manifest=listing)

    def test_duplicate_and_nonfinite_keys_rejected(self):
        for s in ['{"w":1,"w":2}','{"w":NaN}']:
            (self.root/QUANT).write_text(s, encoding='utf8')
            with self.assertRaises(ValueError):inventory(self.root)

    def projection(self):
        self.write(INDEX,dict(weight_map={k:'shard-0' for k in self.quant}))
        ref=inventory(self.root)
        spec=dict(model='v41',scope='reference',geometry={'num_hidden_layers':40,'index_topk':512},
                  metadata=ref[0]['raw_sha256'], families=[
            dict(role='index_query',layers=[2],experts=1,components=['wq_b'],
                 checkpoint_prefix='layers.{layer}.attn.indexer.'),
            dict(role='experts',layers=[3],experts=1,components=['w1'],
                 checkpoint_prefix='layers.{layer}.ffn.experts.{expert}.')])
        return ref,dict(projection=spec,identity=[])

    def test_draft_cache_and_main_changes_are_disjoint(self):
        ref,spec=self.projection()
        key='layers.3.ffn.experts.0.w1.weight'
        self.quant.update({key:'W8A8_DYNAMIC','mtp.head.weight':'W4A8_DYNAMIC',
                           'layers.2.attn.k_cache.scale':'INT8_SYM',
                           'layers.2.attn.indexer.wq_b.weight_scale':'W8A8_DYNAMIC'})
        self.write(QUANT,self.quant)
        self.write(INDEX,dict(weight_map={k:('shard-1' if k==key else 'shard-0') for k in self.quant}))
        result=projection_delta(ref,inventory(self.root),spec)
        roles=result['families']
        self.assertEqual(roles['mtp']['target_weights'],{'W4A8_DYNAMIC':1})
        self.assertEqual(roles['other']['quant']['difference']['added']['first'],['layers.2.attn.k_cache.scale'])
        self.assertEqual(roles['index_query']['quant']['difference']['added']['count'],1)
        self.assertEqual(roles['experts']['target_weights'],{'W8A8_DYNAMIC':1})
        for field in ('quant','weight_map'):
            self.assertEqual(roles['experts'][field]['difference']['changed']['first'],[key])
        self.assertFalse(result['executable'] or result['cache_quantization_verified'])
        self.assertIsNone(result['draft_enabled'])

    def test_unchanged_counts_do_not_hide_reordering_or_identity_drift(self):
        self.write(CONFIG,dict(text_config=dict(num_hidden_layers=40,layer_types=['rope','nope'])))
        ref,spec=self.projection()
        spec['projection']['geometry']['layer_types']=['rope','nope']
        self.write(CONFIG,dict(text_config=dict(num_hidden_layers=40,layer_types=['nope','rope'])))
        cur=inventory(self.root)
        self.assertIn('layer_types',projection_delta(ref,cur,spec)['geometry']['changed']['first'])
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):
            projection_delta(cur,ref,spec)
        self.assertIsNone(projection_delta(ref,self.old,spec)['families']['experts']['weight_map']['difference'])
        self.write(QUANT,{'other.weight':'FLOAT'})
        (self.root/INDEX).unlink()
        self.assertEqual(projection_delta(ref,inventory(self.root),spec)['families']['experts']['target_weights'],{})
        spec['projection']['families'].append(spec['projection']['families'][0])
        with self.assertRaisesRegex(ValueError,'REFERENCE_OVERLAP'):
            projection_delta(ref,cur,spec)

    def test_changes_join_reference_keys_and_validate_totals(self):
        ref,spec=self.projection()
        meta=ref[0]['raw_sha256']
        old=dict(shards=1,files=meta)
        new=dict(shards=1,files={**meta,QUANT:'f'*64})
        files={k:dict(sha256=v,source='download',bytes=3) for k,v in new['files'].items()}
        files['w.safetensors']=dict(bytes=6,source='shared_inode:shard-0')
        row=dict(pattern='layers.N.ffn.experts.N.w1.weight',before='W4A8_DYNAMIC',
                 after='W8A8_DYNAMIC',count=1)
        report=dict(old=old,new=new,revision='r',files=files,verified_count=4,text_config_equal=True,
                    model_bytes=15,reused_bytes=6,header_index_match=True,dtypes=dict(I8=2),tensors=2,
                    changed=[row])
        result=change_receipt(ref,spec,report)
        self.assertEqual(result['changes']['experts']['formats'],{'W8A8_DYNAMIC':1})
        self.assertEqual(result['shared_shards'],['w.safetensors'])
        self.assertFalse(result['target_keys_independently_checked'] or result['qualification_granted'])
        bad_shard={**files,'w.safetensors':dict(bytes=6,source='shared_inode:missing')}
        for changes,reason in [
                (dict(files=bad_shard),'SHARD'), (dict(changed=[dict(row,count=True)]),'PATTERN'),
                (dict(reused_bytes=0),'TOTALS'),(dict(verified_count=3),'TOTALS'),
                (dict(text_config_equal=False),'IDENTITY'),(dict(old=new),'IDENTITY'),
                (dict(changed=[row,row]),'KEY'),(dict(changed=[dict(row,before='FLOAT')]),'KEY'),
                (dict(changed=[dict(row,count=2)]),'PATTERN'),
                (dict(changed=[dict(row,pattern='layers.N.bad.weight')]),'PATTERN')]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError,'CHANGE_RECEIPT_'+reason):
                change_receipt(ref,spec,dict(report,**changes))

    def test_q4_changed_positions_follow_layer_axis(self):
        new = ['0.linear_attn.in_proj_z','1.self_attn.o_proj','0.mlp.shared_expert.gate_proj',
               '1.mlp.shared_expert.up_proj','0.mlp.shared_expert.down_proj']
        keys=['model.language_model.layers.'+k+'.weight' for k in new]
        self.quant.update(dict.fromkeys(keys,'FLOAT'))
        self.write(QUANT,self.quant)
        ref,spec=self.projection()
        spec['projection']['model']='q4'
        spec['projection']['geometry']['layer_types']=['linear_attention','full_attention']
        self.quant.update(dict.fromkeys(keys,'W8A8_DYNAMIC'))
        extra='model.language_model.layers.0.self_attn.o_proj.weight'
        self.write(QUANT,{**self.quant,extra:'W8A8_DYNAMIC'})
        result=projection_delta(ref,inventory(self.root),spec)['families']
        for role,n in [('shared_gate_up',2),('shared_down',1),('gdn_input',1),('attention_output',1)]:
            self.assertFalse(result[role]['in_reference_plan'])
            self.assertEqual(result[role]['quant']['difference']['changed']['count'],n)
        self.assertEqual(result['other']['quant']['difference']['added']['first'],[extra])
