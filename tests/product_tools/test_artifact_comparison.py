import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from artifact_comparison import inventory, compare, CONFIG, QUANT, INDEX, QUANT_INDEX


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
