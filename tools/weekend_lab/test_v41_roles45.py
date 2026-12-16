"""Synthetic checks for distinct source roles and effective configuration drift."""
import unittest
from v41_roles45 import describe, FIELDS


class Sources(unittest.TestCase):
    def setUp(self):
        self.kv=[2,8,14,20]
        self.index=self.kv+[24,28,32,36]
        self.raw=dict(num_hidden_layers=40,kv_source_layer_ids=self.kv,
                      index_source_layer_ids=self.index,num_attention_heads=64,
                      index_n_heads=32,index_head_dim=128,compress_ratios=[0]*2+[2]*18+[1]*20,
                      candidate_source_layer_id=20,candidate_topk_blocks=2048,candidate_block_size=8,
                      index_topk=512,engram_layer_ids=[1,14],sliding_window=128)
        self.assertEqual(set(FIELDS),set(self.raw))
        self.quant={'layers.%s.attn.%s.weight'%(n,part):'W8A8' for part,layers in
                    [('indexer.wq_b',self.index),('indexer.wk',self.kv),('compressor.wkv',self.kv)]
                    for n in layers}

    def test_owners(self):
        proof=describe({},self.raw,self.quant,self.raw)
        self.assertFalse(proof['actual_routing_proven'] or proof['reference_match'] or proof['qualification_granted'])
        roles=proof['projected_roles']
        self.assertEqual(roles[1]['kv'],None)
        self.assertEqual([x['kv'] for x in roles[20:]],[20]*20)
        self.assertEqual([x['index'] for x in roles[20:]],[20]*4+[24]*4+[28]*4+[32]*4+[36]*4)
        self.assertEqual([x['candidate'] for x in roles[20:]],[None]*4+[20]*16)

    def test_evidence_changes_with_configuration(self):
        initial=describe({},self.raw,self.quant,self.raw)
        for field,value in [('index_topk',256),('engram_layer_ids',[1]),('sliding_window',64),
                            ('candidate_source_layer_id',14),('candidate_topk_blocks',512),
                            ('candidate_block_size',16)]:
            updated=dict(self.raw,**{field:value})
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'PARSER_DIVERGENCE'):
                describe({},self.raw,self.quant,updated)
            self.assertNotEqual(initial['role_sha256'],describe({},updated,self.quant,updated)['role_sha256'])

    def test_missing_ownership(self):
        self.quant.pop('layers.28.attn.indexer.wq_b.weight')
        with self.assertRaisesRegex(ValueError,'QUANT_OWNERS'):
            describe({},self.raw,self.quant,self.raw)
        short=dict(self.raw,num_hidden_layers=4)
        with self.assertRaisesRegex(ValueError,'FULL_MODEL_DEPTH'):
            describe({},short,self.quant,short)
