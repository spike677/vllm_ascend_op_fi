"""Installed plan, full decoder axis and four logical Workers. No device claim."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_layer_roles as roles
from fault_injection.b3 import service_projection_plan as targets
from dcatpfi_tools.service_socket import MAX_RESPONSE
import test_cache_execution as cache_io
import test_cache_replica as cache
import test_text_execution as text_io
import test_text_replica as text
import test_roles_execution as roles_io
import test_local_roles as local


class LayerAxis(unittest.TestCase):
    def setUp(self):
        reference=roles.reference
        if Path(targets.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            raw=Path(targets.__file__).with_name(targets.RESOURCE).read_bytes()
            self.enterContext(patch.object(targets,'installed',return_value=(
                sha256(raw).hexdigest(),json.loads(raw))))
        self.reference=reference
        _,cfg=reference('q4','qwen4_exp_text')
        self.kinds=cfg['layer_types']
        self.assertEqual(len(self.kinds),40)
        self.attention=[i for i,k in enumerate(self.kinds) if k=='indexed_attention']
        self.assertEqual(len(self.attention),10)

    def test_ordered_reference_and_swapped_layers(self):
        c=text.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        cache.install(self,c)
        self.enterContext(patch.object(roles,'reference',self.reference))
        wrong=list(self.kinds)
        wrong[0],wrong[3]=wrong[3],wrong[0]
        self.assertNotEqual(wrong,self.kinds)
        cache.many(self,c,wrong)
        name=cache.cache.ADDRESS_NAME
        candidates=[]
        for r,x,inv in zip(c.runners,c.ids,c.inv,strict=True):
            # Both roles can be discovered despite identical counts and different order.
            with patch.dict(sys.modules,r.loaded):
                row=inv.discovery([name])[name]
                self.assertTrue(row['candidate_only'])
                self.assertEqual(row['reason'],'LAYER_AXIS_UNVERIFIED')
                self.assertEqual(row['dispatch']['geometry']['different'],['layer_types'])
                self.assertEqual(len(row['dispatch']['paths']),10)
                candidates.append(row)
                with self.assertRaisesRegex(ValueError,'LAYER_AXIS_UNVERIFIED'):
                    inv.resolve(name,c.boots)
        with self.assertRaisesRegex(ValueError,'LAYER_AXIS_UNVERIFIED'):
            cache.cache.verify_sites(candidates,c.owners,c.ids,name)
        self.assertEqual(roles.axis_review('q4','qwen4_exp_text',self.kinds)['status'],'matched')

    def _run(self,entry,check):
        io=entry()
        self.addCleanup(io.doCleanups)
        io.setUp()
        io.test_entries()
        for row in io.view['sites']:
            for name in io.names:
                record=row['sites'][name]
                self.assertEqual(record['dispatch']['geometry']['status'],'matched')
                self.assertEqual(record['dispatch']['axis'],self.kinds)
                self.assertEqual(len(record['dispatch']['paths']),check(name))
        # Keep the real control envelope limit, including full group cleanup.
        for label,doc in io.files.items():
            if isinstance(doc,dict) and 'exit_code' in doc:
                self.assertLess(len(json.dumps(doc).encode())+1,MAX_RESPONSE,label)

    def test_shared_and_mlp_programs_on_all_decoder_layers(self):
        outer=self
        class Full(roles_io.Entry):
            def configure(self,c):
                self.enterContext(patch.object(roles,'reference',outer.reference))
                local.install(self,c,outer.kinds)
                for r in c.runners:
                    r.padded=True
                return local.roles.GATE_NAME,local.roles.MLP_NAME
        self._run(Full,lambda name:len(self.kinds))

    def test_full_cache_programs(self):
        outer=self
        class Full(cache_io.Entry):
            def configure(self,c):
                names=super().configure(c)
                self.enterContext(patch.object(roles,'reference',outer.reference))
                cache.many(self,c,outer.kinds)
                cache.hybrid(self,c)
                return names
        self._run(Full,lambda name:30 if name==cache.cache.ALIAS_NAME else 10)

    def _text_inventory(self,c,kinds):
        for i,(r,x) in enumerate(zip(c.runners,c.ids,strict=True)):
            layers=r.model.language_model.model.layers
            while len(layers)<len(kinds):
                layers.append(text.nn.Module())
            cfg=r.vllm_config.model_config.hf_text_config
            cfg.num_hidden_layers=len(kinds)
            cfg.layer_types=list(kinds)
            r.calls=[]
            for j,kind in enumerate(kinds):
                if kind!='indexed_attention':
                    continue
                if not hasattr(layers[j],'self_attn'):
                    layers[j].self_attn=text.Owner(len(x['tp']))
                    layers[j].self_attn.rotary_emb=r.owner.rotary_emb
                r.calls.append(layers[j].self_attn)
            x['runtime']=text.adapter.deployment(r)
            c.inv[i]=text.adapter.Inventory(r,x)
            self.assertFalse(c.inv[i].errors)

    def test_text_refuses_same_count_with_swapped_layers(self):
        c=text.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.enterContext(patch.object(roles,'reference',self.reference))
        wrong=list(self.kinds)
        wrong[0],wrong[3]=wrong[3],wrong[0]
        self._text_inventory(c,wrong)
        name=next(n for n,x in text.adapter.TEXT_CONTRACTS.items() if x.role==text.adapter.NORM)
        for inv in c.inv:
            row=inv.discovery([name])[name]
            self.assertTrue(row['candidate_only'])
            self.assertEqual(row['reason'],'LAYER_AXIS_UNVERIFIED')
            self.assertEqual(len(row['dispatch']['paths']),10)
            with self.assertRaisesRegex(ValueError,'LAYER_AXIS_UNVERIFIED'):
                inv.resolve(name,c.boots)

    def test_full_text_programs(self):
        outer=self
        class Full(text_io.Entry):
            def configure(self,c):
                self.enterContext(patch.object(roles,'reference',outer.reference))
                outer._text_inventory(c,outer.kinds)
                return super().configure(c)
        self._run(Full,lambda name:10)
