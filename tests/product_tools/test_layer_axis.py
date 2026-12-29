"""Installed plan, full decoder axis and four logical Workers. No device claim."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_layer_roles as roles
from fault_injection.b3 import service_projection_plan as targets
from fault_injection.b3 import service_catalogue as catalogue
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

    def _declaration(self):
        if Path(roles.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            raw=Path(roles.__file__).with_name('layer_roles.json').read_bytes()
            self.enterContext(patch.object(roles,'rules',return_value=(
                sha256(raw).hexdigest(),json.loads(raw)['models'])))
        return deepcopy(roles.rules()[1]['q4'])

    def _explicit_only(self):
        self.enterContext(patch.object(roles,'rules',side_effect=AssertionError('reloaded roles')))
        self.enterContext(patch.object(roles,'reference',side_effect=AssertionError('reloaded geometry')))

    def test_single_model_matches_installed_axis_and_roles(self):
        cfg=self._declaration()
        ref=self.reference('q4','qwen4_exp_text')
        expected=roles.axis_review('q4','qwen4_exp_text',self.kinds)
        known=(catalogue.NORM,catalogue.ROTARY,catalogue.MAIN_CACHE,catalogue.ALIAS,
               catalogue.DESTINATION,catalogue.KEY_MASS,catalogue.TP_SUM,catalogue.GATE,
               catalogue.MLP,catalogue.OVERFLOW,catalogue.ROUTING)
        baseline={role:roles.paths('q4',role,self.kinds) for role in known}
        self.assertEqual(set(cfg['roles']),{r.key for r in baseline})
        with self.assertRaisesRegex(ValueError,'LAYER_MODEL'):
            roles.paths('v41',catalogue.NORM,self.kinds)
        self._explicit_only()
        self.assertEqual(roles.axis_review('q4','qwen4_exp_text',self.kinds,reference_data=ref),expected)
        for role,sites in baseline.items():
            self.assertEqual(roles.paths('q4',role,self.kinds,layer_roles=cfg),sites)
            family=cfg['roles'][role.key]['family']
            self.assertEqual(len(sites),{'attention':10,'linear':30,'decoder':40}[family])
        wrong=list(self.kinds)
        wrong[0],wrong[3]=wrong[3],wrong[0]
        review=roles.axis_review('q4','qwen4_exp_text',wrong,reference_data=ref)
        self.assertEqual(review['different'],['layer_types'])
        self.assertEqual(review['status'],'unverified')
        with self.assertRaisesRegex(ValueError,'LAYER_AXIS_UNVERIFIED'):
            roles.reviewed(dict(axis=wrong,geometry=review),'q4','qwen4_exp_text',reference_data=ref)

    def test_explicit_root_axis_and_per_site_round_trip(self):
        cfg=self._declaration()
        self._explicit_only()
        cfg['root']='decoder.blocks'
        runner=text.Runner(2,0)
        runner.model.decoder=text.nn.Module()
        blocks=runner.model.decoder.blocks=text.nn.ModuleList(text.nn.Module() for _ in range(5))
        actual=runner.vllm_config.model_config.hf_text_config
        actual.num_hidden_layers=len(blocks)
        actual.layer_types=['linear_attention','indexed_attention','qwen_sparse_attention',
                            'linear_attention','linear_attention']
        layers,axis=roles.text_axis(runner,'q4',layer_roles=cfg)
        self.assertIs(layers,blocks)
        ref=('e'*64,dict(num_hidden_layers=5,layer_types=list(actual.layer_types)))
        geometry=roles.axis_review('q4',actual.model_type,axis,reference_data=ref)
        self.assertEqual(geometry,dict(plan=ref[0],different=[],status='matched'))
        for role,indices in ((catalogue.NORM,[1,2]),(catalogue.ALIAS,[0,3,4]),(catalogue.MLP,range(5))):
            suffix=cfg['roles'][role.key]['path']
            sites=roles.paths('q4',role,axis,layer_roles=cfg)
            self.assertEqual(sites,tuple(f'decoder.blocks.{i}.{suffix}' for i in indices))
            rows=[dict(role=role.key,site=p,method='reader',dispatch=dict(layer=i),
                       operands=dict(slot=i),replica=dict(slot=i),ownership=dict(owner=i))
                  for i,p in zip(indices,sites,strict=True)]
            packed=roles.pack_points(rows,axis,geometry,model='q4',layer_roles=cfg)
            self.assertEqual(packed['site'],'decoder.blocks.*.'+suffix)
            def unpack(record):
                return roles.unpack_points(record,role,actual.model_type,model='q4',
                                           layer_roles=cfg,reference_data=ref)
            self.assertEqual(unpack(packed),rows)
            with self.assertRaisesRegex(ValueError,'LAYER_SCOPE'):
                unpack(dict(packed,role='other'))
            with self.assertRaisesRegex(ValueError,'LAYER_SCOPE'):
                roles.pack_points([*rows[:-1],dict(rows[-1],role='other')],axis,geometry,layer_roles=cfg)
            for field,value in (('manifest','stale'),('paths',list(sites[:-1])),('paths',list(reversed(sites)))):
                with self.assertRaisesRegex(ValueError,'LAYER_SCOPE'):
                    unpack(dict(packed,dispatch=dict(packed['dispatch'],**{field:value})))
        actual.num_hidden_layers+=1
        with self.assertRaisesRegex(ValueError,'LAYER_COUNT'):
            roles.text_axis(runner,'q4',layer_roles=cfg)

    def test_partial_or_unsafe_rule_never_falls_back(self):
        cfg=self._declaration()
        self._explicit_only()
        def expand(entry):
            return roles.paths('q4',catalogue.NORM,self.kinds,layer_roles=entry)
        with self.assertRaisesRegex(ValueError,'LAYER_ROOT'):
            expand(dict(cfg,root='decoder..blocks'))
        with self.assertRaisesRegex(ValueError,'LAYER_ROLE'):
            expand(dict(cfg,roles={}))
        with self.assertRaisesRegex(ValueError,'LAYER_PATH'):
            roles.display('q4',[cfg['root']+'.0.self_attn',cfg['root']+'.1.mlp'],layer_roles=cfg)
        rule=cfg['roles']['norm']
        for bad in (None,'','..q_norm','../q_norm','__class__.q_norm','self_attn.*'):
            with self.assertRaisesRegex(ValueError,'LAYER_PATH'):
                expand(dict(cfg,roles=dict(norm=dict(rule,path=bad))))
        del rule['path']
        with self.assertRaisesRegex(ValueError,'LAYER_PATH'):
            expand(cfg)
        rule.update(path='self_attn.q_norm',reader='dsa_v41_forward')
        with self.assertRaisesRegex(ValueError,'LAYER_READER'):
            expand(cfg)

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
