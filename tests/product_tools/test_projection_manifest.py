"""Structural binding checks without importing either model or using a device."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dcatpfi_tools.service_discovery import projection_start, projection_sites
from fault_injection.b3 import service_projection_binding as binding
from fault_injection.b3 import service_projection_plan as plan
from tools.service_validation.projection_manifest import sharing


def release():
    raw=Path(plan.__file__).with_name(plan.RESOURCE).read_bytes()
    return sha256(raw).hexdigest(),plan.validate(json.loads(raw))


class Scheme:
    def apply(self,*args):
        raise AssertionError("inventory ran the projection")


class Projection(nn.Module):
    def __init__(self,columns=4):
        super().__init__()
        self.quant_method=Scheme()
        self.weight=torch.ones(2,columns,dtype=torch.int8)
        self.weight_scale=torch.ones(columns,dtype=torch.bfloat16)
        self.weight_scale_fp32=self.weight_scale.float()


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant_method=Scheme()
        self.w13_weight=torch.ones(2,2,4,dtype=torch.int8)
        self.w2_weight=torch.ones(2,2,2,dtype=torch.int8)
        self.ascend_expert_map=torch.arange(2)


class Root(nn.Module):
    def named_modules(self,*args,**kwargs):
        raise AssertionError("full model traversal")

    def named_parameters(self,*args,**kwargs):
        raise AssertionError("full parameter traversal")

    def forward(self,*args,**kwargs):
        raise AssertionError("test prompt sent")


def model_fixture(name, fused=False, *, dummy=False):
    digest,doc=release()
    spec=doc["development"]["v41_dummy"] if dummy else doc["models"][name]
    config=NS(**deepcopy(spec["geometry"]))
    root=Root()
    root.language_model=nn.Module()
    model=root.language_model.model=nn.Module()
    layers=model.layers=nn.ModuleList()
    for i in range(config.num_hidden_layers):
        layer=nn.Module()
        layers.append(layer)
        attn=layer.self_attn=nn.Module()
        mlp=layer.mlp=nn.Module()
        mlp.experts=nn.Module()
        mlp.experts.routed_experts=Experts()
        if name=="q4":
            if config.layer_types[i]=="full_attention":
                attn.indexer=nn.Module()
                attn.fuse_indexer_projection=fused
                attn.qkv_proj=Projection(6 if fused else 4)
                if fused:
                    attn.main_qkv_size,attn.index_qk_size=4,2
                else:
                    attn.indexer.index_qk_proj=Projection(2)
        else:
            attn.wq_b=Projection()
            mlp.shared_experts=nn.Module()
            mlp.shared_experts.gate_up_proj=Projection()
            mlp.shared_experts.down_proj=Projection()
            if i in config.index_source_layer_ids:
                attn.indexer=nn.Module()
                attn.indexer.wq_b=Projection()
    runner=NS(model=root,vllm_config=NS(model_config=NS(hf_text_config=config)))
    ident=dict(boot="worker",rank=1,tp=[1,5],ep=[1,5,7,9],profile=name,replica=dict(engine=0))
    return runner,ident,digest,spec


def selected_fixture(selection, folder):
    """Build only the requested local paths. The caller owns the metadata files."""
    doc = selection.document
    spec, paths = doc['projection'], doc['paths']
    identity = doc['identity'][0]
    cls = type(identity['config_class'],(NS,),{}) if identity.get('config_class') else NS
    outer = cls(model_type=identity['outer'], architectures=[identity['architecture']])
    text = cls(**deepcopy(spec['geometry']))
    text.model_type = identity['text']
    if text.model_type == 'qwen4_exp_text':
        text.layer_types = ['indexed_attention' if k=='full_attention' else k for k in text.layer_types]
    root = Root()

    def place(target, path, value):
        *prefix, field = path.split('.')
        for part in prefix:
            if not hasattr(target,part):
                setattr(target,part,nn.Module())
            target = getattr(target,part)
        setattr(target,field,value)
        return target

    layers = nn.ModuleList(nn.Module() for _ in range(text.num_hidden_layers))
    place(root,paths['roots'][0],layers)
    for family in spec['families']:
        role = family['role']
        capability = paths['capabilities'][role]
        for i in family['layers']:
            module = Experts() if capability=='experts' else Projection()
            owner = place(layers[i],paths['suffixes'][role],module)
            if capability=='qkv':
                owner.fuse_indexer_projection = False
    config = NS(hf_config=outer, hf_text_config=text, model=str(folder))
    runner = NS(model=root, vllm_config=NS(model_config=config))
    worker = dict(boot='local',rank=4,tp=[7,4],ep=[7,2,4,1],profile=selection.profile,
                  replica=dict(run='synthetic',engine=1))
    return runner,worker


class ManifestContract(unittest.TestCase):
    def test_contract_types_and_scope(self):
        _,doc=release()
        self.assertEqual(len(doc["contracts"]),10)
        self.assertEqual({x["row"] for x in doc["contracts"]},{2,9,10,11,20,21,31,37})
        self.assertEqual(doc["models"]["q4"]["dynamic_weights"],30760)
        self.assertEqual(doc["models"]["v41"]["dynamic_weights"],46248)
        self.assertEqual(doc["models"]["v41"]["mtp_deferred"],1164)
        for key,value in (("gain",96.0),("gain",95),("version","0")):
            corrupt=deepcopy(doc)
            next(c for c in corrupt["contracts"] if c["row"]==2)[key]=value
            with self.assertRaisesRegex(ValueError,"CONTRACT"):
                plan.validate(corrupt)

    def test_qsa_binding_cannot_change_physical_role_reader_or_topology(self):
        _,doc=release()
        for domain,key,value in (('model','roles',['experts']),('model','closure','single'),
                                 ('framework','consumer','npu_grouped_matmul'),
                                 ('topology','qsa_index','sharded'),('hardware','dtype','int4')):
            with self.subTest(domain=domain,key=key):
                changed=deepcopy(doc)
                changed['models']['q4']['producer_binding'][domain][key]=value
                with self.assertRaisesRegex(ValueError,'PRODUCER_BINDING'):
                    plan.validate(changed)

    def test_joint_reader_has_a_separate_mode_and_operator_declaration(self):
        _,doc=release()
        group=doc['models']['q4']['binding_groups'][0]
        self.assertEqual(group['joint']['modes'],['saturation','requant'])
        for key,bad in [('operator','npu_quant_matmul'),('reader','split'),('modes',['previous'])]:
            with patch.dict(group['joint'],{key:bad}),self.assertRaisesRegex(ValueError,'GROUP_PROFILE'):
                plan.validate(doc)
        del group['joint']
        with self.assertRaisesRegex(ValueError,'GROUP_PROFILE'):
            plan.validate(doc)

    def test_sharing_from_source_ids(self):
        cfg=dict(num_hidden_layers=9,kv_source_layer_ids=[1,3],index_source_layer_ids=[1,3,5,8],
                 candidate_source_layer_id=3,compress_ratios=[0,2,2,1,1,1,1,1,1,0,0],
                 candidate_topk_blocks=6,candidate_block_size=4,index_topk=8)
        result=sharing(cfg)
        self.assertEqual(result["indices"][2]["topk_readers"],[5,6,7])
        self.assertEqual(result["indices"][2]["kv_source"],3)
        self.assertEqual(result["kv"][1]["readers"],[3,4,5,6,7,8])
        self.assertEqual(result["candidates"]["readers"],[5,8])
        for change in (dict(candidate_source_layer_id=4),dict(index_source_layer_ids=[1,5,3,8]),
                       dict(compress_ratios=[0,2,1,1,1,1,1,1,1])):
            with self.assertRaises(ValueError):
                sharing(dict(cfg,**change))

    def test_missing_or_different_identity_document(self):
        with TemporaryDirectory() as folder:
            target=Path(folder)/"config.json"
            target.write_bytes(b"ok")
            record={target.name:sha256(b"ok").hexdigest()}
            binding.artifacts(folder,record)
            target.write_bytes(b"xx")
            with self.assertRaisesRegex(ValueError,"METADATA_DRIFT"):
                binding.artifacts(folder,record)
            target.write_bytes(b"ok")
            (Path(folder)/"model.safetensors.index.json").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError,"METADATA_SET"):
                binding.artifacts(folder,record)


class BindingContract(unittest.TestCase):
    def reviewed_q4(self):
        from fault_injection.b3 import service_model_manifest as manifest
        def local(filename):
            raw = Path(plan.__file__).with_name(filename).read_bytes()
            return sha256(raw).hexdigest(), json.loads(raw)
        with patch.object(plan,'installed',return_value=release()), patch.object(plan,'checked_resource',local):
            return manifest.load_builtin('q4')

    def test_selected_and_formal_views_do_not_exchange_inventories(self):
        selected = self.reviewed_q4()
        runner, identity = selected_fixture(selected,'fixture')
        with patch.object(binding,'artifacts') as metadata, patch.object(binding,'installed',return_value=release()):
            explicit = binding.bind_selected(runner,identity,1,selected)
            legacy = binding.bind(runner,identity,1)
        self.assertEqual(metadata.call_count,2)
        view = explicit.view(runner,identity,1,selection=selected)
        original = legacy.view(runner,identity,1)
        self.assertEqual(view['records'],original['records'])
        self.assertNotEqual(view['binding'],original['binding'])
        self.assertFalse(view['executable'] or view['calls_observed'] or view['qualification_granted'])
        with self.assertRaisesRegex(ValueError,'SELECTION_DRIFT'):
            explicit.view(runner,identity,1)
        with self.assertRaisesRegex(ValueError,'SELECTION_DRIFT'):
            legacy.view(runner,identity,1,selection=selected)
        self.assertTrue(explicit.revoked and legacy.revoked)

    def test_selected_fusion_keeps_alias_closure_and_live_owners(self):
        selected = self.reviewed_q4()
        runner, identity = selected_fixture(selected,'fixture')
        i = selected.document['projection']['families'][0]['layers'][0]
        attn = runner.model.get_submodule(f'language_model.model.layers.{i}.self_attn')
        attn.fuse_indexer_projection = True
        del attn.indexer.index_qk_proj
        attn.main_qkv_size,attn.index_qk_size = 4,2
        attn.qkv_proj = Projection(6)
        with patch.object(binding,'artifacts'):
            explicit = binding.bind_selected(runner,identity,1,selected)
        with self.assertRaisesRegex(ValueError,'PARTIAL_STORAGE'):
            explicit.view(runner,identity,1,selection=selected,layers=[i],module_glob='*.qkv_proj')
        self.assertTrue(explicit.pins['qkv',i].methods[0] is explicit.pins['qsa_index',i].methods[0])
        attn.indexer = nn.Module()
        with self.assertRaisesRegex(ValueError,'QSA_OWNER_CHANGED'):
            explicit.view(runner,identity,1,selection=selected)

    def test_selected_inventory_rejects_wrong_group_and_replaced_layer_axis(self):
        selected = self.reviewed_q4()
        runner, identity = selected_fixture(selected,'fixture')
        layers = runner.model.language_model.model.layers
        layers[1].mlp.experts.routed_experts = layers[0].mlp.experts.routed_experts
        with patch.object(binding,'artifacts'):
            for field,bad in [('rank',True),('tp',[7,7]),('tp',[7]),('ep',[4,4]),('profile','v41')]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    binding.bind_selected(runner,dict(identity,**{field:bad}),1,selected)
            explicit = binding.bind_selected(runner,identity,1,selected)
        aliased = explicit.view(runner,identity,1,selection=selected,layers=[0,1],
                                module_glob='*.mlp.experts.routed_experts')
        self.assertEqual((aliased['referenced'],aliased['modules']),(2,1))
        with self.assertRaisesRegex(ValueError,'PARTIAL_STORAGE'):
            explicit.view(runner,identity,1,selection=selected,layers=[1])
        # The same children do not prove the same loaded container.
        parent = runner.model.language_model.model
        parent.layers = nn.ModuleList(list(parent.layers))
        with self.assertRaisesRegex(ValueError,'SELECTION_DRIFT'):
            explicit.view(runner,identity,1,selection=selected)

    def test_exp_converts_only_declared_full_attention(self):
        runner,ident,digest,spec=model_fixture('q4')
        cfg=runner.vllm_config.model_config
        cfg.hf_config=NS(model_type='qwen4_exp',architectures=['Qwen4MoeForConditionalGeneration'])
        text=cfg.hf_text_config
        text.model_type='qwen4_exp_text'
        expected=spec['geometry']
        original=deepcopy(expected)
        text.layer_types=['indexed_attention' if x=='full_attention' else x for x in text.layer_types]
        with patch.object(binding,'installed',return_value=(digest,release()[1])), \
             patch.object(binding,'artifacts'):
            cfg.model='fixture'
            cache=binding.bind(runner,ident,'a')
            self.assertEqual(cache.view(runner,ident,'a')['referenced'],60)
            self.assertEqual(expected,original)
            text.layer_types[3]='full_attention'
            with self.assertRaisesRegex(ValueError,'GENERATION_DRIFT'):
                cache.view(runner,ident,'a')
            self.assertFalse(cache.pins)
            with self.assertRaisesRegex(ValueError,'CONFIG_MISMATCH layer_types'):
                binding.bind(runner,ident,'b')
            text.layer_types[3]='indexed_attention'
            text.indexer_budget+=1
            with self.assertRaisesRegex(ValueError,'CONFIG_MISMATCH indexer_budget'):
                binding.bind(runner,ident,'b')

    def test_alias_does_not_change_unpatched_or_cross_model_families(self):
        runner,_,_,spec=model_fixture('q4')
        text=runner.vllm_config.model_config.hf_text_config
        text.model_type='qwen4_moe_text'
        self.assertEqual(binding.verify_geometry('q4',spec['geometry'],text),spec['geometry'])
        text.layer_types[3]='indexed_attention'
        with self.assertRaisesRegex(ValueError,'CONFIG_MISMATCH layer_types'):
            binding.verify_geometry('q4',spec['geometry'],text)
        text.model_type='qwen4_exp_text'
        text.layer_types=[('indexed_attention' if x=='full_attention' else x) for x in text.layer_types]
        text.layer_types[2],text.layer_types[3]=text.layer_types[3],text.layer_types[2]
        with self.assertRaisesRegex(ValueError,'CONFIG_MISMATCH layer_types'):
            binding.verify_geometry('q4',spec['geometry'],text)
        _,_,_,v=model_fixture('v41')
        self.assertIs(binding.effective_geometry('v41',v['geometry'],'qwen4_exp_text'),v['geometry'])

    def test_full_set_then_local_filter(self):
        for name,fused,logical,physical in (("q4",False,60,60),("q4",True,60,50),("v41",False,168,168)):
            runner,ident,digest,spec=model_fixture(name,fused)
            def forbidden(*a,**k):
                raise AssertionError("copied a weight")
            with patch.object(torch.Tensor,"cpu",forbidden),patch.object(torch.Tensor,"to",forbidden):
                prepared=binding.BoundInventory(runner,ident,1,digest,spec)
                full=prepared.view(runner,ident,1)
                self.assertEqual((full["declared"],full["referenced"],full["modules"]),
                                 (logical,logical,physical))
                self.assertFalse(full["executable"] or full["calls_observed"] or full["qualification_granted"])
                if name=="q4":
                    target="*.self_attn.qkv_proj"
                    if fused:
                        with self.assertRaisesRegex(ValueError,"PARTIAL_STORAGE"):
                            prepared.view(runner,ident,1,layers=[3],module_glob=target)
                    else:
                        chosen=prepared.view(runner,ident,1,layers=[3],module_glob=target)
                        self.assertEqual(chosen["selected"],1)
                        self.assertNotEqual(chosen["binding"],full["binding"])
                else:
                    x=prepared.view(runner,ident,1,module_glob="*.indexer.wq_b")
                    self.assertEqual([item["layer"] for item in x["records"]],[2,8,14,20,24,28,32,36])
                    self.assertEqual(x["sharing"]["kv"][-1]["readers"],list(range(20,40)))
                    self.assertEqual(x["sharing"]["indices"][3]["topk_readers"],[20,21,22,23])
                self.assertEqual(prepared.view(runner,ident,1),full)
                with self.assertRaises(ValueError):
                    prepared.view(runner,ident,1,layers=[43])

    def test_unverified_roles_are_not_silently_omitted(self):
        runner,ident,digest,spec=model_fixture("q4")
        a=runner.model.language_model.model.layers[3].self_attn
        del a.fuse_indexer_projection
        cache=binding.BoundInventory(runner,ident,1,digest,spec)
        report=cache.view(runner,ident,1)
        self.assertEqual(report["referenced"],58)
        self.assertEqual(sum("FUSION_UNKNOWN" in x["reason"] for x in report["records"]),2)

    def test_mutations_revoke_binding(self):
        for case in ("boot","dp","epoch","method","weights","scale","version","topk","map","alias","source","type"):
            runner,ident,digest,spec=model_fixture("v41")
            cache=binding.BoundInventory(runner,ident,1,digest,spec)
            decoder=runner.model.language_model.model.layers[24]
            target=decoder.self_attn.indexer.wq_b
            if case=="boot":ident["boot"]="other"
            if case=="dp":ident["replica"]["engine"]=1
            if case=="method":target.quant_method.apply=lambda:None
            if case=="weights":target.weight=target.weight.clone()
            if case=="scale":target.weight_scale_fp32=target.weight_scale_fp32.clone()
            if case=="version":target.weight.fill_(7)
            if case=="map":decoder.mlp.experts.routed_experts.ascend_expert_map.add_(1)
            if case=="source":runner.vllm_config.model_config.model='other'
            if case=="type":runner.vllm_config.model_config.hf_text_config.index_topk=512.0
            if case=="alias":target.weight=decoder.self_attn.wq_b.weight
            if case=="topk":runner.vllm_config.model_config.hf_text_config.index_topk+=1
            with self.assertRaises(ValueError,msg=case):
                cache.view(runner,ident,2 if case=="epoch" else 1)
            with self.assertRaisesRegex(ValueError,"REVOKED"):
                cache.view(runner,ident,1)
            self.assertFalse(cache.pins)

    def test_distinct_views_share_physical_closure(self):
        runner,ident,digest,spec=model_fixture("q4")
        layers=runner.model.language_model.model.layers
        backing=torch.ones(4,4,dtype=torch.int8)
        layers[3].self_attn.qkv_proj.weight=backing[:2]
        layers[7].self_attn.qkv_proj.weight=backing[2:]
        cache=binding.BoundInventory(runner,ident,1,digest,spec)
        with self.assertRaisesRegex(ValueError,"PARTIAL_STORAGE"):
            cache.view(runner,ident,1,layers=[7])
        both=cache.view(runner,ident,1,layers=[3,7],module_glob="*.qkv_proj")
        self.assertEqual(both["selected"],2)
        self.assertEqual(both["records"][0]["aliases"],[("qkv",7)])
        with self.assertRaisesRegex(ValueError,"GENERATION_DRIFT"):
            cache.view(runner,ident,True)

    def test_rank_local_witness_and_unversioned_values(self):
        with torch.inference_mode():
            runner,ident,digest,spec=model_fixture("v41")
            peer=dict(ident,rank=5,boot="peer")
            p=binding.BoundInventory(runner,ident,1,digest,spec)
            q=binding.BoundInventory(runner,peer,1,digest,spec)
            a,b=p.view(runner,ident,1),q.view(runner,peer,1)
            self.assertEqual(a["selection"],b["selection"])
            self.assertNotEqual(a["binding"],b["binding"])
            self.assertTrue(all(x["unversioned"] for x in a["records"]))
            # No version counter exists. A load event must revoke these pins
            # even if the backing allocation has not changed.
            with self.assertRaisesRegex(ValueError,"GENERATION_DRIFT"):
                p.view(runner,ident,2)
            self.assertFalse(p.pins)

    def test_discovery_reuses_cache(self):
        runner,ident,digest,spec=model_fixture("q4")
        worker=NS(model_runner=runner,_dcat_service_identity=ident)
        cache=binding.BoundInventory(runner,ident,ident["boot"],digest,spec)
        names=[x["name"] for x in plan.contract_rows()]
        with patch.object(binding,"bind",return_value=cache) as setup:
            projection_start(worker,ident)
            projection_start(worker,ident)
            row=dict(sites={})
            projection_sites(worker,names,row)
            self.assertEqual(set(row["sites"]),set(names))
            self.assertTrue(all("permit" not in r and not r["candidate_only"] for r in row["sites"].values()))
            self.assertEqual(row["projection_inventory"]["referenced"],60)
            self.assertEqual(setup.call_count,1)
