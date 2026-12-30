"""Offline tool tests. Run with the installed product ahead of the checkout."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from fault_injection.b3 import service_catalogue as catalogue, service_model_manifest as model
from fault_injection.b3.bindings import adapters, registry
from tools.model_manifest.draft import draft, review, module_tree
from tools.service_validation import implementation_map, contract_trace

ROOT = Path(__file__).resolve().parents[2]
DYNAMIC = 'W8A8_DYNAMIC'


def write(path, obj):
    path.write_text(json.dumps(obj),encoding='utf8')


def reference(name):
    return json.loads((ROOT/'models'/(name+'.model.json')).read_bytes())


def config(name):
    ref = reference(name)
    i = ref['identity'][0]
    text = dict(ref['projection']['geometry'],model_type=i['text'])
    if name!='v41':
        text.update(num_hidden_layers=4,layer_types=text['layer_types'][:4])
        if name=='q4':
            text.update(num_experts=2,num_experts_per_tok=1)
        else:
            text['layer_rope_theta'] = text['layer_rope_theta'][:4]
    return dict(architectures=[i['architecture']],model_type=i['outer'],dtype='bfloat16',
                vision_config={'hidden_size':1536},text_config=text)


def dynamic(n=4):
    desc = {'vision_tower.layers.0.mlp.fc1.weight':'FLOAT'}
    index = {}
    for i in range(n):
        for layer,parts in [('self_attn','q k v gate o'),('mlp','gate up down')]:
            path = f'language_model.layers.{i}.{layer}.'
            for k in parts.split():
                key = 'gate_up' if layer=='mlp' and k!='down' else k
                desc[path+key+'_proj.weight'] = DYNAMIC
                for field in ('weight','weight_scale','weight_offset'):
                    index['model.'+path+k+'_proj.'+field] = 'shard.safetensors'
    return desc,{'weight_map':index}


class ModelDraft(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.folder = self.work/'model'
        self.folder.mkdir()
        self.config = self.folder/'config.json'
        self.quant = self.folder/'quant_model_description.json'
        self.index = self.folder/'model.safetensors.index.json'

    def valid(self,doc,report):
        self.assertTrue(report['valid'],report['errors'])
        self.assertFalse(report['qualification_granted'] or report['devices_used'])
        self.assertEqual(report['validation'],dict(Selection='ok',validate_roles='ok'))
        self.assertEqual(set(report['roles']),{r.key for r in catalogue.ROLES})
        self.assertEqual(sum(len(r['candidates']) for r in report['roles'].values()),len(registry.REGISTRY))
        self.assertEqual(doc['projection']['metadata_policy'],'audit_only')
        raw = model.encode(doc)
        picked = model.Selection(doc['profile'],'external',report['sha256'],raw)
        self.assertEqual(picked.native_document,doc)
        adapters.validate_roles(doc)
        return picked

    def test_indexed_and_joint_geometry_is_recomputed(self):
        for name,branch in [('q4','separate'),('v41','joint')]:
            with self.subTest(name):
                cfg = config(name)
                write(self.config,cfg)
                doc,r = draft(self.folder,profile='alternative')
                self.assertEqual(adapters.probe(self.valid(doc,r).document).cache,branch)
                self.assertEqual(doc['projection']['metadata'],{'config.json':sha256(self.config.read_bytes()).hexdigest()})
                families = {f['role']:f for f in doc['projection']['families']}
                self.assertTrue(all(f['key_to_shard_sha256'] is None for f in families.values()))
                if name=='q4':
                    self.assertEqual(families['qkv']['layers'],[3])
                    self.assertEqual(families['qkv']['format'],'BF16')
                    self.assertEqual(doc['layer_roles']['roles']['projection']['adapters'],['qsa_bf16'])
                    self.assertEqual(families['experts']['weights'],24)
                    self.assertEqual(doc['layer_roles']['layer_types']['full_attention'],'attention')
                else:
                    self.assertEqual(families['index_query']['layers'],cfg['text_config']['index_source_layer_ids'])
                    self.assertEqual(doc['projection']['sharing']['candidates']['source'],20)
                self.assertTrue(review(model.encode(doc),folder=self.folder)['valid'])

    def test_indexed_checkpoint_companions_and_format(self):
        write(self.config,config('q4'))
        desc,index = {},{}
        for f in reference('q4')['projection']['families']:
            expert = f['role']=='experts'
            for i in (range(4) if expert else [3]):
                for j in range(2 if expert else 1):
                    for k in f['components']:
                        for field in ['weight','weight_scale','weight_offset']+(['scale_bias'] if expert else []):
                            key=f['checkpoint_prefix'].format(layer=i,expert=j)+k+'.'+field
                            desc[key]=f['format']
                            index[key]='part.safetensors'
        write(self.quant,desc)
        write(self.index,dict(weight_map=index))
        doc,r=draft(self.folder)
        self.valid(doc,r)
        self.assertEqual(doc['projection']['indexed_dynamic'],len(index))
        desc[next(k for k in desc if k.endswith('scale_bias'))]='FLOAT'
        write(self.quant,desc)
        self.assertIn('QUANT_FIELD',' '.join(draft(self.folder)[1]['errors']))

    def test_w8a8_packed_paths_missing_v_and_gate(self):
        write(self.config,config('muse15_w8a8'))
        desc,index=dynamic()
        write(self.quant,desc)
        write(self.index,index)
        doc,r=draft(self.folder)
        self.valid(doc,r)
        self.assertEqual([r['evidence'][k] for k in ('physical','logical','index_fields')],[20,32,96])
        self.assertEqual(doc['layer_roles']['layer_types']['full_attention'],'global_nope')
        self.assertTrue(review(model.encode(doc),folder=self.folder)['valid'])
        for key in ('self_attn.v_proj','mlp.gate_up_proj'):
            bad=dict(desc)
            del bad['language_model.layers.0.'+key+'.weight']
            write(self.quant,bad)
            self.assertIn('DYNAMIC_DESCRIPTION',' '.join(draft(self.folder)[1]['errors']))
        write(self.quant,desc)
        for part in ('q','k','v'):
            for field in ('weight','weight_scale','weight_offset'):
                bad=deepcopy(index)
                del bad['weight_map'][f'model.language_model.layers.0.self_attn.{part}_proj.{field}']
                write(self.index,bad)
                self.assertIn('CHECKPOINT_FIELD',' '.join(draft(self.folder)[1]['errors']))

    def test_omitted_metadata_sources_are_independent(self):
        write(self.config,config('muse15_w8a8'))
        desc,index=dynamic()
        for path,obj in [(self.quant,desc),(self.index,index)]:
            write(path,obj)
            doc,r=draft(self.folder)
            self.valid(doc,r)
            self.assertEqual(doc['projection']['families'][0]['format'],DYNAMIC)
            path.unlink()
            info=review(model.encode(doc),folder=self.folder)
            self.assertTrue(info['valid'])
            self.assertEqual(info['metadata_audit'][path.name],'missing')

    def test_duplicate_indices_are_checked_without_inventing_names(self):
        write(self.config,config('muse15_w8a8'))
        desc,index=dynamic()
        write(self.quant,desc)
        alternate=self.folder/'quant_model_weights.safetensors.index.json'
        write(alternate,index)
        doc,r=draft(self.folder)
        self.valid(doc,r)
        self.assertIn(alternate.name,r['evidence']['metadata'])
        self.assertNotIn(self.index.name,doc['projection']['metadata'])
        write(self.index,index)
        doc,r=draft(self.folder)
        self.valid(doc,r)
        self.assertIn(self.index.name,doc['projection']['metadata'])
        index['weight_map'].popitem()
        write(self.index,index)
        with self.assertRaisesRegex(ValueError,'WEIGHT_MAP'):
            draft(self.folder)

    def test_ambiguous_family_requires_reviewed_reference(self):
        cfg=config('muse15_bf16')
        cfg['architectures']=['CustomHybridMoEForCausalLM']
        cfg.pop('vision_config')
        write(self.config,cfg)
        refs=self.work/'refs'
        refs.mkdir()
        first=refs/'one.model.json'
        for f in (first,refs/'two.model.json'):
            write(f,reference('muse15_bf16'))
        _,result=draft(self.folder,references_dir=refs)
        self.assertIn('TODO_REFERENCE_ABI',' '.join(result['errors']))
        doc,r=draft(self.folder,references_dir=first)
        self.valid(doc,r)
        self.assertEqual(doc['identity'][0]['architecture'],cfg['architectures'][0])
        self.assertFalse(r['evidence']['known_identity'])
        self.assertIsNone(doc['layer_roles']['roles']['image_patches'])
        write(first,reference('muse15_w8a8'))
        _,bad=draft(self.folder,references_dir=first)
        self.assertFalse(bad['valid'])

    def test_bf16_metadata_drift_and_identity_guard(self):
        cfg=config('muse15_bf16')
        write(self.config,cfg)
        doc,r=draft(self.folder)
        self.valid(doc,r)
        self.assertIsNone(doc['layer_roles']['roles']['expert_capacity'])
        self.assertEqual(doc['layer_roles']['roles']['projection']['adapters'],['bf16_linear'])
        self.assertEqual(doc['layer_roles']['roles']['matmul_inputs']['path'],'self_attn.o_proj')
        raw=model.encode(doc)
        cfg.update(unrelated=777,max_position_embeddings=8000)
        write(self.config,cfg)
        result=review(raw,folder=self.folder)
        self.assertTrue(result['valid'])
        self.assertEqual(result['metadata_audit'],{'config.json':'diff'})
        cfg['text_config']['num_key_value_heads']=1
        write(self.config,cfg)
        self.assertIn('metadata:GEOMETRY_DRIFT',review(raw,folder=self.folder)['errors'])
        cfg['architectures']=['Unrelated']
        write(self.config,cfg)
        self.assertIn('metadata:MODEL_IDENTITY',review(raw,folder=self.folder)['errors'])
        self.assertEqual(review(raw,expected='0'*64)['validation']['Selection'],'failed')

    def test_hybrid_with_reflected_cpu_tree(self):
        cfg=config('muse15_bf16')
        cfg.update(model_type='demo',architectures=['CustomHybridMoEForCausalLM'])
        cfg['text_config'].update(model_type='demotext',num_experts=8,num_experts_per_tok=2)
        write(self.config,cfg)
        base,r=draft(self.folder)
        self.valid(base,r)
        paths={p.replace('model.layers.','decoder.layers.').replace('lm_head','output.lm_head')
               for role in catalogue.ROLES if role.key!='sampler' for p in adapters.points(base,role)}
        class Tree:
            def named_modules(self,*,remove_duplicate):
                return [(p,self) for p in paths]
        tree=module_tree(Tree())
        doc,info=draft(self.folder,modules=tree)
        self.valid(doc,info)
        self.assertEqual(doc['layer_roles']['root'],'decoder.layers')
        rules=doc['layer_roles']['roles']
        self.assertEqual(rules['expert_routing']['adapters'],['all_gather','all_to_all_v','mc2','fused_mc2'])
        self.assertNotIn('fused_mc2',rules['expert_capacity']['adapters'])
        self.assertEqual(rules['vocabulary']['path'],'output.lm_head')
        self.assertEqual(rules['main_cache']['adapters'],['standard_paged_kv'])
        self.assertEqual(rules['mlp_output']['adapters'],['standard_residual_add'])
        self.assertEqual(info['roles']['expert_capacity']['state'],'review')
        tree.pop('decoder.layers.2.self_attn.qk_norm')
        self.assertIn('norm:MODULE_PATH',review(model.encode(doc),modules=tree)['errors'])
        tree['other.layers.0.self_attn.qkv_proj']='Ambiguous'
        self.assertIn('TODO_DECODER_ROOT',' '.join(draft(self.folder,modules=tree)[1]['errors']))

    def test_bad_roles_and_unsupported_abi_return_all_diagnostics(self):
        doc=reference('q4')
        doc['layer_roles']['roles']['norm']['reader']='made.up'
        doc['layer_roles']['roles']['sampler']['adapters']=['unreviewed']
        result=review(model.encode(doc))
        self.assertEqual(set(result['validation'].values()),{'failed'})
        for role in ('norm','sampler'):
            self.assertEqual(result['roles'][role]['state'],'unresolved')
        cfg=config('muse15_bf16')
        cfg['text_config'].pop('layer_rope_theta')
        write(self.config,cfg)
        doc,r=draft(self.folder)
        self.assertFalse(r['valid'])
        self.assertEqual(len(r['roles']),18)
        self.assertIn('UNKNOWN_PROJECTION_ABI',' '.join(r['errors']))
        self.assertTrue(r['todo'] and r['roles']['projection']['candidates'])
        self.assertEqual(doc['projection']['geometry']['num_hidden_layers'],4)

    def test_read_only_cli_and_duplicate_keys(self):
        self.config.write_bytes(b'{"model_type":"a","model_type":"b"}')
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):
            draft(self.folder)
        write(self.config,config('muse15_bf16'))
        original=self.config.read_bytes()
        target=self.work/'new.model.json'
        base=[sys.executable,'-I','-B','-S','-X','utf8',str(ROOT/'tools/model_manifest'),
              '--site',str(Path(model.__file__).resolve().parents[2])]
        def call(*args,code=0):
            cp=subprocess.run(base+list(args),cwd=self.work,capture_output=True,timeout=60)
            self.assertEqual(cp.returncode,code,cp.stderr[-500:])
            return json.loads(cp.stdout if not cp.stderr or code==0 else cp.stderr)
        cmd=('draft',self.folder,'--output',target,'--profile','example')
        r=call(*cmd)
        raw=target.read_bytes()
        self.assertTrue(call('check',target,'--expected-sha256',r['sha256'],'--metadata',self.folder)['valid'])
        self.assertFalse(call(*cmd,code=2)['valid'])
        refused=call('check',target,'--expected-sha256','0'*64,code=2)
        self.assertEqual(refused['validation']['Selection'],'failed')
        self.assertEqual(len(refused['roles']),18)
        self.assertFalse(call('draft',self.folder,'--output',self.folder/'new.json',code=2)['valid'])
        self.assertEqual(target.read_bytes(),raw)
        self.assertEqual(self.config.read_bytes(),original)
        self.assertEqual(list(self.folder.iterdir()),[self.config])


class Trace(unittest.TestCase):
    def test_complete_mode_set_and_pcp_reader(self):
        plans=implementation_map.locations()
        descriptors=contract_trace.product()
        self.assertEqual(set(plans),{d['mode'] for group in descriptors.values() for d in group.values()})
        for name,group in descriptors.items():
            pcp=group[catalogue.PCP_NAME]
            self.assertEqual(implementation_map.analysis(name,pcp)['entry']['reader'],'pcp.restore_hidden_states')
            with self.assertRaisesRegex(ValueError,'ENTRY_READER'):
                implementation_map.analysis(name,dict(pcp,consumer='npu_hc_post.residual'))
        self.assertIn('PCP.restore',plans['pcp_padding'].shared)
        self.assertIn('SqueezeV1.scale_read',plans['previous_scale'].v41)
        self.assertIn('GatheredForward.gather',plans['expert_overflow'].v41)

    def test_taxonomy_tracks_every_public_row_and_grade(self):
        import re
        from dcatpfi_tools.b3_public_names import sampling_public
        doc=(ROOT/'docs/PRECISION_41_TAXONOMY.md').read_text(encoding='utf8')
        rows=[[x.strip() for x in l.strip('|').split('|')] for l in doc.splitlines()
              if re.match(r'^\| \d+ \|',l)]
        self.assertEqual([int(r[0]) for r in rows],list(range(1,42)))
        self.assertEqual(Counter(r[4] for r in rows),{
            '原机理一致':7,'算子边界等价近似':20,'输出效果代理':5,'核内离线诊断':3,'配置或部署范围外':6})
        self.assertEqual({int(r[0]) for r in rows if r[4]=='输出效果代理'},{22,23,26,28,41})
        self.assertEqual({int(r[0]) for r in rows if r[4]=='核内离线诊断'},{33,34,35})
        self.assertEqual({int(r[0]) for r in rows if r[6]!='—'},catalogue.TOPOLOGY_RUNTIME_ROWS)
        primary=implementation_map.reviewed_attributes()
        descriptors=contract_trace.product()['q4']
        for i,title,batch,label,grade,roles,commands,boundary in rows:
            self.assertEqual(title,catalogue.AUGUST_TITLES[int(i)])
            self.assertEqual(grade,catalogue.fidelity(int(i)))
            self.assertTrue(batch and boundary)
            self.assertEqual(label,primary[int(i)])
            current=[d for name,d in descriptors.items() if d['row']==int(i) and name!=catalogue.PREVIOUS_SEED]
            self.assertEqual(set(re.findall(r'`([^`]+)`',roles)),{d['role'] for d in current})
            expected={d['public'] for d in current}
            if int(i)==24:
                expected={sampling_public(m) for m in ('q4','v41')}
            self.assertEqual(set(re.findall(r'`([^`]+)`',commands)),expected)
        for variant in ('31-A','31-B','31-C'):
            self.assertIn('| '+variant+' |',doc)
        self.assertIn(str(len(registry.REGISTRY))+' 条记录',doc)
        self.assertIn(str(sum(len(r.names) for r in registry.REGISTRY))+' 个候选',doc)
