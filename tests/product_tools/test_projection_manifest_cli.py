"""Offline checks for the legacy compiler and single-model inventory commands."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_projection_plan as plan
from tools.service_validation import projection_manifest as cli


def command(*argv):
    output = StringIO()
    with redirect_stdout(output):
        cli.main(list(map(str, argv)))
    return output.getvalue().strip()


class LegacyCompiler(unittest.TestCase):
    def test_original_arguments_and_output_bytes(self):
        sample = {'version':1, 'models':{'v41':{}, 'q4':{}}, 'note':'测试'}
        with TemporaryDirectory() as folder, patch.object(cli, 'generate', return_value=sample) as build:
            target = Path(folder)/'plans.json'
            result = command('--output',target,'--v41','v','--q4','q','--development-dummy','dev')
            build.assert_called_once_with(Path('q'),Path('v'),development_dummy=Path('dev'))
            expected = (json.dumps(sample,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()
            self.assertEqual(target.read_bytes(),expected)
            self.assertEqual(result,sha256(expected).hexdigest())


def resource(filename):
    if filename not in (plan.RESOURCE,'layer_roles.json'):
        raise AssertionError(filename)
    raw = Path(plan.__file__).with_name(filename).read_bytes()
    return sha256(raw).hexdigest(),json.loads(raw)


class SingleModel(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = Path(folder.name)/'profile.json'
        # Only substitute the two package resource reads in source-tree tests.
        plan.installed.cache_clear()
        self.addCleanup(plan.installed.cache_clear)
        reader = patch.object(plan,'checked_resource',side_effect=resource)
        reader.start()
        self.addCleanup(reader.stop)

    def test_installed_export_and_external_read_use_the_same_profile(self):
        from fault_injection.b3 import service_model_manifest as model
        for profile in ('q4','v41'):
            with self.subTest(profile=profile):
                expected = model.encode(model.builtin(profile))
                approved = sha256(expected).hexdigest()
                target = self.target.with_name(profile+'.json')
                for _ in range(2):
                    self.assertEqual(command('export-model','--profile',profile,'--output',target),approved)
                self.assertEqual(target.read_bytes(),expected)
                report = command('check-model','--profile',profile,'--input',target,
                                 '--expected-sha256',approved)
                self.assertEqual(json.loads(report),dict(profile=profile,sha256=approved,
                                 release=dict(profile=profile,source='external',digest=approved,
                                              effective=approved,revision=1,api=model.API,executable=False),
                                 devices_used=False,qualification_granted=False))
                self.assertEqual(target.read_bytes(),expected)

    def test_external_revision_is_read_from_the_approved_bytes(self):
        from fault_injection.b3 import service_model_manifest as model
        doc = dict(model.builtin('q4'),revision=2)
        reviewed = json.dumps(doc,ensure_ascii=False,indent=2).encode('utf-8')
        digest = sha256(reviewed).hexdigest()
        self.target.write_bytes(reviewed)
        result = command('check-model','--profile','q4','--input',self.target,'--expected-sha256',digest)
        release = json.loads(result)['release']
        self.assertEqual((release['digest'],release['effective'],release['revision']),
                         (digest,sha256(model.encode(doc)).hexdigest(),2))
        self.assertFalse(release['executable'])

    def test_digest_alone_cannot_change_the_profile_or_release_a_write(self):
        from fault_injection.b3 import service_model_manifest as model
        doc = model.builtin('q4')
        other = model.builtin('v41')
        for key,value in (('identity',other['identity']), ('projection',other['projection']),
                          ('profile','v41'),('readers',{}),('access','write')):
            with self.subTest(key=key):
                reviewed = model.encode(dict(doc,**{key:value}))
                digest = sha256(reviewed).hexdigest()
                self.target.write_bytes(reviewed)
                with self.assertRaises(ValueError):
                    command('check-model','--profile','q4','--input',self.target,'--expected-sha256',digest)

    def test_single_profile_rechecks_geometry_and_readers_from_metadata(self):
        from fault_injection.b3 import service_model_manifest as model
        doc=model.builtin('q4')
        payload=model.encode(doc)
        self.target.write_bytes(payload)
        folder=self.target.parent
        args=['check-model','--profile','q4','--input',self.target,
              '--expected-sha256',sha256(payload).hexdigest(),'--metadata',folder]
        spec=doc['projection']
        with patch.object(cli,'compile_model',return_value=dict(spec)) as build:
            self.assertEqual(json.loads(command(*args))['metadata'],spec['metadata'])
            build.assert_called_once_with('q4',folder)
        changed=dict(spec,geometry=dict(spec['geometry'],num_hidden_layers=1))
        with patch.object(cli,'compile_model',return_value=changed):
            with self.assertRaisesRegex(ValueError,'MODEL_METADATA_DRIFT'):
                command(*args)

    def test_wheel_and_selected_model_have_independent_identities(self):
        from zipfile import ZipFile
        from tools.service_validation import paired_scope
        from fault_injection.b3 import service_model_manifest as model
        candidate=self.target.with_suffix('.whl')
        doc=model.builtin('q4')
        self.target.write_bytes(model.encode(dict(doc,revision=2)))
        args=['check-model','--profile','q4','--input',self.target,'--expected-sha256',
              sha256(self.target.read_bytes()).hexdigest(),'--wheel',candidate]
        with self.assertRaisesRegex(ValueError,'WHEEL_OPTIONS'):
            command(*args)
        def bundle(bad):
            with ZipFile(candidate,'w') as z:
                z.writestr('fault_injection/b3/module.py',b'pass')
                for file in (plan.RESOURCE,'layer_roles.json'):
                    data=Path(plan.__file__).with_name(file).read_bytes()
                    z.writestr('fault_injection/b3/'+file,data+(b' ' if bad==file else b''))
            return [*args,'--expected-wheel-sha256',sha256(candidate.read_bytes()).hexdigest()]
        pair=bundle(None)
        with ZipFile(candidate) as z:
            _,expected=paired_scope.wheel_software(z)
        with self.assertRaisesRegex(ValueError,'CANDIDATE_DIGEST'):
            command(*pair[:-1],'0'*64)
        with patch('dcatpfi_tools.service_install.installed_files',return_value={'sha256':'0'*64}):
            with self.assertRaisesRegex(ValueError,'MODEL_SOFTWARE'):
                command(*pair)
        with patch('dcatpfi_tools.service_install.installed_files',return_value={'sha256':expected}):
            report=json.loads(command(*pair))['inventory']
            self.assertEqual(report['release']['revision'],2)
            self.assertFalse(report['release']['executable'])
            self.assertEqual(report['logical_targets'],60)
            for file in (plan.RESOURCE,'layer_roles.json'):
                with self.assertRaisesRegex(ValueError,'MODEL_RESOURCE'):
                    command(*bundle(file))

    def test_requires_external_review_and_no_fallback_or_overwrite(self):
        from fault_injection.b3 import service_model_manifest as model
        expected = model.encode(model.builtin('q4'))
        approved = sha256(expected).hexdigest()
        self.target.write_bytes(expected)
        args = ['check-model','--input',self.target,'--profile']
        with redirect_stderr(StringIO()),self.assertRaises(SystemExit) as missing:
            command(*args,'q4')
        self.assertEqual(missing.exception.code,2)
        for profile,digest in (('v41',approved),('q4','0'*64)):
            with self.subTest(profile=profile),self.assertRaises(ValueError):
                command(*args,profile,'--expected-sha256',digest)
        changed = expected+b' '
        self.target.write_bytes(changed)
        with self.assertRaises(ValueError):
            command(*args,'q4','--expected-sha256',approved)
        with self.assertRaisesRegex(ValueError,'MANIFEST_DRIFT'):
            command('export-model','--profile','q4','--output',self.target)
        self.assertEqual(self.target.read_bytes(),changed)


class DenseReference(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.review=self.root/'review.json'
        self.doc=dict(purpose='static_review_only',executable=False,qsa_shared_scale_inferred=False,
                      model_root_candidate='model.layers',logical_projections=16,module_sites=10,
                      sliding_rope=[1],global_nope=[0],layer_templates=[])
        self.text=dict(model_type='muse_glimmer_text',num_hidden_layers=2,num_attention_heads=8,
                       num_key_value_heads=2,layer_rope_theta=[0,500000],
                       layer_types=['full_attention','sliding_attention'])
        self.quant={}
        self.index={}
        for name,op,parts in [
                ('mlp.gate_up_proj','MergedColumnParallelLinear',['gate_proj','up_proj']),
                ('mlp.down_proj','RowParallelLinear',['down_proj']),
                ('self_attn.output_gate_proj','ColumnParallelLinear',['gate_proj']),
                ('self_attn.o_proj','RowParallelLinear',['o_proj']),
                ('self_attn.qkv_proj','QKVParallelLinear',['q_proj','k_proj','v_proj'])]:
            self.doc['layer_templates'].append(dict(runtime_suffix=name,operator=op,
                                                    checkpoint_components=parts))
            for i in range(2):
                prefix=f'language_model.layers.{i}.'
                for part in parts:
                    key=prefix+name.split('.')[0]+'.'+part
                    label=prefix+name if name=='mlp.gate_up_proj' else key
                    self.quant[label+'.weight']='W8A8_DYNAMIC'
                    for field in ('weight','weight_scale','weight_offset'):
                        self.index['model.'+key+'.'+field]='a'
        for i in range(2):
            for norm in ('input_layernorm','post_attention_layernorm',
                         'pre_feedforward_layernorm','post_feedforward_layernorm'):
                key=f'language_model.layers.{i}.{norm}.weight'
                self.quant[key]='FLOAT'
                self.index['model.'+key]='b'

    def run_review(self,tp=2):
        for name,data in [('review.json',self.doc),
                          ('config.json',dict(model_type='muse_glimmer',text_config=self.text,
                                               architectures=['MuseGlimmerForConditionalGeneration'])),
                          ('quant_model_description.json',self.quant),
                          ('model.safetensors.index.json',dict(weight_map=self.index))]:
            (self.root/name).write_text(json.dumps(data),encoding='utf-8')
        return json.loads(command('review-muse','--review',self.review,'--metadata',self.root,'--tp',tp))

    def test_merged_mlp_and_two_independent_gates(self):
        result=self.run_review()
        self.assertEqual([result[k] for k in ('quant_labels','logical_projections','module_candidates',
                                              'indexed_fields','local_q_heads','local_kv_heads')],[14,16,10,48,4,1])
        self.assertEqual(result['role_readers']['self_attn.gate_proj'],['sigmoid'])
        self.assertEqual(result['role_readers']['mlp.gate_proj'],['SiluAndMul.gate'])
        self.assertFalse(result['qualification_granted'] or result['devices_used'] or result['executable'])
        self.assertIsNone(result['effective_quantized_sites'])

    def test_layer_swap_and_unreviewed_head_partition(self):
        self.assertEqual(self.run_review(4)['local_kv_heads'],1)
        with self.assertRaisesRegex(ValueError,'MUSE_PARTITION'):
            self.run_review(3)
        self.text['layer_types'].reverse()
        self.text['layer_rope_theta'].reverse()
        with self.assertRaisesRegex(ValueError,'MUSE_AXIS'):
            self.run_review()

    def test_wrong_gate_and_missing_independent_scale(self):
        self.quant['language_model.layers.0.self_attn.output_gate_proj.weight']='W8A8_DYNAMIC'
        with self.assertRaisesRegex(ValueError,'UNCLASSIFIED_FORMAT'):
            self.run_review()
        self.quant.pop('language_model.layers.0.self_attn.output_gate_proj.weight')
        del self.index['model.language_model.layers.1.mlp.up_proj.weight_scale']
        with self.assertRaisesRegex(ValueError,'MUSE_COMPONENT'):
            self.run_review()

    def test_static_review_cannot_grant_execution_or_shared_qsa(self):
        for key in ('executable','qsa_shared_scale_inferred'):
            self.doc[key]=True
            with self.assertRaisesRegex(ValueError,'MUSE_SCOPE'):
                self.run_review()
            self.doc[key]=False
        self.doc['layer_templates'][-1]['checkpoint_components'].reverse()
        with self.assertRaisesRegex(ValueError,'MUSE_COMPONENTS'):
            self.run_review()
