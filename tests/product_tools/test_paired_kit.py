"""Regression cases for dev179 review packaging. No live service or approval."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest

from dcatpfi_tools.service_dedicated import STACK
from tools.service_validation import paired_q4
from tools.service_release import paired_kit as kit, paired_kit_check as verify
import test_paired_q4 as reference


class Preflight(reference.Deployment):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.view = self.apis[0]
        self.view['scheduler_sources'] = dict(STACK)
        self.params = dict(run=self.run_id, installed='b'*64, expected=self.expected, records=[
            dict(internal='projection', task='example', public='example.public')])

    def test_archive_roster(self):
        result = verify.census(self.view, 'example', **self.params)
        self.assertNotEqual(result['ep'], result['members'])
        self.assertEqual(result['tp'][0] + result['tp'][1], result['members'])
        self.assertEqual(len(result['dp']), 4)
        self.assertFalse(result['live_identity_checked'] or result['consumption_proven'])
        self.assertFalse(any(r['has_witness'] for r in result['candidates']['example.public']))

    def test_startup_drift(self):
        for key in ('task','member','missing','order','fake_tp4','new_boot','stack','api','software',
                    'second_engine','wrong_dp','speculative','run','capacity','ingress'):
            view = deepcopy(self.view)
            members = view['identity']
            if key == 'task':
                view['sites'][-1]['sites'] = {}
            elif key == 'member':
                members[-1] = deepcopy(members[1])
            elif key == 'missing':
                view['status'].pop()
            elif key == 'order':
                members[2]['replica']['tp'].reverse()
            elif key == 'fake_tp4':
                view['tp_groups'] = {'0':view['members']}
            elif key == 'new_boot':
                members[2]['boot'] = 'replaced'
            elif key == 'stack':
                view['scheduler_sources'] = {}
            elif key == 'api':
                view['frontend']['api_count'] = 2
            elif key == 'software':
                members[3]['software']['sha256'] = '0'*64
            elif key == 'second_engine':
                view['sites'][-1]['ok'] = False
            elif key == 'wrong_dp':
                members[-1]['replica']['dp'].reverse()
            elif key == 'speculative':
                members[-1]['runtime']['speculative'] = True
            elif key == 'run':
                view['frontend']['run'] = '0'*32
            elif key == 'capacity':
                members[2]['runtime']['capacity'] = 8
            else:
                view['dedicated_ingress']['outer_to_inner'].reverse()
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.census(view, 'example', **self.params)

    def test_original_arguments(self):
        args = ['vllm', *paired_q4.arguments('/model', 19789)]
        base = dict(argv=args, config=self.expected)
        accepted = ['vllm', *paired_q4.arguments('/staged/q4', 23720)]
        self.assertEqual(verify.expected_config(accepted, base)['port'], 23720)
        for key, val in (('--port','8181'),('--port','8182'),('--port','0'),('--max-num-seqs','8'),
                         ('--data-parallel-size','1'),('--api-server-count','2'),('--middleware','changed')):
            wrong = args.copy()
            wrong[wrong.index(key)+1] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.expected_config(wrong, base)
        with self.assertRaises(ValueError):
            verify.expected_config(args+['--port','8181'], base)


class Contract(unittest.TestCase):
    def test_duplicate_field_and_nonfinite(self):
        for raw in ('{"x":0,"x":1}', '{"x":{"slot":1,"slot":2}}', '{"k":NaN}'):
            with self.assertRaises(ValueError):
                verify.loads(raw)

    def test_command_identity(self):
        record = dict(task='a', public='scale', alias='pfi_scale', internal='scope',
                      target_filter=dict(layers='3'), rows=[21], operation=dict(gain=64),
                      dcat={'enable':['dcat','inject','scale','--layers','3']},
                      registry={'enable':['dcatpfi-registry','enable','m1','--layers','3']},
                      recovery='BOUNDED_SNAPSHOT')
        claim = dict(record, field_authority=None, actual_84=None)
        verify.check_row('a', record, claim)
        for key, other in [('operation',{'gain':64.0}), ('target_filter',{}), ('alias','scale'),
                           ('target_filter',{'layers':'3,7'}), ('recovery','RESTART_REQUIRED'),
                           ('task','ep'), ('field_authority',True), ('actual_84',True),
                           ('registry',{}), ('dcat',{}), ('rows',[20])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.check_row('a', record, dict(claim, **{key:other}))

    def test_bounds(self):
        model = dict(unit='checkpoint_weight_key', roles={'experts':dict(weights=30720)})
        d = dict(ex=dict(default='all_applicable_positions', local_rule='explicit',
                         candidate_families=['experts']))
        q = dict(families=['experts'],family_keys=30720, excluded_keys=0, selected_keys=30720,
                 boundary_keys=20480,opaque_down_projection_keys=10240, actual_84=None,
                 installation=None, live_authority=None)
        row = dict(internal='ex',projection=q)
        self.assertEqual(kit.coverage(row,d,model)['default_keys'],30720)
        for key, value in [('family_keys',0),('boundary_keys',30720),('live_authority',True)]:
            with self.assertRaises(ValueError):
                kit.coverage(dict(row,projection=dict(q,**{key:value})),d,model)

    def test_reader_and_path(self):
        model = dict(sha256='h')
        base = 'language_model.model.layers.3.self_attn.'
        paths = [base+'qkv_proj',base+'indexer.index_qk_proj']
        route = dict(layer=3, qkv=paths[0], index=paths[1], branch='direct_apply', hot=False)
        detail = dict(reader_routes=[route],dispatch=dict(manifest='h',selection='s'),dispatch_sha256='d')
        row = dict(declared_binding=[detail],targets=[paths],reader_contract='npu_quant_matmul')
        item = dict(projection=dict(families=['qkv','qsa_index'],selected_layers=[3]))
        self.assertEqual(kit.historical_binding(item,row,model)[0]['paths'],2)
        for failure in ('extra','repeat','swap','reader','branch'):
            fake = deepcopy(row)
            if failure == 'extra':
                fake['targets'][0].append(base+'unbound')
            elif failure == 'repeat':
                fake['targets'][0][1] = paths[0]
            elif failure == 'swap':
                fake['declared_binding'][0]['reader_routes'][0]['index'] = paths[0]
            elif failure == 'reader':
                fake['reader_contract'] = 'grouped'
            else:
                fake['declared_binding'][0]['reader_routes'][0]['hot'] = True
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                kit.historical_binding(item,fake,model)

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ('q4-validation.pyz','w.whl'):
                (root/name).write_bytes(name.encode())
            (root/'index.json').write_bytes(kit.compact(dict(scope='offline_review_only',
                wheel_name='w.whl', wheel=verify.digest(root/'w.whl'), authorization=None,
                qualification_granted=False, field_elf_proven=False,client=verify.digest(root/'q4-validation.pyz'))))
            sums = ''.join(verify.digest(p)+'  '+p.name+'\n' for p in root.iterdir())
            (root/'SHA256SUMS').write_text(sums, encoding='utf-8')
            verify.inventory(root)
            extra = root/'extra'
            extra.write_bytes(b'')
            with self.assertRaises(ValueError):
                verify.inventory(root)
            extra.unlink()
            (root/'w.whl').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify.inventory(root)
