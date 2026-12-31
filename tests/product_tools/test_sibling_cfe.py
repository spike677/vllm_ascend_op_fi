"""The static host contract never acts as an admission or recovery bypass."""
import configparser
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from dcatpfi_tools import b3_cli, b3_registry, effect_client, records, service_entry, service_socket
from dcatpfi_tools import service_paired_commands as sibling
from test_effect_client import Native


class Sibling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for ctx in (patch.object(Path, 'home', return_value=self.home),
                    patch.dict(os.environ, {'VLLM_SERVER_DEV_MODE': '1'}, clear=True)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_all_spellings(self):
        names = sibling.standard_names()
        self.assertEqual(len(names), 54)
        self.assertEqual(len({a.casefold() for a in names}), 54)
        self.assertEqual(len({n for n, _, _ in names.values()}), 54)
        self.assertEqual({n: a for a, (n, line, _) in names.items() if line == 'effects'},
                         {'effect.'+k: 'pfi_effect_'+k.replace('script_mix.', 'script_')
                          for k in ('repeat', 'garbled', 'rare_char', 'output_degrade', 'script_mix',
                                    'script_mix.hangul', 'script_mix.cyrillic', 'nan')})
        for a, (name, line, role) in names.items():
            self.assertRegex(a, r'^pfi_[a-z0-9_]{1,25}$')
            self.assertTrue(role and line in ('precision', 'effects'))
            if name in sibling._LEGACY:
                self.assertEqual(a, sibling._LEGACY[name])
            for spelling in (name, a, records.section(name)):
                self.assertEqual(records.selector(spelling), name)
                self.assertEqual(b3_cli.parse(['show', spelling]).name, name)
        self.assertEqual(names['pfi_pcp_restore_padding'][0], 'pcp.restore_padding')
        self.assertIn('pfi_sampling_repeat_counter', names)
        self.assertNotIn('pfi_logits_nan', names)

    def test_literal_sibling_and_digests(self):
        dst = self.home/'cfe'
        args = ['export-cfe', '--format', 'sibling', '--output', str(dst)]
        with patch.object(sibling, 'installed_files', return_value=dict(version='1', sha256='a'*64)), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(b3_registry.main(args), 0)
            self.assertEqual(b3_registry.main(args), 4)
        doc = json.loads((dst/'pfi_aliases.json').read_bytes())
        raw = (dst/'cfe.cnf').read_bytes()
        self.assertNotRegex(raw.decode(), r'[#$\r]')
        self.assertEqual(doc['cfe_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(doc['aliases_sha256'], records.digest(doc['aliases']))
        self.assertFalse(doc['qualification_granted'])
        ini = configparser.ConfigParser(interpolation=None, delimiters=('=',), strict=True)
        ini.read_string(raw.decode())
        self.assertEqual(ini.sections(), list(sibling.standard_names()))
        self.assertEqual([r['alias'] for r in doc['aliases']], ini.sections())
        for row in doc['aliases']:
            section = ini[row['alias']]
            self.assertEqual(set(section), {'mechanism', '+', '?', '-'})
            self.assertEqual(section['mechanism'], row['canonical'])
            for key, action in zip('+?-', ('enable', 'status', 'disable')):
                words = ['../precision_fi/dcatpfi-registry', action, row['canonical']]
                self.assertEqual(section[key], ' '.join(words))
                self.assertEqual(shlex.split(section[key]), words)

    def test_malformed_and_colliding(self):
        for label in ('pfi_'+'a'*26, 'pfi_a.b', 'pfi_A', 'pfi_same'):
            with patch.object(sibling, 'alias', return_value=label), self.assertRaises(ValueError):
                sibling.standard_names()
        for byte in '#$\r\n':
            with patch.object(sibling, '_SIBLING', 'bad'+byte), self.assertRaises(ValueError):
                sibling.export_sibling(self.home/'reject')
        self.assertFalse((self.home/'reject').exists())

    def cli(self, registry, *args, expected=0):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf), patch.object(sys, 'argv', ['test', *args]):
            rc = service_entry.run(registry)
        out = buf.getvalue()
        self.assertEqual(rc, expected, out[:300])
        if expected:
            return out
        if 'JSON_FILE=' in out:
            return json.loads(Path(out.split('JSON_FILE=')[-1].strip()).read_bytes())
        return json.loads(out)

    def test_effect_cycle(self):
        path = self.home/effect_client._CONFIG
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(default=dict(port=1234, model='model'))))
        native = Native()
        with patch.object(effect_client, '_request', native):
            for reg, verbs in [(False, ('inject','query','clean')), (True, ('enable','status','disable'))]:
                key = 'pfi_effect_repeat'
                self.assertEqual(self.cli(reg, 'show', key)['configured'], {'effect.repeat':'high'})
                on, query, off = [self.cli(reg, v, key) for v in verbs]
                self.assertEqual(on['generation'], query['generation'])
                self.assertTrue(query['same_operation'])
                self.assertTrue(off['all_stopped'])
                self.assertTrue(all(not w['attached'] and w['pending'] == 0 for w in off['workers']))
        self.assertNotIn(key, json.dumps(native.calls))

    def test_precision_cycle(self):
        calls = []
        def request(action, payload):
            calls.append((action,payload))
            if action in ('enable','inspect'):
                self.recipe = {'name':payload['name']}
                self.owner = payload.get('owner')
            return dict(exit_code=0, ranks=[dict(rank=0, value=dict(recipe=self.recipe,owner=self.owner))])
        with patch.object(service_socket, 'call', request), patch.object(b3_cli, 'render', return_value=[]), \
                patch.object(b3_cli, 'record_result', return_value=[]):
            for reg, verbs in [(False, ('inject','query','clean')), (True, ('enable','status','disable'))]:
                calls.clear()
                for verb in ('show', *verbs):
                    r = self.cli(reg, verb, 'pfi_weight_rq_bias')
                    self.assertEqual(r['public_name'], 'weight.requant_bias')
                    self.assertEqual(r['command']['name'], 'weight.requant_bias')
                self.assertEqual([c[0] for c in calls], ['inspect','enable','status','status','clean'])
                self.assertNotIn('allow_restart', calls[1][1])
                self.assertNotIn('pfi_weight', json.dumps(calls))

    def test_unknown_or_out_of_scope_never_routes(self):
        with patch.object(service_socket, 'call') as send, redirect_stdout(io.StringIO()):
            self.cli(True, 'enable', 'pfi_logits_nan', expected=4)
            self.assertEqual(b3_registry.main(['enable','pfi_weight_rq_bias'], names={'quant.saturation'}), 4)
            os.environ['DCAT_B3_URL'] = 'http://127.0.0.1:18949'
            self.cli(False, 'inject', 'pfi_weight_rq_bias', expected=4)
            self.cli(True, 'enable', 'pfi_effect_repeat', expected=4)
            send.assert_not_called()
