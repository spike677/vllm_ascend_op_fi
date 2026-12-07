import contextlib,io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dcatpfi_tools import b3_cli
from dcatpfi_tools.b3_public_names import PUBLIC,INTERNAL_TO_PUBLIC,internal_name,row_filter
from dcatpfi_tools.b3_effect import Measure
from fault_injection.b3.recipes import RECIPES


class PublicNamesTests(unittest.TestCase):
    def test_exact_sources_and_visual_merge(self):
        self.assertEqual(len(PUBLIC),65);self.assertEqual(set(INTERNAL_TO_PUBLIC),set(RECIPES))
        visual=PUBLIC['vision.compute_precision']
        self.assertEqual(visual['source_rows'],[16,20,32])
        self.assertEqual(visual['internal_name'],'b3.row16.visual_compute_precision')
        bodies=[RECIPES[n] for n in visual['internal_names']]
        self.assertEqual({b['scope'] for b in bodies},{'vision.patch_conv3d'})
        self.assertEqual(len({(b.get('mantissa_bits'),b.get('dtype')) for b in bodies}),1)
        for name in ('b3.row18.norm_output','18.api_half','generic.logits.nan','kv.key_int8.token_post'):
            with self.assertRaises(ValueError):internal_name(name)

    def run_cli(self,command,response):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,DCAT_B3_OPERATIONS=d),patch.object(b3_cli,'call',return_value=response) as rpc,contextlib.redirect_stdout(io.StringIO()) as out:
            code=b3_cli.main(command)
            record=json.loads(next(Path(d).glob('*.json')).read_bytes())
            return code,record,rpc.call_args_list,out.getvalue()

    def test_every_public_name_dispatches_exact_internal_identity(self):
        for name,e in PUBLIC.items():
            original=dict(exit_code=0,ranks=[dict(rank=0,value=dict(recipe={'name':e['internal_name']}))])
            code,record,calls,out=self.run_cli(['inject',name],original)
            self.assertEqual(code,0);self.assertEqual(calls[0].args[1],'enable')
            self.assertEqual(calls[0].args[2]['name'],e['internal_name'])
            self.assertEqual(record['ranks'],original['ranks'])
            self.assertEqual(record['source_metadata'],e);self.assertIn('JSON_FILE=',out)

    def test_wrong_or_old_name_never_contacts_service(self):
        for name in ('b3.row18.norm_output','generic.logits.nan','norm.unknown'):
            code,record,calls,_=self.run_cli(['inject',name],{})
            self.assertEqual(code,4);self.assertEqual(calls,[]);self.assertTrue(record['state_unchanged'])

    def test_row_filter_and_visual_metadata(self):
        self.assertEqual(row_filter('row14'),14)
        for v in ('14','row0','row14*','row99'):
            with self.assertRaises(ValueError):row_filter(v)
        env=dict(state='available_unvalidated',environment_sha256='a'*64)
        rows=dict(exit_code=0,ranks=[dict(rank=0,value=dict(recipes={n:dict(supported=True,recipe=r,environment=env) for n,r in RECIPES.items()}))])
        code,record,calls,out=self.run_cli(['list','--row','14'],rows)
        self.assertEqual(code,0);self.assertEqual(calls[0].args[1],'list')
        self.assertEqual(len(record['public_catalogue']),8)
        self.assertNotIn('vision.compute_precision',out)
        self.assertIn('int4',out);self.assertIn('fp8_coarse',out)
        name='vision.compute_precision';e=PUBLIC[name]
        lines=b3_cli.render(b3_cli.parse(['show',name]),dict(exit_code=0,ranks=[dict(rank=0,value=dict(supported=True,environment=env,recipe=RECIPES[e['internal_name']],targets=[]))]))
        self.assertIn('16,20,32',lines[0]);self.assertEqual(len(lines)+1,5)

    def test_control_failure_not_misreported_as_input_rejection(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,DCAT_B3_OPERATIONS=d),patch.object(b3_cli,'call',side_effect=ValueError('bad reply')),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(b3_cli.main(['inject','logits.nan']),5)

    def test_effect_identity_uses_internal_route(self):
        with tempfile.TemporaryDirectory() as d:
            m=Measure('http://127.0.0.1:1',d,'logits.nan')
            self.assertEqual(m.internal_name,'generic.logits.nan')
            boot=dict(ranks=[dict(rank=0,ok=True,value=dict(boot_id='b',mode='daily',recipes={'generic.logits.nan':dict(supported=True,recipe_sha256='s')}))])
            status=dict(ranks=[dict(rank=0,ok=True,value=dict(audit={'recovery_required':False},owner='o',recipe={'name':'generic.logits.nan'}))])
            with patch.object(m,'control',side_effect=[boot,status]):self.assertEqual(m.identity(True)[0]['recipe_sha256'],'s')


if __name__=='__main__':unittest.main()
