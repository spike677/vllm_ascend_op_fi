import importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
KIT=ROOT/'releases/yellow-handoff/p5-b1/yellow-kit'
sys.path.insert(0,str(KIT))
import kit
from kit_tests import choice


class KitChecks(unittest.TestCase):
    def config(self,tmp):
        c={k:'value' for k in kit.KEYS}
        for k in ('MODEL','DCAT_DIR','VENV','RELEASE','ROOT','SOCKET_ROOT','CANN_ENV','DRIVER','DCMI','NPU_SMI'):c[k]=str(Path(tmp)/k)
        c.update(CARDS='2,5',TP4_CARDS='0,1,2,3',SERVICE_NAME='test-kit',WINDOW_SECONDS='7000',MIN_HOME_GIB='15',AUTHORITY_SOURCE='BLUE_COMBINATION',BLUE_SIMULATOR='1',DCAT_SHA='a'*64)
        return c
    def test_config_card_window_disk_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.config(tmp)
            with patch.dict(os.environ,{'KIT_'+k:v for k,v in c.items()}):self.assertEqual(kit.config()['CARDS'],'2,5')
            for key,value in [('CARDS','2,2'),('WINDOW_SECONDS','7201'),('MIN_HOME_GIB','14'),('DCAT_SHA','short')]:
                with self.subTest(key=key),patch.dict(os.environ,{'KIT_'+k:v for k,v in dict(c,**{key:value}).items()}):
                    with self.assertRaises(ValueError):kit.config()
    def test_checkpoint_rejects_configuration_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.config(tmp);a=kit.Context(c);a.state['steps']['T0']={'status':'PASSED'};a.persist()
            self.assertEqual(kit.Context(c).state['steps']['T0']['status'],'PASSED')
            with self.assertRaisesRegex(ValueError,'CONFIG_CHANGED'):kit.Context(dict(c,CARDS='0,1'))
    def test_startup_budget_includes_capability_checks_but_is_bounded(self):
        self.assertEqual(kit.startup_budget({'WINDOW_SECONDS':'7000'}),2400)
        self.assertEqual(kit.startup_budget({'WINDOW_SECONDS':'600'}),480)
        self.assertEqual(kit.startup_budget({'WINDOW_SECONDS':'60'}),1)
    def test_watcher_does_not_overwrite_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=kit.Context(self.config(tmp));before=a.state_path.read_bytes()
            kit.Context(a.c,persist=False)
            self.assertEqual(before,a.state_path.read_bytes())
    def test_foreign_container_is_never_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx=kit.Context(self.config(tmp));ctx.state['container_id']='owned'
            response=type('P',(),{'returncode':0,'stdout':json.dumps([{'Id':'foreign','Config':{'Labels':{}}}]).encode()})()
            with patch('kit.subprocess.run',return_value=response):
                with self.assertRaisesRegex(ValueError,'FOREIGN_CONTAINER'):kit.owned_container(ctx)
    def test_model_effect_excludes_request_identity(self):
        before={'id':'a','choices':[{'text':'answer','logprobs':{'token_logprobs':[-1.]},'finish_reason':'length'}]}
        after=dict(before,id='b',created=123)
        self.assertEqual(choice(before),choice(after))
        changed=json.loads(json.dumps(after));changed['choices'][0]['logprobs']['token_logprobs']=[-2.]
        self.assertNotEqual(choice(before),choice(changed))
    def test_incomplete_audit_cannot_pass(self):
        rows=[dict(rank=i,leases=0,owners=0,bindings=0,wrappers=0) for i in (0,1)]
        kit.validate_audit({'ranks':rows,'formal':[{'rank':i,'permit_present':False} for i in (0,1)]})
        with self.assertRaises(ValueError):kit.validate_audit({'ranks':rows,'formal':[]})
        with self.assertRaises(ValueError):kit.validate_audit({'ranks':rows[:1],'formal':[]})
        rows[1]['bindings']=1
        with self.assertRaises(ValueError):kit.validate_audit({'ranks':rows,'formal':[]})


if __name__=='__main__':unittest.main()
