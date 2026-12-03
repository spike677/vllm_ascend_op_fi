import contextlib,importlib.util,io,json,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/overnight_20261203'))
import release_cards


def probe():
    stub=types.ModuleType('product_http_probe');stub.HTTPExecutor=object;stub.AcceptanceExtension=object
    spec=importlib.util.spec_from_file_location('fixture_v2_development_probe',ROOT/'tools/overnight_20261203/v2_development_probe.py')
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'product_http_probe':stub}):spec.loader.exec_module(module)
    return module


class NightV2Controls(unittest.TestCase):
    def test_prepare_rejects_undeclared_authority_and_unknown_mechanism(self):
        m=probe();worker=types.SimpleNamespace(rank=0)
        with patch.dict(os.environ,{'DCAT_NIGHT_V2_DEVELOPMENT':'0'}):
            result=m.V2DevelopmentExtension.v2_development_prepare(worker,{})
            self.assertEqual(result['reason'],'DEDICATED_V2_DEVELOPMENT_ONLY')
        with patch.dict(os.environ,{'DCAT_NIGHT_V2_DEVELOPMENT':'1'}):
            result=m.V2DevelopmentExtension.v2_development_prepare(worker,dict(mechanisms=['external.unreviewed'],canary_tokens=[1,2]))
            self.assertEqual(result['reason'],'V2_EXPLICIT_REVIEWED_NAMES_REQUIRED')
    def test_ep_enabled_fails_before_authority_or_provider_can_be_created(self):
        m=probe();worker=types.SimpleNamespace(rank=1,model_runner=types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(tensor_parallel_size=2,enable_expert_parallel=True))))
        with patch.dict(os.environ,{'DCAT_NIGHT_V2_DEVELOPMENT':'1'}):
            result=m.V2DevelopmentExtension.v2_development_prepare(worker,dict(mechanisms=['18.api_half'],canary_tokens=[1,2]))
        self.assertEqual(result['reason'],'V2_TP2_EP_OFF_REQUIRED')
        self.assertEqual(set(vars(worker)),{'rank','model_runner'})
    def test_release_stops_owned_development_but_preserves_foreign_label(self):
        for owned in (True,False):
            with self.subTest(owned=owned),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();window=root/'v2-development-test';window.mkdir()
                evidence=window/'keep.json';evidence.write_text('original')
                (root/'windows.json').write_text(json.dumps(dict(windows=[dict(root=str(window),container='owned')])))
                response=dict(Config=dict(Labels={'dcat.kit.root':str(window) if owned else '/foreign','dcat.task':'night-development'}),State=dict(Running=True))
                calls=[]
                def run(args,**kwargs):
                    calls.append(args)
                    return types.SimpleNamespace(returncode=0,stdout=json.dumps([response]).encode())
                with patch.object(release_cards,'ROOT',root),patch.object(release_cards.subprocess,'run',side_effect=run),contextlib.redirect_stdout(io.StringIO()):
                    release_cards.release(root)
                self.assertTrue((root/'STOP').exists());self.assertEqual(evidence.read_text(),'original')
                self.assertEqual(any(c[:2]==['docker','stop'] for c in calls),owned)


if __name__=='__main__':unittest.main()
