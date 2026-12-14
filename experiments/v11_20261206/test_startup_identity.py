from unittest.mock import patch
import hashlib,json,pathlib,tempfile,unittest
from fault_injection.b3.environment_runtime import startup_identity
from fault_injection.b3.environment import fingerprint

class StartupIdentityTests(unittest.TestCase):
    def fixture(self,weight='a',product='b'):
        artifacts={'model.safetensors':dict(bytes=12,sha256=weight*64)}
        return dict(model_artifacts=artifacts,
            model_artifact_manifest_sha256=hashlib.sha256(json.dumps(artifacts,sort_keys=True).encode()).hexdigest(),
            software={'vllm':'0.26'},package_content={'vllm':'e'*64},installed={'fault_injection.b3.runtime':dict(sha256=product*64)},source_manifest_sha256='c'*64)

    def probe(self,record,*,expected=None,image='sha256:'+'d'*64,software=None,product=None):
        with tempfile.TemporaryDirectory() as folder, patch('dcatpfi_tools.frozen_identity.installed_content',return_value={'vllm':'e'*64}):
            path=pathlib.Path(folder)/'identity.json';raw=json.dumps(record).encode();path.write_bytes(raw)
            return startup_identity(str(path),expected or hashlib.sha256(raw).hexdigest(),image,
                software or {'vllm':'0.26'},product or {'fault_injection.b3.runtime':'b'*64})

    def test_content_and_labels(self):
        base=self.fixture()
        other=dict(base,software={'vllm':'0.26.0+empty'})
        self.assertEqual(self.probe(base)['evidence'],self.probe(other)['evidence'])
        for content,why in [({},'PENDING'),({'vllm':'a'*64},'MISMATCH')]:
            probe=self.probe(dict(base,package_content=content))
            self.assertEqual(probe['reason'],'STARTUP_CONTENT_'+why)

    def test_weight_and_image_changes_change_identity(self):
        a=self.probe(self.fixture());b=self.probe(self.fixture(weight='e'))
        self.assertEqual(a['status'],'PASS');self.assertEqual(b['status'],'PASS')
        self.assertNotEqual(fingerprint(a['evidence']),fingerprint(b['evidence']))
        c=self.probe(self.fixture(),image='sha256:'+'f'*64)
        self.assertNotEqual(fingerprint(a['evidence']),fingerprint(c['evidence']))

    def test_missing_tampered_and_software_product_mismatch_refuse(self):
        self.assertEqual(startup_identity(None,None,None,{}, {})['status'],'UNKNOWN')
        for kwargs in ({'expected':'f'*64},{'image':'tag:latest'},
                       {'product':{'fault_injection.b3.runtime':'e'*64}}):
            self.assertEqual(self.probe(self.fixture(),**kwargs)['status'],'UNKNOWN')
        bad=self.fixture();bad['model_artifact_manifest_sha256']='f'*64
        self.assertEqual(self.probe(bad)['status'],'UNKNOWN')

if __name__=='__main__':unittest.main()
