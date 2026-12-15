"""Offline tests for image identity, evidence separation and released adapter constraints."""
from pathlib import Path
import json
import unittest
import zipfile

from q4_preflight19 import KIT,CONFIG,O,identity,command,read,sha
from q4_compare19 import (R,kit_guards,assessment,pairs,exports,LEGACY,
                          CACHED,BATCH,NORM,DIRECT)

class Evidence(unittest.TestCase):
    def setUp(self):
        self.cfg=read(CONFIG)
        self.ref=self.cfg['profiles']
        self.layers=read(R/'image-q4-a3.json')['rootfs_diff_ids']
    def image(self,z):
        return dict(Id=self.ref[z]['reference_image_id'],RepoDigests=['name@'+self.ref[z]['arm64_manifest']],
            Architecture='arm64',Os='linux',Size=1,RootFS=dict(Layers=self.layers.copy()))
    def test_hardware_identity(self):
        for z in ('a2','a3'):
            with self.subTest(zone=z):
                image=self.image(z)
                x=identity(z,self.cfg,image)
                self.assertFalse(x['qualification_granted'])
                self.assertIsNone(self.ref[z]['onsite_image_id'])
                self.assertIsNone(self.ref[z]['onsite_result'])
                image['Architecture']='amd64'
                with self.assertRaisesRegex(ValueError,'CONFIG'):identity(z,self.cfg,image)
        with self.assertRaisesRegex(ValueError,'CONFIG'):identity('a3',self.cfg,self.image('a2'))
    def test_digest_and_layers(self):
        i=self.image('a2')
        i['RepoDigests']=['name@'+self.ref['a3']['arm64_manifest']]
        with self.assertRaisesRegex(ValueError,'MANIFEST'):identity('a2',self.cfg,i)
        i=self.image('a3')
        i['RepoDigests']=[]
        self.assertEqual(identity('a3',self.cfg,i)['repository'],[])
        i['RootFS']['Layers'].reverse()
        with self.assertRaisesRegex(ValueError,'LAYER_IDENTITY'):identity('a3',self.cfg,i)
    def test_gate_no_permission_to_run_models(self):
        for zone in ('a2','a3'):
            x=identity(zone,self.cfg,self.image(zone))
            args=command('/kitcheck',x,'preflight')
            self.assertIn('--network=none',args)
            self.assertIn('--cap-drop=ALL',args)
            self.assertNotIn('--privileged',args)
            self.assertNotIn('--device',' '.join(args))
            self.assertEqual(args[args.index('--entrypoint')+2],self.ref[zone]['reference_image_id'])
            with self.assertRaisesRegex(ValueError,'MODE'):command('/audit',x,'inference')
    def test_release_and_guard_reachability(self):
        self.assertEqual(sha(KIT.read_bytes()),self.cfg['package'])
        with zipfile.ZipFile(KIT) as z:
            self.assertEqual(len(kit_guards(z)),6)
            spec=json.loads(z.read('manifest18.json'))
            base=read(LEGACY/'targets.json')['q4']['rows']
            self.assertEqual(set(map(int,spec)),CACHED|BATCH|NORM|DIRECT|{3,7,13,38})
            self.assertEqual(len(spec),28)
            for i,item in spec.items():
                self.assertEqual(base[i]['version'],item['version'])
                for path,h in base[i]['adapter_hashes'].items():
                    self.assertEqual(sha(z.read(path)),h)
    def test_triage(self):
        self.assertEqual(assessment(14,True,[],[]),'需要适配')
        self.assertEqual(assessment(23,True,[],[]),'可复用')
        self.assertEqual(assessment(23,True,['new.py'],[]),'需要适配')
        self.assertEqual(assessment(23,True,[],['sig']),'需要适配')
        self.assertEqual(assessment(9,True,[],[]),'现场确认')
        self.assertEqual(assessment(41,False,['x'],['y']),'未入包')
    def test_diff(self):
        self.assertEqual(pairs(dict(a=1,b=2,c=3),dict(a=1,b=4,d=4)),
            dict(a2_count=3,a3_count=3,same=1,a2_only=['c'],a3_only=['d'],changed=['b']))
    def test_elf(self):
        raw=b'1: 0 0 FUNC GLOBAL DEFAULT UND ref\n2: 1 1 FUNC WEAK DEFAULT 12 call@@ABI\n3: 2 1 FUNC LOCAL DEFAULT 12 internal'
        self.assertEqual(exports(raw),{('FUNC','WEAK','DEFAULT','call@@ABI')})
    def test_recorded_baseline(self):
        r=read(R/'a2-check.json')
        self.assertEqual(r['identity']['config_id'],self.ref['a2']['reference_image_id'])
        a=read(LEGACY/'q4-nodevice-f202cd51719e.json')
        for key in ('profiles','rows','checker_sha256','op_schemas','wheels','installed','hccl'):
            self.assertEqual(a[key],r['preflight'][key])
        self.assertFalse(r['preflight']['hccl']['collective_called'])

if __name__=='__main__':unittest.main()
