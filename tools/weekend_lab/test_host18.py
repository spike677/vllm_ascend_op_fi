"""Use byte-verified kit files to test launch decisions and imported facts."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from import18 import F,sha,one,rankset,qkv_bytes,inventory
from return18 import package
import field_host18 as host
import start_q4
import start_v41

class Host(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)
        for m,k in (('q4',os.getenv('Q4_VERSION','f202cd51719e')),('v41',os.getenv('V41_VERSION','839fe369570b'))):
            bundle=F/(m+'-field18-'+k+'.zip')
            assert sha(bundle.read_bytes()).startswith(k)
            with zipfile.ZipFile(bundle) as z:z.extractall(cls.root/m)
            if m=='q4':cls.bundle=bundle
        cls.q=cls.root/'q4'
        cls.ds=cls.root/'v41'
        cls.model=cls.root/'model'
        cls.model.mkdir()
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_manifests(self):
        for folder,total in ((self.q,28),(self.ds/'increment',25)):
            host.verify(folder)
            inv=host.read(folder/'manifest18.json')
            self.assertEqual(len(inv),total)
            self.assertNotIn('41',inv) if total==28 else self.assertTrue(inv['41']['provisional'])
            self.assertTrue(all(len(r['version'])==64 for r in inv.values()))
        host.verify(self.ds/'yellow-kit')

    def test_launch(self):
        for prof in ['text18','qbatch-r2','qvision-r1','qhccl-r1']:
            with patch.object(sys,'argv',['start','launch',str(self.root/'scratch'),str(self.q),
                    str(self.model),prof,'dcat-q4-shadow','0','1','2','3','--image','renamed','--ep']):
                start_q4.main()
        from types import SimpleNamespace
        start_v41.plan(SimpleNamespace(kit=self.ds,model=self.model,evidence=self.root/'scratch',image='renamed',
             row=None,stage='offline',name='dcat-v41-shadow',session='series',start=False,discover=False))
        self.assertFalse((self.root/'scratch').exists())

    def test_changed_launch(self):
        src=self.q/'profiles'/'text18'
        for tp in [2,4,8]:
            root=self.root/('launch'+str(tp))
            args=host.args_for(src,tp,18022,True)
            start_q4.prepare(src,root,args)
            self.assertEqual(host.profile(self.q,root),(src,18022))
            other=args+['--max-num-seqs','6']
            (root/'arguments.json').write_text(json.dumps(other))
            meta=host.read(root/'checksums.json')
            meta['arguments.json']=sha((root/'arguments.json').read_bytes())
            (root/'checksums.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'ARGUMENT_DRIFT'):host.profile(self.q,root)

    def test_verify_each_local_snapshot_size(self):
        for shape in ([2048,4608],[2048,2560],[2048,1536]):
            size=shape[0]*shape[1]
            w=dict(proof=[dict(before_sha256='a'*64,bytes=size)],written='b'*64,steps=[dict(scale=True,output='c'*64)])
            layout=dict(dtype='torch.int8',shape=shape)
            qkv_bytes(layout,w)
            w['proof'][0]['bytes']=size+1
            with self.assertRaisesRegex(ValueError,'QKV_RESTORE'):qkv_bytes(layout,w)

    def test_no_bad_mounts(self):
        for cards,path in (([0,0],self.root/'fresh'),([0],self.model/'child'),([0,1],self.q)):
            with self.assertRaises(ValueError):host.mounts(self.q,self.model,path,cards,'dcat-q4-field')

    def test_inventory_covers_all_ranks_and_rows(self):
        grid={str(k):{'discovery':'CANDIDATES'} for k in range(1,42)}
        q={'model':'q4','workers':[{'rank':r} for r in (2,5)],
           'inventory':[dict(rank=r,rows=copy.deepcopy(grid)) for r in (5,2)]}
        self.assertEqual(set(inventory(q)),{'5','2'})
        del q['inventory'][1]['rows']['41']
        self.assertFalse(inventory(q))
        ds=[dict(rank=r,inventory=copy.deepcopy(grid)) for r in (2,5)]
        d={'model':'v41','rows':{'2':{'facts':{'scan-identity':ds}},
                                  '22':{'facts':{'scan-identity':[dict(rank=5),dict(rank=2)]}}}}
        self.assertEqual(set(inventory(d)),{'5','2'})
        del ds[1]['inventory']
        self.assertFalse(inventory(d))
        ds[1].update(inventory=grid,rank=2)
        self.assertFalse(inventory(d))

    def test_ingress(self):
        entry=host.read(self.q/'manifest18.json')['2']
        x={'schema':'field-facts-18','model':'q4','kit':host.verify(self.q),'run':'cpu','rows':{
             '2':{'version':entry['version'],'evidence_sha256':'a'*64,'facts':{'blocked':{'cause':'no site'}}}}}
        line=package(x)
        got=one(self.bundle,line)
        self.assertEqual(got['observed'],[])
        self.assertFalse(got['qualification_granted'])
        self.assertEqual(got['rows']['2']['status'],'BLOCKED')
        with self.assertRaisesRegex(ValueError,'FACT_HASH'):one(self.bundle,line.replace(b'no site',b'bad site'))
        for case in ['kit','version']:
            corrupt=copy.deepcopy(x)
            (corrupt if case=='kit' else corrupt['rows']['2'])[case]='0'*64
            with self.assertRaises(ValueError):one(self.bundle,package(corrupt))
        for bad in ([],[dict(rank=1,pid=2)]*2,[dict(rank=1,pid=3),dict(rank=0,pid=1)]):
            with self.assertRaises(ValueError):rankset(bad,{0:1,1:2})

if __name__=='__main__':unittest.main()
