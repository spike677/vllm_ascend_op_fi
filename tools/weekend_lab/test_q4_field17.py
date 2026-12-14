import unittest
from q4_field17 import PIN,IMAGE,BLUE_MODEL,options,inspect_state,crosscheck,artifacts

class Field(unittest.TestCase):
    def setUp(self):
        self.cmd=['--model','/model','--tensor-parallel-size=2','--max-num-seqs','1']
        self.ins=dict(Id='fixture',State=dict(Running=True,StartedAt=55),Image=PIN,Config=dict(Image=IMAGE))
        self.devs=['/dev/davinci0','/dev/davinci1']
        self.host=inspect_state(self.ins,dict(Id=PIN),self.cmd,self.devs,BLUE_MODEL)
        self.workers=[dict(rank=i,pid=200+i,tp=[0,1],tp_rank=i,ep_enabled=False,ep=[i],
            model_artifact_manifest_sha256=BLUE_MODEL,hardware='fixture',device=self.devs[i],idle=True) for i in range(2)]
        self.pin=dict(host=self.host,workers=self.workers)
    def test_tp2(self):
        self.assertFalse(crosscheck(self.host,self.workers[::-1],self.pin)['qualification_granted'])
        self.assertFalse(self.host['qualification_granted'])
    def test_image(self):
        for ins,ref in [(self.ins,'sha256:'+'0'*64),(dict(self.ins,Image='other'),PIN)]:
            with self.assertRaises(ValueError):inspect_state(ins,dict(Id=ref),self.cmd,self.devs,BLUE_MODEL)
    def test_identity(self):
        for field in ['model_artifact_manifest_sha256','started','container_id','launch','devices']:
            with self.assertRaises(ValueError):crosscheck(dict(self.host,**{field:None}),self.workers,self.pin)
        for k in ['hardware','rank','pid','ep','tp','device','idle','model_artifact_manifest_sha256']:
            with self.assertRaises((TypeError,ValueError)):crosscheck(self.host,[self.workers[0],dict(self.workers[1],**{k:None})],self.pin)
        with self.assertRaises(ValueError):crosscheck(self.host,self.workers[:1],self.pin)
    def test_args(self):
        for added in [['-tp','2'],['--enable-expert-parallel=false'],['--enable-expert-parallel','--no-enable-expert-parallel'],['--model']]:
            with self.assertRaises(ValueError):options(self.cmd+added)
        self.assertTrue(options(self.cmd+['--enable-expert-parallel'])['ep'])
    def test_weights(self):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'config.json').write_text('{}')
            with self.assertRaises(ValueError):artifacts(root)
            f=root/'x.safetensors'
            f.write_bytes(b'control')
            a=artifacts(root)
            f.write_bytes(b'changed')
            self.assertNotEqual(a,artifacts(root))

    def test_pid_resolution(self):
        from q4_field17 import associate
        smi='| 4 0 | 801 | worker | 14000 | NA |\n| 2 0 | 803 | worker | 14000 | NA |'
        lookup={801:201,803:200}
        rows=associate(self.workers,lookup,smi)
        self.assertEqual([r['device'] for r in rows],['/dev/davinci2','/dev/davinci4'])
        for s in ['',smi+smi,smi.splitlines()[0]]:
            with self.assertRaises(ValueError):associate(self.workers,lookup,s)
