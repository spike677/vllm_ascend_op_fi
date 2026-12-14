import sys,unittest,tempfile
from pathlib import Path
from test_position_groups import sample
from v4_1214 import OUT
from dcatpfi_tools.position_cli import write,select
from dcatpfi_tools.position_review import propose,record
from dcatpfi_tools.position_single import run
from dcatpfi_tools.position_paths import router_sites
from dcatpfi_tools.records import sha_file
from dcatpfi_tools.position_adapter import development

class Local(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.facts=sample(2)
        self.name='b3.row19.accumulation_precision'
        for f in self.facts:
            f.update(detached=True,pid=300+f['rank'],params={'lm_head.weight':dict(
                module='lm_head',aliases=1,dtype='bfloat16',nz=False,shape=[16,32])},
                modules={'lm_head':dict(features={})},
                events={'lm_head':dict(calls=4,first=dict(dtype='bfloat16',shape=[1,16]),
                  last=dict(shape=[1,16]),dispatch_calls=4,consumer_calls=4,operator=['aten::mm'],consumer=['all_gather'])})
        self.actions=[]
    def call(self,action,value):
        self.actions.append((action,value))
        if action=='infer':return ['same']
        if action!='rpc':return True
        rows=[dict(rank=f['rank'],pid=f['pid'],name=self.name,site='lm_head.weight',boundary=['all_gather'],
            writes=1,changed=1,reads=1,failed=0,restored=value=='close') for f in self.facts]
        if value=='arm' and self.refuse:rows[1]['error']='refused'
        if value=='close' and self.uncertain:rows[1]['restored']=False
        return rows
    def exercise(self,refuse=False,uncertain=False):
        self.refuse,self.uncertain=refuse,uncertain
        p=self.root
        folder=p/'run'
        folder.mkdir()
        write(p/'facts',self.facts)
        write(p/'req',dict(prompt='sort',temperature=0,max_tokens=4))
        plan=propose(p/'facts',p/'req',OUT/'development-rules.json','lm_head')
        write(p/'plan',plan)
        spec=select(plan['rows'],self.name,'lm_head',None,'weight',0,self.facts)
        spec.update(plan_sha256=sha_file(p/'plan'),request_sha256=sha_file(p/'req'))
        result=run(spec,self.facts,self.call,lambda k,v:write(folder/(k+'.json'),v))
        write(folder/'result.json',result)
        write(folder/'hashes.json',{f.name:sha_file(f) for f in folder.glob('*.json')})
        self.assertFalse(record(folder,p/'plan',p/'facts')['qualification_granted'])
        (folder/'close.json').write_bytes(b'[]')
        self.assertRaisesRegex(ValueError,'CHANGED_ORIGINAL',record,folder,p/'plan',p/'facts')
    def test_local(self):self.exercise()
    def test_refuse(self):
        self.assertRaisesRegex(ValueError,'TRIAL_FAILED',self.exercise,True)
        self.assertIn(('rpc','close'),self.actions)
    def test_quarantine(self):
        self.assertRaisesRegex(ValueError,'RECOVERY_REQUIRED',self.exercise,True,True)
        self.assertEqual(self.actions[-1],('rpc','close'))
    def test_partial(self):
        del self.facts[0]['events']['lm_head']
        x=development(self.facts,{'test':[['calls','min',1]]})['test']
        self.assertEqual(x['state'],'OWNERSHIP_REVIEW')
        self.assertFalse(x['shared'])
        self.assertTrue(x['asymmetric']['lm_head'][1]['seen'])
    def test_router(self):
        for hashed,internal,count in ((None,False,0),(True,False,0),(False,True,0),(False,False,1)):
            r=dict(modules={'m':dict(features=dict(hash_routing=hashed,internal_router=internal,children=['gate','experts']))},
                   events={'m.gate':dict(operator=['aten::mm'],dispatch_calls=1)})
            self.assertEqual(len(router_sites(r)),count)
