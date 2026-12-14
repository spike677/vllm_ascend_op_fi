import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from match_positions import generic,component,evaluate,NO,YES,UNKNOWN,candidates,match
from dcatpfi_tools.records import CapabilityRecords,Refusal
from dcatpfi_tools.frozen_identity import content_identity

def deployment():
    return dict(package_content={'vllm':'a'*64},model_config_sha256='b'*64,
                image_sha256='c'*64,adapter_sha256='d'*64,launch={'tp':2})

class Tests(unittest.TestCase):
    def test_unknown(self):
        self.assertEqual(evaluate([component('n',True)])['state'],UNKNOWN)
        self.assertFalse(evaluate([component('n',False)])['candidate'])
        self.assertRaises(ValueError,match,{},[dict(rank=0)],2)
    def test_independent(self):
        a=evaluate([generic('missing',False,None,True),generic('ok',True,True,True)])
        self.assertEqual((a['state'],a['selected']),(YES,'ok'))
    def test_dtype(self):
        tensor=dict(local='weight',module='x',aliases=1,offset=0,contiguous=True,nz=False,device='npu',storage=16,dtype='int8')
        w=dict(events={'x':{'calls':1}},params={'x.weight':tensor})
        for mode in ('bitflip_sign','random','zero','precision'):
            self.assertEqual(candidates('generic.weight.'+mode,'x',[w])['candidate'],mode!='precision')
    def test_labels(self):
        v={'vllm':'a'*64}
        self.assertEqual(content_identity(v,v,versions={'vllm':'0.26.0+empty'})['state'],'MATCH')
        self.assertEqual(content_identity(v,{})['state'],'PENDING')
        self.assertEqual(content_identity(v,{'vllm':'b'*64})['state'],'MISMATCH')
    def test_link(self):
        from capability_1214 import import_yellow,parse,TP,LOGITS
        from test_receipt import TestText
        text=TestText().make()
        with tempfile.TemporaryDirectory() as tmp:
            db=CapabilityRecords(Path(tmp)/'db.json','a3',dict(deployment(),launch={'tp':8,'ep':8}))
            for n,site in [(TP,component('tp',True)),(LOGITS,generic('logits',None,True,True))]:
                db.recognize(n,conditions=site['checks'],reason='CPU',source='a'*64)
            link=dict(model='v4',deployment_sha256=db.key,evidence_sha256=parse(text)['evidence'],verified=True)
            self.assertRaises(Refusal,import_yellow,db,text,dict(link,verified=False))
            self.assertRaises(Refusal,import_yellow,db,text,dict(link,deployment_sha256='c'*64))
            self.assertEqual(import_yellow(db,text,link)['status'],'REVIEW_REQUIRED')
            self.assertEqual(len(db.rows()[TP]['attempts'][0]['workers']),8)
            self.assertFalse(db.proposal(LOGITS)['qualification_granted'])

    def test_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'records.json'
            def make(**kw):return CapabilityRecords(path,'x',dict(deployment(),**kw))
            db=make()
            n='generic.activation.zero'
            db.recognize(n,conditions=generic('x',True,None,True)['checks'],reason='test',source='e'*64)
            self.assertRaises(Refusal,db.proposal,n)
            workers=[dict(rank=i,opened=True,read=True,restored=True,writes=1,reads=1,failed=0,changed=1,effect=False) for i in (0,1)]
            db.validate(n,workers[:1],evidence='b'*64,origin='BLUE')
            self.assertIn('rank1',db.display()[1])
            db.validate(n,workers,evidence='c'*64,origin='BLUE')
            self.assertFalse(db.proposal(n)['qualification_granted'])
            self.assertEqual(make(versions={'vllm':'0.32.0+empty'}).rows()[n]['first_failure']['missing'],[1])
            db.observe(n,dict(action='clean',exit_code=5))
            db.observe(n,dict(action='inject',exit_code=0))
            self.assertRaises(Refusal,db.proposal,n)
            self.assertFalse(make(image_sha256='e'*64).rows())
if __name__=='__main__':unittest.main()
