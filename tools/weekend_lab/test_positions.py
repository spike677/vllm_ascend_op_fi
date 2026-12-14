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
    def test_positions_dont_mask_each_other(self):
        from dcatpfi_tools.records import selected_trial
        with tempfile.TemporaryDirectory() as tmp:
            db=CapabilityRecords(Path(tmp)/'db.json','scope',deployment())
            n='generic.activation.zero'
            rows=[generic(k,True,None,True) for k in ('a','b','c')]
            forecast=evaluate(rows)
            db.recognize(n,conditions=rows[0]['checks'],sites=rows,cost='只改映射',
                         source='e'*64,forecast=forecast,reason='probe')
            self.assertRaisesRegex(Refusal,'ADMIN_TRIAL_REQUIRED',db.require_enable,n)
            self.assertIn('未验证',db.display(name=n)[1])
            def record(site,ok,sha):
                workers=[dict(rank=i,site=site,opened=True,read=ok,restored=True,
                         writes=1,reads=int(ok),changed=1,effect=False,failed=int(not ok)) for i in (0,1)]
                db.validate(n,workers,evidence=sha*64,origin='BLUE',site=site)
            self.assertRaisesRegex(Refusal,'UNPLANNED_SITE',record,'d',True,'a')
            record('a',True,'a')
            record('b',False,'b')
            self.assertEqual(db.require_enable(n),'a')
            self.assertEqual(selected_trial(db.rows()[n])['site'],'a')
            self.assertIn('b · 未通过',[line.strip() for line in db.display(name=n)])
            record('a',False,'c')
            self.assertRaises(Refusal,db.require_enable,n)
            self.assertTrue(db.rows()[n]['first_failure'])

    def test_no_matcher_has_no_fictitious_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=CapabilityRecords(Path(tmp)/'db.json','scope',deployment())
            n='generic.activation.zero'
            empty=dict(state='NO_MATCHER',sites=[],trials=[],candidate=False)
            def put(forecast):
                db.recognize(n,conditions={},sites=[],cost='待核',reason='missing',source='f'*64,forecast=forecast)
            self.assertRaisesRegex(Refusal,'ABSENCE_EVIDENCE',put,dict(empty,state='NOT_APPLICABLE'))
            put(empty)
            self.assertEqual(db.rows()[n]['prediction']['conditions'],{})
            self.assertRaises(Refusal,db.require_enable,n)

    def test_overlaps(self):
        from address_ranges import overlap
        class T:
            device=0
            def __init__(self,offset,shape,strides):
                self.offset=offset
                self.shape=shape
                self.strides=strides
            def stride(self):return self.strides
            def numel(self):
                import math
                return math.prod(self.shape)
            def untyped_storage(self):return T(0,(),())
            def element_size(self):return 2
            def data_ptr(self):return 100+2*self.offset
        matrix=T(0,(4,8),(8,1))
        row=T(8,(8,),(1,))
        self.assertTrue(overlap(matrix,row))
        self.assertTrue(overlap(T(0,(8,4),(1,8)),row))
        self.assertFalse(overlap(T(16,(8,),(1,)),row))
        self.assertFalse(overlap(T(0,(8,),(2,)),T(1,(8,),(2,))))
        self.assertTrue(overlap(T(7,(2,),(1,)),row))
        self.assertIsNone(overlap(T(0,(4097,),(2,)),row))
        self.assertFalse(overlap(T(10,(0,),(1,)),row))
        row.device=1
        self.assertFalse(overlap(matrix,row))

    def test_dummy(self):
        with tempfile.TemporaryDirectory() as t:
            ident=deployment()
            ident['launch']['arguments']=['--load-format','dummy']
            db=CapabilityRecords(Path(t)/'d','slot',ident)
            n='generic.activation.zero'
            db.recognize(n,conditions=generic('x',True,True,True)['checks'],cost='只改映射',reason='test',source='f'*64)
            self.assertIn('静态满足',db.display()[1])
            ws=[dict(rank=i,opened=True,read=True,restored=True,writes=1,reads=1,failed=0,changed=1,effect=True) for i in (0,1)]
            db.validate(n,ws,evidence='e'*64,origin='BLUE')
            self.assertIsNone(db.rows()[n]['attempts'][-1]['workers'][0]['effect'])
            self.assertIn('只改映射 | 小样实测 | 开发试验扩展',db.display()[1])
            self.assertNotIn('输出变化',db.display()[1])
            self.assertRaises(Refusal,db.validate,n,ws,evidence='a'*64,origin='BLUE',dcat_receipts={'inject':'a'*64})

    def test_precheck(self):
        import runpy
        api=runpy.run_path(str(Path(__file__).resolve().parents[2]/'docs/precision-fault-injection/package-tools/check_environment.py'))
        cfg=dict(architecture='arm64',driver='a',firmware='b',CANN='c',native_sha256={})
        actual=dict(torch=('2.0.0+empty','label'),package_content={k:'a'*64 for k in api['PACKAGES']})
        def status():return api['compare'](cfg,actual)[-1]['status']
        self.assertEqual(status(),'PENDING')
        cfg.update(torch='2.0.0',package_content=dict(actual['package_content']))
        self.assertEqual(status(),'MATCH')
        actual['package_content']['torch']='c'*64
        self.assertEqual(status(),'MISMATCH')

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
