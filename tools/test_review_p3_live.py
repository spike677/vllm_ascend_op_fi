import copy,json,tempfile
from pathlib import Path
import unittest
from review_p3_live import review_positions,role_receipt,output_effect

class ReviewTests(unittest.TestCase):
    def fixture(self):
        bindings={'results':[{'rank':i,'ok':True,'value':{'targets':[{'site':'x'}]}} for i in range(2)]}
        reply=dict(exit_code=0,code='P3_ROLE_VALIDATED',recovery_proven=True,recovery_required=False,
            positions=[dict(rank=i,site='x',applied=1,consumed=1,failed=0,binding_progress='validated',
                reason=None,recovery_proven=True,guarded_nonowner=False,value_changed=True) for i in range(2)])
        return reply,bindings
    def test_real_coverage(self):
        r,b=self.fixture();self.assertEqual(review_positions(r,b,'quant'),2)
        r['positions'].pop()
        with self.assertRaisesRegex(AssertionError,'TARGET_COVERAGE'):review_positions(r,b,'quant')
    def test_failures_cannot_hide_in_pass_flag(self):
        for key,value in [('applied',0),('consumed',0),('failed',1),('value_changed',False),('recovery_proven',False)]:
            r,b=self.fixture();r['positions'][0][key]=value
            with self.assertRaises(AssertionError):review_positions(r,b,'quant')
    def test_kv_different_call_counts_require_full_raw_physical_proof(self):
        r,b=self.fixture();r['inject']={'ranks':[]}
        for position in r['positions']:
            position.update(applied=4,consumed=3)
            proof=dict(site='x',request_id='request',generation='g',consumer_reads=3,bytes=16,
                before_sha256='a'*64,restored_sha256='a'*64,boundary='ACTUAL_ENGINE_BEFORE_FREE')
            target=dict(name='x',applied=4,consumed=3,failed=0,effect=[dict(changed_elements=1)])
            r['inject']['ranks'].append(dict(rank=position['rank'],ok=True,value=dict(targets=[target],requests=['request'],
                kv_restore_proofs=[dict(proof) for _ in range(4)],kv_proof_records_total=4,kv_proof_records_dropped=0)))
        self.assertEqual(review_positions(r,b,'kv'),2)
        for field,value in [('consumer_reads',0),('restored_sha256','b'*64),('generation','other'),('request_id','foreign')]:
            bad=copy.deepcopy(r);bad['inject']['ranks'][0]['value']['kv_restore_proofs'][0][field]=value
            with self.assertRaises(AssertionError):review_positions(bad,b,'kv')
        for mode in ('missing','dropped','unchanged'):
            bad=copy.deepcopy(r);v=bad['inject']['ranks'][0]['value']
            if mode=='missing':v['kv_restore_proofs'].pop()
            if mode=='dropped':v['kv_proof_records_dropped']=1
            if mode=='unchanged':v['targets'][0]['effect']=[]
            with self.assertRaises(AssertionError):review_positions(bad,b,'kv')

    def test_kv_batch_proofs_are_counted_per_request_per_writer_frame(self):
        from review_kv_frames import check
        status={'requests':['a','b']};position=dict(rank=0,site='x',applied=2,consumed=2,failed=0)
        records=[dict(rank=i,frames=2,targets=[dict(name='x')],frame_records=[
            dict(sequence=1,scheduled={'a':4},target_count_delta=[[1,1,0]]),
            dict(sequence=2,scheduled={'a':1,'b':3},target_count_delta=[[1,1,0]])]) for i in (0,1)]
        proofs=[dict(request_id=r) for r in ('a','a','b')]
        check(records,status,position,proofs,(0,1))
        for mode in ('missing','duplicate','rank','count','sequence','no_frames'):
            rec=copy.deepcopy(records);p=copy.deepcopy(proofs)
            if mode=='missing':p.pop()
            if mode=='duplicate':p[2]['request_id']='a'
            if mode=='rank':rec[1]['frame_records'][1]['scheduled']={'a':2}
            if mode=='count':rec[0]['frame_records'][1]['target_count_delta']=[[0,1,0]]
            if mode=='sequence':rec[0]['frame_records'][1]['sequence']=1
            if mode=='no_frames':rec[0]['frame_records']=[]
            with self.subTest(mode=mode),self.assertRaises(AssertionError):check(rec,status,position,p,(0,1))

    def test_nonowner_only_weights(self):
        r,b=self.fixture();r['positions'][0].update(applied=0,guarded_nonowner=True,value_changed=False)
        self.assertEqual(review_positions(r,b,'weight'),2)
        with self.assertRaisesRegex(AssertionError,'INVALID_NONOWNER'):review_positions(r,b,'kv')

    def test_review_requires_actual_four_worker_set(self):
        r,b=self.fixture();members=(2,4,6,8)
        template=r['positions'][0]
        r['positions']=[dict(template,rank=i) for i in members]
        b['results']=[dict(rank=i,ok=True,value={'targets':[{'site':'x'}]}) for i in members]
        self.assertEqual(review_positions(r,b,'quant',members),4)
        b['results'].pop()
        with self.assertRaisesRegex(AssertionError,'BINDING_RANKS'):review_positions(r,b,'quant',members)

    def test_output_effect_aligns_choices_not_completion_order(self):
        r={'inject':{'verification':{
            'baseline':{'output':{'choices':[{'index':0,'text':'a'},{'index':1,'text':'b'}]}},
            'fault':{'output':{'choices':[{'index':1,'text':'b'},{'index':0,'text':'c'}]},'nonfinite':False}}}}
        result=output_effect(r)
        self.assertEqual(result['changed_answers'],1)
        self.assertIn('NOT_SCORED',result['task_correctness'])
        r['inject']['verification']['fault']['output']['choices'].append({'index':0,'text':'d'})
        with self.assertRaisesRegex(AssertionError,'DUPLICATE_CHOICE'):output_effect(r)

    def test_named_receipts_same_role_are_not_ambiguous_or_substituted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ('under','over'):(root/(name+'.json')).write_text(json.dumps(dict(role='norm',name=name)))
            path,value=role_receipt(root,dict(role='norm',internal_name='over'))
            self.assertEqual(value['name'],'over')
            with self.assertRaisesRegex(AssertionError,'AMBIGUOUS'):role_receipt(root,dict(role='norm'))
            with self.assertRaisesRegex(AssertionError,'AMBIGUOUS'):role_receipt(root,dict(role='norm',internal_name='missing'))

    def test_prearm_refusal_requires_exact_name_code_and_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'sampling.json'
            entry=dict(role='sampler',internal_name='sampling',exit_code=4,code='MISSING_ADAPTER')
            value=dict(exit_code=4,code='MISSING_ADAPTER',state_unchanged=True)
            path.write_text(json.dumps(value))
            self.assertEqual(role_receipt(root,entry)[0],path)
            for update in ({'state_unchanged':False},{'code':'OTHER'},{'exit_code':0}):
                path.write_text(json.dumps(dict(value,**update)))
                with self.assertRaisesRegex(AssertionError,'AMBIGUOUS'):role_receipt(root,entry)

if __name__=='__main__':unittest.main()
