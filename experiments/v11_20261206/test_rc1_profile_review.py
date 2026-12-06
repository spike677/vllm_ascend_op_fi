import base64,copy,hashlib,json,tempfile,unittest
from pathlib import Path
from rc1_profile_review import request,batch_frames,expected_inputs
from batch_request_ids import INPUT_PROCESSOR_SHA256


class ProfileReviewTests(unittest.TestCase):
    def test_replaying_one_question_eight_times_is_not_suite_coverage(self):
        questions=['q'+str(i) for i in range(8)]
        req=dict(messages=[dict(content=[dict(type='text',text='q0')])])
        expected_inputs(req,'vision',questions,0)
        with self.assertRaisesRegex(ValueError,'QUESTION_CHANGED'):expected_inputs(req,'vision',questions,1)
        with self.assertRaisesRegex(ValueError,'QUESTION_CHANGED'):expected_inputs(dict(prompt=['q0']*8),'b8',questions,0)

    def fixture(self,p,profile):
        count=8 if profile=='b8' else 1
        ids=['cmpl-r-'+str(i)+'-abcdef01' for i in range(8)] if count==8 else ['chatcmpl-r']
        req=dict(request_id='r',max_tokens=4,temperature=0,seed=42)
        image=b'actual fixed image bytes';sha=hashlib.sha256(image).hexdigest()
        if profile=='b8':req['prompt']=['q'+str(i) for i in range(8)]
        else:req['messages']=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(image).decode()))])]
        choices=[dict(index=i,text='t'+str(i),token_ids=[1,2,3,4],finish_reason='length') for i in range(count)]
        if profile=='vision':choices=[dict(index=0,message=dict(content='image answer'),finish_reason='length')]
        doc=dict(request=req,response=dict(choices=choices,usage=dict(completion_tokens=4*count)),seconds=1)
        step=dict(request_row_join=True,logits_sha256='a'*64,nan=0,posinf=0,neginf=0)
        evidence=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(requests={rid:[dict(step) for _ in range(4)] for rid in ids})) for r in (0,1)])
        self.save(p,doc,evidence)
        (p/'x-request-join.json').write_text(json.dumps(dict(source_sha256=INPUT_PROCESSOR_SHA256,choice_index_to_actual_id=dict(enumerate(ids)))))
        return doc,evidence,sha,ids

    def save(self,p,doc,evidence):
        (p/'x.json').write_text(json.dumps(doc));(p/'x-evidence.json').write_text(json.dumps(dict(response=evidence)))

    def test_batch_choice_order_has_explicit_id_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);doc,evidence,_,ids=self.fixture(p,'b8')
            doc['response']['choices'].reverse();self.save(p,doc,evidence)
            proof=request(p,'x',[0,1],'b8')
            self.assertEqual([c['index'] for c in proof['choices']],list(range(8)))
            self.assertEqual(proof['ids'],set(ids));self.assertEqual(proof['request_count'],8)
            for bad in ('missing_choice','wrong_total','wrong_steps','rank_hash'):
                a,b=copy.deepcopy(doc),copy.deepcopy(evidence)
                if bad=='missing_choice':a['response']['choices'].pop()
                if bad=='wrong_total':a['response']['usage']['completion_tokens']=4
                if bad=='wrong_steps':b['ranks'][0]['value']['requests'][ids[0]].pop()
                if bad=='rank_hash':b['ranks'][1]['value']['requests'][ids[0]][0]['logits_sha256']='b'*64
                self.save(p,a,b)
                with self.subTest(bad=bad),self.assertRaises(ValueError):request(p,'x',[0,1],'b8')

    def test_visual_actual_image_and_full_logits_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);doc,evidence,sha,_=self.fixture(p,'vision')
            proof=request(p,'x',[0,1],'vision',image_sha256=sha)
            self.assertEqual(proof['choices'][0]['text'],'image answer')
            with self.assertRaisesRegex(ValueError,'IMAGE_IDENTITY'):request(p,'x',[0,1],'vision',image_sha256='0'*64)
            evidence['ranks'][0]['value']['requests']['chatcmpl-r'][0]['request_row_join']=False
            self.save(p,doc,evidence)
            with self.assertRaisesRegex(ValueError,'FULL_LOGITS'):request(p,'x',[0,1],'vision',image_sha256=sha)

    def test_batch_scheduler_proves_owner_and_real_shared_consumption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ids=['r'+str(i) for i in range(8)]
            owner=dict(owner='o',generation=1,recipe_sha256='f'*64)
            enabled={r:dict(value=owner) for r in (0,1)}
            rows=[dict(rank=r,ok=True,value=dict(frames=[dict(rank=r,sequence=1,scheduled={rid:1 for rid in ids},target_count_delta=[[1,1,0]],**owner)],complete=True,dropped=0,next_cursor=None)) for r in (0,1)]
            def save():(p/'frames-0.json').write_text(json.dumps(dict(response=dict(exit_code=0,ranks=rows))))
            save();self.assertEqual(batch_frames(p,[0,1],enabled,[ids])[0]['max_actual_batch'],8)
            rows[0]['value']['frames'][0]['owner']='foreign';save()
            with self.assertRaisesRegex(ValueError,'FRAME_OWNER'):batch_frames(p,[0,1],enabled,[ids])
            rows[0]['value']['frames'][0]['owner']='o';rows[1]['value']['frames'][0]['target_count_delta']=[[1,0,0]];save()
            with self.assertRaisesRegex(ValueError,'CONSUMER'):batch_frames(p,[0,1],enabled,[ids])
