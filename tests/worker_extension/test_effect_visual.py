import copy,hashlib,unittest
from types import SimpleNamespace as N
from tools.effect_raw import canonical
from tools.effect_visual import logical_request,feature_content_identity
from tools.effect_raw_hits import ProductHitReader
from tools.effect_consistency import review_three
import test_effect_consistency as consistency_fixture
from product_http_probe import visual_effect_payload


class Visual(unittest.TestCase):
    def test_remaining_eight_visual_variants_use_same_three_cycle_bridge(self):
        import os
        from unittest.mock import patch
        from launcher import CASES
        from wave_quant import variants,mechanism_name
        from tools.effect_visual_runner import fixture_images
        names=[]
        for case in ('wave_vision','wave_visual_more','wave_conv20','wave_approved_vision'):
            self.assertEqual(CASES['effect_'+case],CASES[case])
            with patch.dict(os.environ,DCAT_JOB_CASE='effect_'+case):
                names.extend(mechanism_name(v) for v,_,_ in variants())
        from dcatpfi_tools.effect_modalities import VISUAL_PREFILL_MECHANISMS
        self.assertEqual(set(names),set(VISUAL_PREFILL_MECHANISMS)-{'17.spatial_padding'})
        images,ids=fixture_images();self.assertEqual(len(images),3)
        self.assertEqual(len({i['pixel_sha256'] for i in ids}),3)
        self.assertEqual(fixture_images(),(images,ids))

    def test_actual_image_content_stable_across_request_cache_ids(self):
        import torch
        from tools.effect_raw_observer import ModelEffectObserver
        f=N(identifier='request1-image0',modality='image',data={
            'pixel_values':N(data=torch.arange(12).reshape(1,12)),
            'image_grid_thw':N(data=torch.tensor([[1,2,2]]))})
        original=feature_content_identity(f);f.identifier='request2-image0'
        self.assertEqual(feature_content_identity(f),original)
        req=N(mm_features=[f],prompt_token_ids=[1,2],output_token_ids=[])
        runner=N(input_batch=N(req_ids=['r']),requests={'r':req})
        observer=ModelEffectObserver(runner,owner='o',rank=0);observer.begin('baseline')
        first=observer.identities(1)[0];f.identifier='request3-image0'
        second=observer.identities(1)[0]
        self.assertEqual(first['logical_request'],second['logical_request'])
        self.assertNotEqual(first['runtime_image_identifiers'],second['runtime_image_identifiers'])
        f.data['pixel_values'].data[0,0]=77
        self.assertNotEqual(feature_content_identity(f),original)
        del f.data['image_grid_thw']
        with self.assertRaisesRegex(ValueError,'PIXELS_AND_GEOMETRY'):feature_content_identity(f)
    def fixture(self):
        tokens=[1,2];images=['actual-image-hash'];logical=hashlib.sha256(canonical(dict(prompt=tokens,images=images))).hexdigest()
        choice=dict(api_request_id='chatcmpl-x',prompt_token_ids=tokens,image_identity=dict(pixel_sha256='a'*64,encoded_sha256='b'*64))
        row=dict(request_id='chatcmpl-x-0-random',logical_request=logical,image_identifiers=images)
        return choice,[dict(phase=dict(logits=[copy.deepcopy(row)])) for _ in (0,1)],logical

    def test_actual_api_worker_prompt_and_image_join(self):
        choice,phases,logical=self.fixture();self.assertEqual(logical_request(choice,phases),logical)
        for kind in ('api','image','prompt','rank','missing'):
            c,p,_=self.fixture()
            if kind=='api':c['api_request_id']='chatcmpl-other'
            elif kind=='image':p[1]['phase']['logits'][0]['image_identifiers']=['other-image']
            elif kind=='prompt':c['prompt_token_ids']=[3]
            elif kind=='rank':p.pop()
            else:c.pop('image_identity')
            with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'EFFECT_IMAGE'):logical_request(c,p)

    def test_teacher_forcing_has_real_image_but_no_api_sample_logprobs(self):
        p=visual_effect_payload('fixed question','data:image/png;base64,AA',dict(max_tokens=4,temperature=0,seed=42))
        self.assertNotIn('logprobs',p);self.assertNotIn('top_logprobs',p)
        self.assertTrue(p['return_token_ids']);self.assertIn('image_url',str(p['messages']))

    def record(self,owner):
        r=consistency_fixture.Consistency().record(owner);r['mechanism']='17.spatial_padding'
        for w in r['workers']:
            phase=w['phases'][0];w['references']={}
            for row in phase['logits']:
                row['image_identifiers']=['image'];w['references'][row['logical_request']]=dict(image_identifiers=['image'])
            o=phase['hit_observations'][0];o.update(execution_scope='VISUAL_ENCODER_PREFILL',image_identifiers=['image'])
            o['hits']=[h for h in o['hits'] if h['requests'][0]['generation_position']==0]
        return r

    def test_visual_prefill_hits_require_every_image_and_all_decode_logits(self):
        a,b=self.record('a'),self.record('b');self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for kind in ('hit','image','decode','scope'):
            c=copy.deepcopy(b);w=c['workers'][0];p=w['phases'][0]
            if kind=='hit':p['hit_observations'][0]['hits'].pop()
            elif kind=='image':p['logits'][-1]['image_identifiers']=['wrong']
            elif kind=='decode':p['logits'].pop()
            else:p['hit_observations'][0].pop('execution_scope')
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_reader_observes_real_encoder_feature_without_fabricating_decode_hits(self):
        site=N(events=[dict(site='patch',request_ids=['r'],eligible=True,applied=True)])
        session=N(site=site,visual=True,feature=N(identifier='image'))
        worker=N(_demoncat_worker_fault_runtime=N(_leases={'17.spatial_padding':N(provider=N(observer=N(session=session)))}))
        reader=ProductHitReader(worker,'17.spatial_padding');ids=[dict(request_id='r',logical_request='p',position=0,
            runtime_image_identifiers=['image'],image_identifiers=['input-content-sha'])]
        first=reader.read(ids);self.assertEqual(first['execution_scope'],'VISUAL_ENCODER_PREFILL')
        self.assertEqual(first['image_identifiers'],['input-content-sha']);ids[0]['position']=1
        self.assertEqual(reader.read(ids)['hits'],[])

    def test_batch_mismatch_has_no_noise_exemption(self):
        a,b=consistency_fixture.Consistency().record('a'),consistency_fixture.Consistency().record('b')
        a['mechanism']=b['mechanism']='quant.batch_shared_scale';c=copy.deepcopy(b)
        c['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
        result=review_three([a,b,c]);self.assertEqual(result['status'],'NOT_PASSED');self.assertIn('no noise exemption',result['comparison'])
