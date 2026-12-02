import copy,tempfile,unittest
from pathlib import Path
from tools.effect_raw_report import assemble,write
from tools.effect_raw import token_sha


class Report(unittest.TestCase):
    def inputs(self):
        workers=[]
        for rank in (0,1):
            phases=[]
            for phase in ('baseline','repeat1','fault','fault_tf','off','health'):
                row=dict(logical_request='p1',position=0,rank=rank,owner='owner')
                if phase!='baseline':row['statistics']=dict(same_prefix=True,kl_base_fault=0.,full_logits_persisted=False)
                phases.append(dict(phase=phase,teacher_forcing=phase=='fault_tf',hidden=[dict(sha256='a'*64)],logits=[row],samples=[dict(logical_request='p1',position=0,natural_sample_token_id=4)]))
            workers.append(dict(rank=rank,owner='owner',full_logits_persisted=False,retained_tensor_bytes=0,references={'p1':dict(token_ids=[4],sha256=token_sha([4]))},phases=phases))
        return dict(mechanism='18.api_half',owner='owner',implementation_sha256='a'*64,deployment_sha256='b'*64,workers=workers,
            question_manifest=dict(questions=[dict(id='P1')]),answers=[dict(question_id='P1',logical_request='p1',base_text='4',fault_text='4',answer_review=dict(label='MATCHES_FIXED_ANSWER'))])

    def test_owner_report_has_generation_stats_and_exclusive_write(self):
        out=assemble(**self.inputs());self.assertEqual(out['generation'][0]['text_match_ratio'],1)
        self.assertFalse(out['qualification_granted'])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'EFFECT-RAW.json';result=write(p,out);self.assertEqual(p.stat().st_size,result['bytes'])
            with self.assertRaises(FileExistsError):write(p,out)

    def test_missing_phase_prefix_and_rank_cannot_be_registered_as_complete(self):
        for kind in ('phase','prefix','rank','vector'):
            data=self.inputs();w=data['workers'][1]
            if kind=='phase':w['phases'].pop()
            elif kind=='prefix':w['phases'][3]['logits'][0]['statistics']['same_prefix']=False
            elif kind=='rank':w['phases'][3]['logits'][0]['rank']=0
            else:w['phases'][3]['logits'][0]['statistics']['full_vector']=[1.,2.]
            with self.subTest(kind=kind),self.assertRaises(ValueError):assemble(**data)
