import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from v2_development_plan import plan,flag,MODEL,MODEL_SHA,NORM_SHA,MLA_SHA,ROTARY_SHA,LINEAR_SOURCE


def sample(rank):
    flags={k:dict(present=True,value=v) for k,v in dict(use_async_scheduling=False,speculative_config=None,
        supports_mm_inputs=False,uses_mrope=False,enable_prompt_embeds=False).items()}
    return dict(rank=rank,authority_installed=False,permits_installed=False,injection_performed=False,model_tensors_read=False,
        identity=dict(tp=2,eager=True),inventory=dict(model_class=MODEL,runtime=dict(
            runner_class='vllm_ascend.worker.model_runner_v1.NPUModelRunner',runner_flags=flags,
            sources={'vllm.model_executor.models.deepseek_v2':dict(sha256=MODEL_SHA),
                     'vllm_ascend.ops.rotary_embedding':dict(sha256=ROTARY_SHA)}),
            implementations={'norm.AscendRMSNorm':dict(sha256=NORM_SHA),'mla.AscendMLAImpl':dict(sha256=MLA_SHA),
                'vllm.model_executor.layers.linear.ColumnParallelLinear':dict(sha256=LINEAR_SOURCE['vllm.model_executor.layers.linear'])},
            modules=[dict(path='real.norm',type='norm.AscendRMSNorm'),
                     dict(path='real.attention',type='Attention',objects=dict(impl='mla.AscendMLAImpl'),
                          implementation_flags={k:dict(present=True,value=v) for k,v in dict(use_mla_rope=True,fa_quant_layer=False,speculative_config=None).items()}),
                     dict(path='real.proj',type='vllm.model_executor.layers.linear.ColumnParallelLinear')]))


class V2PlanTests(unittest.TestCase):
    def test_two_rank_observations_allow_only_three_development_candidates(self):
        r=plan([sample(0),sample(1)])
        self.assertEqual(r['approved_development_mechanisms'],['18.api_half','22.wrong_row','39.output_proxy'])
        self.assertFalse(r['qualification_granted']);self.assertFalse(r['registration_created'])
    def test_missing_flag_or_wrong_model_never_borrows_qwen_identity(self):
        for mutate in (lambda r:r['inventory']['runtime']['runner_flags'].pop('uses_mrope'),
                       lambda r:r['inventory'].update(model_class='Qwen')):
            rows=[sample(0),sample(1)];mutate(rows[1])
            self.assertEqual(plan(rows)['approved_development_mechanisms'],[])
    def test_changed_mla_bytes_close_22_and_39_without_closing_norm(self):
        rows=[sample(0),sample(1)];rows[1]['inventory']['implementations']['mla.AscendMLAImpl']['sha256']='0'*64
        self.assertEqual(plan(rows)['approved_development_mechanisms'],['18.api_half'])
    def test_rank_target_difference_is_not_silently_deduplicated(self):
        rows=[sample(0),sample(1)];rows[1]['inventory']['modules'][0]['path']='other.norm'
        self.assertNotIn('18.api_half',plan(rows)['approved_development_mechanisms'])
    def test_observed_false_requires_bool_and_present_field(self):
        self.assertFalse(flag({'x':dict(value=0,present=True)},'x',False))
        self.assertFalse(flag({'x':dict(value=False)},'x',False))
    def test_duplicate_rank_or_nonreadonly_record_rejected(self):
        with self.assertRaises(ValueError):plan([sample(0),sample(0)])
        rows=[sample(0),sample(1)];rows[1]['injection_performed']=True
        with self.assertRaises(ValueError):plan(rows)
    def test_ascend_subclass_requires_qualified_name_and_reviewed_source(self):
        rows=[sample(0),sample(1)]
        name='vllm_ascend.ops.linear.AscendColumnParallelLinear'
        for row in rows:
            row['inventory']['modules'][-1]['type']=name
            row['inventory']['implementations'][name]=dict(sha256=LINEAR_SOURCE['vllm_ascend.ops.linear'])
        self.assertIn('39.output_proxy',plan(rows)['approved_development_mechanisms'])
        rows[1]['inventory']['implementations'][name]['sha256']='0'*64
        self.assertNotIn('39.output_proxy',plan(rows)['approved_development_mechanisms'])
        for row in rows: row['inventory']['modules'][-1]['type']='plugin.AscendColumnParallelLinear'
        self.assertNotIn('39.output_proxy',plan(rows)['approved_development_mechanisms'])
    def test_explicit_subset_cannot_add_unreviewed_mechanism_or_bypass_missing_source(self):
        rows=[sample(0),sample(1)]
        result=plan(rows,['39.output_proxy'])
        self.assertEqual(result['approved_development_mechanisms'],['39.output_proxy'])
        self.assertEqual(result['requested_development_mechanisms'],['39.output_proxy'])
        rows[1]['inventory']['implementations'].pop('vllm.model_executor.layers.linear.ColumnParallelLinear')
        self.assertEqual(plan(rows,['39.output_proxy'])['approved_development_mechanisms'],[])
        for names in ([],['39.output_proxy']*2,['39.matmul_range']):
            with self.assertRaises(ValueError):plan(rows,names)


if __name__=='__main__':unittest.main()
