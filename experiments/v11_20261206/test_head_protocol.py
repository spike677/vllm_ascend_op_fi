import unittest
from types import SimpleNamespace as NS
from fault_injection.b3.head_protocol import check
from fault_injection.b3.unreviewed_path import UnreviewedPath


def fixture(image='026'):
    group=NS(world_size=2,rank_in_group=0)
    method=type('UnquantizedEmbeddingMethod',(),{'__module__':'vllm.model_executor.layers.vocab_parallel_embedding'})()
    head=NS(quant_method=method,weight=NS(dtype='torch.bfloat16'),tp_size=2,tp_rank=0,comm_group=group,parallel_mode=NS(name='STANDARD'))
    processor=NS(logits_as_input=False,head_dtype=None,soft_cap=None,scale=1.,use_all_gather=True)
    model=NS(lm_head=head,logits_processor=processor,config=NS(tie_word_embeddings=False))
    state=type('DefaultModelState',(),{'__module__':'vllm.v1.worker.gpu.model_states.default','compute_sample_logits':lambda self,x:x})()
    state.model=model
    cfg=NS(parallel_config=NS(pipeline_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),speculative_config=None)
    runner=NS(vllm_config=cfg,batch_sharder=None,model_state=state)
    registry=NS(source=lambda obj:None,rules={'profile':image})
    return registry,model,runner,group,NS(enable_reduce_sample=False)


def run(values):
    r,m,w,g,c=values;check(r,m,w,tp_group=g,ascend_config=c)


class Tests(unittest.TestCase):
    def test_both_reviewed_branches(self):
        for image in ('026','qwen4'):run(fixture(image))
    def test_processor_shortcuts_rejected(self):
        for key,value in [('logits_as_input',True),('head_dtype','fp32'),('soft_cap',2.),('scale',.5),('use_all_gather',False)]:
            with self.subTest(key=key):
                v=fixture();setattr(v[1].logits_processor,key,value)
                with self.assertRaises(UnreviewedPath):run(v)
    def test_shard_and_group_are_actual(self):
        for key,value in [('tp_size',4),('tp_rank',1),('comm_group',object())]:
            v=fixture();setattr(v[1].lm_head,key,value)
            with self.assertRaises(UnreviewedPath):run(v)
    def test_model_state_and_composed_head_rejected(self):
        for mutation in ('foreign_model','foreign_state','batch_sharder','composed_group','fine_grained'):
            v=fixture('qwen4');r,m,w,g,c=v
            if mutation=='foreign_model':w.model_state.model=object()
            if mutation=='foreign_state':w.model_state=object()
            if mutation=='batch_sharder':w.batch_sharder=object()
            if mutation=='composed_group':m.lm_head.output_gather_group=object()
            if mutation=='fine_grained':m.lm_head.parallel_mode.name='FINE_GRAINED'
            with self.assertRaises(UnreviewedPath):run(v)
    def test_representation_and_reduce_sample_rejected(self):
        for mutation in ('quant','dtype','tied','reduce'):
            v=fixture();r,m,w,g,c=v
            if mutation=='quant':m.lm_head.quant_method=object()
            if mutation=='dtype':m.lm_head.weight.dtype='torch.int8'
            if mutation=='tied':m.config.tie_word_embeddings=True
            if mutation=='reduce':c.enable_reduce_sample=True
            with self.assertRaises(UnreviewedPath):run(v)
    def test_source_or_parallel_change_rejected(self):
        v=fixture();v[2].vllm_config.parallel_config.decode_context_parallel_size=2
        with self.assertRaisesRegex(UnreviewedPath,'PARALLEL'):run(v)
        v=fixture()
        def deny(_):raise UnreviewedPath('changed_source')
        v[0].source=deny
        with self.assertRaisesRegex(UnreviewedPath,'changed_source'):run(v)


if __name__=='__main__':unittest.main()
