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
    def compute_sample_logits(self,x):return x
    compute_sample_logits.__module__='vllm.v1.worker.gpu.model_states.interface';compute_sample_logits.__qualname__='ModelState.compute_sample_logits'
    state=type('AscendModelState',(),{'__module__':'vllm_ascend.worker.v2.model_states.default','compute_sample_logits':compute_sample_logits})()
    state.model=model
    cfg=NS(parallel_config=NS(pipeline_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),speculative_config=None)
    runner=NS(vllm_config=cfg,batch_sharder=None,model_state=state)
    registry=NS(source=lambda obj:None,rules={'profile':image})
    return registry,model,runner,group,NS(enable_reduce_sample=False)


def run(values):
    r,m,w,g,c=values;check(r,m,w,tp_group=g,ascend_config=c,state_resolver=lambda cfg,model:type(w.model_state))


class Tests(unittest.TestCase):
    def test_standard_head_accepts_only_actual_tp_reduce_group(self):
        v=fixture('qwen4');r,m,w,g,c=v
        m.lm_head.output_reduce_group=g;run(v)
        m.lm_head.output_reduce_group=NS(world_size=g.world_size,rank_in_group=g.rank_in_group)
        with self.assertRaisesRegex(UnreviewedPath,'COMPOSED_HEAD'):run(v)
        m.lm_head.output_reduce_group=g;m.lm_head.token_exchange_group=g
        with self.assertRaisesRegex(UnreviewedPath,'COMPOSED_HEAD'):run(v)
        m.lm_head.token_exchange_group=None;m.lm_head.output_gather_group=g
        with self.assertRaisesRegex(UnreviewedPath,'COMPOSED_HEAD'):run(v)

    def test_wrapped_model_state_uses_outer_model_identity(self):
        from fault_injection.b3.head_protocol import check_wrapped
        for image in ('026','qwen4'):
            r,m,w,g,c=fixture(image)
            class Language:
                def compute_logits(self,x):return x
            class Wrapper:
                def compute_logits(self,x):return self.language_model.compute_logits(x)
            language=Language();language.__dict__.update(m.__dict__)
            wrapper=Wrapper();wrapper.language_model=language;r.model=wrapper
            w.model_state=type('AscendMambaHybridModelState',(type(w.model_state),),{'__module__':'vllm_ascend.worker.v2.model_states.mamba_hybrid'})();w.model_state.model=wrapper
            check_wrapped(r,language,w,tp_group=g,ascend_config=c,state_resolver=lambda cfg,model:type(w.model_state))
            if image=='qwen4':
                w.model_state.model=language
                with self.assertRaisesRegex(UnreviewedPath,'MODEL_STATE_BINDING'):check_wrapped(r,language,w,tp_group=g,state_resolver=lambda cfg,model:type(w.model_state))

    def test_wrapper_child_and_instance_override_refused(self):
        from fault_injection.b3.head_protocol import check_wrapped
        r,m,w,g,c=fixture('qwen4')
        class Language:
            def compute_logits(self,x):return x
        class Wrapper:
            def compute_logits(self,x):return self.language_model.compute_logits(x)
        language=Language();language.__dict__.update(m.__dict__);outer=Wrapper();outer.language_model=language;r.model=outer;w.model_state=type('AscendMambaHybridModelState',(type(w.model_state),),{'__module__':'vllm_ascend.worker.v2.model_states.mamba_hybrid'})();w.model_state.model=outer
        outer.language_model=m
        with self.assertRaisesRegex(UnreviewedPath,'WRAPPER_CHILD'):check_wrapped(r,language,w,tp_group=g,state_resolver=lambda cfg,model:type(w.model_state))
        outer.language_model=language;outer.compute_logits=lambda x:x
        with self.assertRaisesRegex(UnreviewedPath,'WRAPPER_CALLABLE'):check_wrapped(r,language,w,tp_group=g,state_resolver=lambda cfg,model:type(w.model_state))

    def test_equal_bf16_head_dtype_keeps_direct_projection(self):
        import torch
        for image in ('026','qwen4'):
            v=fixture(image);v[1].logits_processor.head_dtype=torch.bfloat16
            v[2].vllm_config.model_config=NS(dtype=torch.bfloat16);run(v)
            for dtype in (torch.float16,torch.float32,None):
                v[2].vllm_config.model_config.dtype=dtype
                with self.assertRaisesRegex(UnreviewedPath,'DIRECT_PROJECTION'):run(v)

    def test_both_reviewed_branches(self):
        for image in ('026','qwen4'):run(fixture(image))
    def test_factory_or_logits_override_rejected(self):
        r,m,w,g,c=fixture('qwen4')
        with self.assertRaisesRegex(UnreviewedPath,'FACTORY_CHANGED'):
            check(r,m,w,tp_group=g,state_resolver=lambda cfg,model:object)
        w.model_state.compute_sample_logits=lambda x:x
        with self.assertRaisesRegex(UnreviewedPath,'LOGITS_OVERRIDE'):
            check(r,m,w,tp_group=g,state_resolver=lambda cfg,model:type(w.model_state))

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
