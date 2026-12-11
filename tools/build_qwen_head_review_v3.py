"""Explicit Qwen wrapper -> language head -> gather -> runner sampler joins."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from generate_p3_framework_read_rules import IMAGES
from build_qwen_calibration_negatives_v3 import ROOT,DOC,OUT


def main():
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role'] in ('decoder.lm_head','decoder.logits')]
    for model in ('qwen38','qwen4'):
        results=[];raws={};records={}
        meta=ROOT/'.codex-tmp/p3-deployment-inputs-20261210'/('original' if model=='qwen38' else 'new_model')
        cfg=json.loads((meta/'config.json').read_bytes());quant=json.loads((meta/'quant_model_description.json').read_bytes())
        assert cfg['tie_word_embeddings'] is False and cfg['text_config']['tie_word_embeddings'] is False and quant['lm_head.weight']=='FLOAT'
        for image in (('026','qwen4') if model=='qwen38' else ('qwen4',)):
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            root=('vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if image=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration') if model=='qwen38' else 'vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration'
            language='vllm.model_executor.models.qwen3_5.Qwen3_5ForCausalLMBase' if model=='qwen38' else 'vllm.models.qwen4_exp.amd.model.Qwen4ExpForCausalLM'
            wrapper='vllm.model_executor.models.qwen3_vl.Qwen3VLForConditionalGeneration.compute_logits'
            processor='vllm.model_executor.layers.logits_processor.LogitsProcessor';ascend='vllm_ascend.ops.vocab_parallel_embedding.AscendLogitsProcessor'
            runner='vllm_ascend.worker.model_runner_v1.NPUModelRunner._sample' if image=='026' else 'vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample'
            symbols=[language+'.__init__',language+'.compute_logits',wrapper,processor+'.forward',processor+'._apply_head',processor+'._gather_logits',ascend+'._get_logits',ascend+'._get_logits_normal',runner]
            extra=[root,'vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration.__init__','vllm.model_executor.layers.vocab_parallel_embedding.UnquantizedEmbeddingMethod.apply']
            if model=='qwen4':extra+=['vllm.models.qwen4_exp.amd.model.Qwen4ExpForConditionalGeneration.__init__']
            if image=='qwen4':
                symbols+=['vllm.v1.worker.gpu.model_states.interface.ModelState.compute_sample_logits']
                extra+=['vllm_ascend.worker.worker.NPUWorker._make_model_runner']
            g=dict(root=root,image_digest=IMAGES[image],source_files={},classes=[],calls=[],data_flow=[])
            slices={s:calls(tree,s,IMAGES[image]) for s in symbols};g=compose(g,list(slices.values()))
            refs=[evidence(tree,s) for s in symbols+extra]
            if image=='qwen4':
                from head_state_source_v3 import references
                refs+=references(tree,model)
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            def one(method,callee):
                selected=[c for c in slices[method]['calls'] if c['callee']==callee]
                assert len(selected)==1,(image,model,method,callee,len(selected));return selected[0]
            matrix=one(processor+'._apply_head','lm_head.quant_method.apply');gather=one(ascend+'._get_logits_normal','self._gather_logits')
            projected=one(language+'.compute_logits','self.logits_processor');outer=one(wrapper,'self.language_model.compute_logits');sample=one(runner,'self.sampler')
            edges=[]
            for p,c,m,why in (
                (matrix,gather,{'local matrix logits':'_get_logits_normal.logits -> _gather_logits'},'The ordinary unquantized vocabulary shard enters standard TP gather before trim.'),
                (projected,outer,{'language logits':'outer compute_logits return'},'Inherited Qwen3VL wrapper returns the same language_model.compute_logits result, without an intermediate score transform.'),
                (outer,sample,{'outer logits return':'same-request sampler logits'},'V1 execute/sample retains the logits. V2 AscendMambaHybridModelState (Qwen3.8) or model-provided Qwen4ExpModelState inherits the same compute_sample_logits calling the outer model.compute_logits; therefore its model is the wrapper, not the inner language model.')):
                edges.append(dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs))
            spec=next(s for s in specs if s['image']==image and s['component']=='logits.vocabulary_shards')
            mappings=[dict(spec_consumer=spec['consumers'][0],calls=[gather['id']]),dict(spec_consumer=spec['consumers'][-1],calls=[outer['id'],sample['id']])]
            if image=='qwen4':
                assert spec['consumers'][1]=='soft cap/scale'
                mappings.append(dict(spec_consumer=spec['consumers'][1],calls=[],excluded_by=dict(selector='ordinary LogitsProcessor default score transform',value={'scale':1.0,'soft_cap':None},reason='Constructor defaults and live head guard require identity scale and no soft cap.',evidence=refs)))
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[matrix['id'],projected['id'],outer['id']],consumer_calls=[gather['id'],outer['id'],sample['id']],consumer_mapping=mappings,edges=edges)
            meanings=dict(component_protocol='Untied BF16 ordinary vocabulary-sharded head and logits processor under the actual language wrapper.',
                producer_consumer='Local matrix -> TP gather -> vocabulary trim -> inner compute_logits -> outer wrapper -> same-request runner sampler.',
                sharing='Head parameters are untied; local vocabulary rows belong to actual TP shards. Call-local logits replacements retain the original input.',
                unique_boundary='Outer model and inner language_model must match the runner ModelState and actual LM-head; pin every callable after load and reject alternative parallel heads.',
                lifecycle_recovery='Drain; restore owned parameter rows exactly, or discard private logits/matmul replacements; reset all downstream request state with proof or rebuild.')
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['actual local vocabulary shard','private logits'],alias_policy='untied weights and private replacements')
            checks['unique_boundary'].update(binding_phase='after actual wrapper/model allocation',target_identity_rule='outer wrapper, inner language head and runner model-state identity')
            checks['lifecycle_recovery'].update(lifetime='owner weight lease or call-local score result',recovery_action=meanings['lifecycle_recovery'],recovery_owner='injector and all-worker request-state owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),implementation=root,image_digest=IMAGES[image],selection=c['selection'],
                    source_evidence=refs,condition_reviews=copy.deepcopy(checks),boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},runtime_requirement='qwen_wrapped_standard_head')
                results.append(dict(image=image,model=model,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN'))
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw;records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
        archive=OUT/(model+'-head-composed-graphs-v3.zip')
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for image,raw in raws.items():z.writestr(image+'.json',raw)
        receipt=OUT/(model+'-head-composed-graphs-v3.json');receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
        (OUT/(model+'-head-semantic-review-v3.json')).write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,qualification_granted=False),indent=2)+'\n')
        print(model,len(results))


if __name__=='__main__':main()
