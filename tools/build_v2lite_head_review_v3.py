"""V2-Lite ordinary vocabulary-shard to sampler review, source-only."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.graph_composition import compose
from framework_analysis.graph import graph as build_graph
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from build_glm_kv_review_v3 import ROOT,DOC,OUT
from prepare_p3_static_sources import SOURCE,LOCAL


def main():
    metadata=ROOT/'.codex-tmp/v2lite-prediction-20261211'
    cfg=json.loads((metadata/'config.json').read_bytes())
    quant=json.loads((metadata/'quant_model_description.json').read_bytes())
    assert cfg['architectures']==['DeepseekV2ForCausalLM'] and cfg['tie_word_embeddings'] is False
    assert quant['lm_head.weight']=='FLOAT'
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
               if c['role'] in ('decoder.lm_head','decoder.logits')]
    source_zip=OUT/'v2lite-model-runner-graphs-v3.zip'
    source_receipt=json.loads((OUT/'v2lite-model-runner-graphs-v3.json').read_bytes())
    assert hashlib.sha256(source_zip.read_bytes()).hexdigest()==source_receipt['archive_sha256']
    results=[];raws={};records={}
    with zipfile.ZipFile(source_zip) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==source_receipt['graphs'][image]['sha256']
            g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            extra=[]
            if image=='qwen4':
                root='vllm.v1.worker.gpu.model_states.default.DefaultModelState'
                state_graph=build_graph(tree,root,class_budget=12);state_graph['image_digest']=g['image_digest']
                # This supplement contributes only the inherited logits bridge.
                # Unrelated class discovery can differ with traversal budgets;
                # do not merge it or weaken conflict checks to hide that fact.
                method='vllm.v1.worker.gpu.model_states.interface.ModelState.compute_sample_logits'
                state_graph['calls']=[c for c in state_graph['calls'] if c['method']==method]
                assert state_graph['calls'],'MODEL_STATE_LOGITS_BRIDGE_MISSING'
                ids={c['id'] for c in state_graph['calls']}
                state_graph['data_flow']=[e for e in state_graph['data_flow'] if e['producer'] in ids and e['consumer'] in ids]
                state_graph['classes']=[]
                state_graph['explicit_slice']=method
                g=compose(g,[state_graph])
                extra=[evidence(tree,'vllm.v1.worker.gpu.model_states.resolve_model_state_cls'),
                       evidence(tree,root),
                       evidence(tree,'vllm.v1.worker.gpu.model_states.interface.ModelState.compute_sample_logits')]
                for ref in extra:g['source_files'][ref['path']]=ref['sha256']
            for name,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/name).read_bytes()).hexdigest()==h
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw
            records[image]=dict(sha256=hashlib.sha256(raw).hexdigest(),source_files=len(g['source_files']))
            cls='vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM'
            processor='vllm.model_executor.layers.logits_processor.LogitsProcessor'
            ascend='vllm_ascend.ops.vocab_parallel_embedding.AscendLogitsProcessor'
            runner=('vllm_ascend.worker.model_runner_v1.NPUModelRunner' if image=='026' else 'vllm.v1.worker.gpu.model_runner.GPUModelRunner')
            refs=[evidence(tree,s) for s in (cls+'.__init__',cls+'.compute_logits',processor+'.forward',processor+'._apply_head',
                processor+'._gather_logits',ascend+'._get_logits',ascend+'._get_logits_normal',
                'vllm.model_executor.layers.vocab_parallel_embedding.UnquantizedEmbeddingMethod.apply',
                runner+('._sample' if image=='026' else '.sample'))]+extra
            def call(method,callee):
                found=[c for c in g['calls'] if c['method']==method and c['callee']==callee]
                assert len(found)==1,(image,method,callee);return found[0]
            matrix=call(processor+'._apply_head','lm_head.quant_method.apply')
            gather=call(ascend+'._get_logits_normal','self._gather_logits')
            model_logits=call(cls+'.compute_logits','self.logits_processor')
            sampler=call(runner+('._sample' if image=='026' else '.sample'),'self.sampler')
            spec=next(s for s in specs if s['image']==image and s['component']=='logits.vocabulary_shards')
            edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],
                argument_mapping=m,reason=why,evidence=refs) for p,c,m,why in (
                (matrix,gather,{'apply.return':'_get_logits_normal.logits -> _gather_logits(logits)'},'Ordinary unquantized LM head returns the local vocabulary projection; the same local logits enter standard TP gather before trimming.'),
                (model_logits,sampler,{'compute_logits.return':'runner sample logits argument'},'Model logits processor returns full-vocabulary scores. V1 stores them across execute/sample control phases; V2 default ModelState.compute_sample_logits calls the same model method. Same-request rows are checked live.'))]
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[matrix['id'],model_logits['id']],consumer_calls=[gather['id'],sampler['id']],edges=edges,
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[gather['id']]),
                                  dict(spec_consumer=spec['consumers'][-1],calls=[sampler['id']])])
            if image=='qwen4':
                assert len(spec['consumers'])==3 and spec['consumers'][1]=='soft cap/scale'
                item['consumer_mapping'].append(dict(spec_consumer=spec['consumers'][1],calls=[],
                    excluded_by=dict(selector='DeepseekV2ForCausalLM.LogitsProcessor defaults',value={'soft_cap':None,'scale':1.0},
                        reason='V2-Lite constructor passes only vocab_size; default soft_cap=None and scale=1 skip these transforms. Runtime guard rechecks both fields.',evidence=refs)))
            meanings=dict(component_protocol='V2-Lite constructs untied ParallelLMHead and LogitsProcessor; BF16 unquantized standard TP projection feeds full-vocabulary sampling.',
                producer_consumer='Unquantized local matrix result enters actual standard TP gather, vocab trim and optional score transforms; model compute_logits result enters the same-request sampler and logprob return.',
                sharing='The V2-Lite artifact declares untied embeddings. Weight rows are owned by actual vocabulary shards; private matmul/logits replacements do not change parameters. Zero local target rows is allowed only with exact ownership proof.',
                unique_boundary='One real LM head on PP1; ordinary standard-TP group and full-vocabulary path, no fine-grained/PCP head or batch-sharded sampling. Actual bound callables and source are checked.',
                lifecycle_recovery='Weights use exact region snapshot, actual matrix reader and byte restoration. Private logits/matmul replacements end after sampling. Drain and reset downstream request state or rebuild when required.')
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['actual local vocabulary shard','private per-call logits'],alias_policy='untied weights; source tensor unchanged for output replacement')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='source-pinned real head, actual TP group and vocabulary row partition')
            checks['lifecycle_recovery'].update(lifetime='owner weight lease or one sampling call',recovery_action=meanings['lifecycle_recovery'],recovery_owner='injector plus request-state owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),
                    implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],
                    boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=copy.deepcopy(checks),source_evidence=refs,
                    deployment_requirements=['untied BF16 head','standard TP','PP1/PCP1/DCP1','no reduce sample','no batch sharding','no speculative decoding'],
                    runtime_requirement='ordinary_standard_head')
                results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),
                    prediction='NOT_FROZEN',runtime_registry_join='PENDING'))
    archive=OUT/'v2lite-head-composed-graphs-v3.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,raw in raws.items():z.writestr(image+'.json',raw)
    receipt=OUT/'v2lite-head-composed-graphs-v3.json'
    receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n',encoding='utf-8')
    (OUT/'v2lite-head-semantic-review-v3.json').write_text(json.dumps(dict(results=results,
        graph_archive=archive.name,graph_receipt=receipt.name,qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),variants=len(contracts),runtime_join='PENDING',frozen=False)))


if __name__=='__main__':main()
