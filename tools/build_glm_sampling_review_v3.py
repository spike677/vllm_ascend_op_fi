"""Review the 0.26 random-sampling branch, not the V2 kernel sampler."""
import hashlib
import json
import zipfile
from build_glm_kv_review_v3 import ROOT,DOC,OUT
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL


def main(model_key='glm'):
    assert model_key in ('glm','v2lite','qwen38')
    graph_name={'glm':'glm-runner-composed-graphs-v3','v2lite':'v2lite-model-runner-graphs-v3','qwen38':'qwen38-head-composed-graphs-v3'}[model_key]
    source=OUT/(graph_name+'.zip')
    receipt=json.loads((OUT/(graph_name+'.json')).read_bytes())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['archive_sha256']
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contract=next(c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['id']=='b3.row24.sampling_noise_bias')
    results=[];raws={};records={}
    with zipfile.ZipFile(source) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            graph=json.loads(raw)
            for name,h in graph['source_files'].items():assert hashlib.sha256((SOURCE/image/name).read_bytes()).hexdigest()==h
            if image=='026':
                tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
                module='vllm_ascend.sample.sampler.'
                noise=module+'random_sample';entry=module+'AscendTopKTopPSampler.forward_native'
                parts=[calls(tree,noise,graph['image_digest']),calls(tree,entry,graph['image_digest'])]
                if model_key=='qwen38':parts.append(calls(tree,'vllm.v1.sample.sampler.Sampler.sample',graph['image_digest']))
                graph=compose(graph,parts)
                model_method=('vllm.model_executor.models.glm4.Glm4ForCausalLM.compute_logits' if model_key=='glm' else
                              'vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM.compute_logits')
                if model_key=='qwen38':model_method='vllm.model_executor.models.qwen3_5.Qwen3_5ForCausalLMBase.compute_logits'
                refs=[evidence(tree,s) for s in (model_method,
                    module+'AscendSampler.__init__',entry,noise,'vllm.v1.sample.sampler.Sampler.sample',
                    'vllm.model_executor.custom_op.CustomOp.forward_oot','vllm.v1.sample.ops.topk_topp_sampler.TopKTopPSampler')]
                if model_key=='qwen38':refs.append(evidence(tree,graph['root']))
                for ref in refs:graph['source_files'][ref['path']]=ref['sha256']
                producers=[c for c in graph['calls'] if c['method']==noise and c['callee'] in ('q.exponential_','q[i].exponential_')]
                divide=[c for c in graph['calls'] if c['method']==noise and c['callee']=='probs.div_']
                caller=[c for c in graph['calls'] if c['method']=='vllm.v1.sample.sampler.Sampler.sample' and c['callee']=='self.topk_topp_sampler']
                assert len(producers)==2 and len(divide)==len(caller)==1
                spec=next(s for s in specs if s['image']==image and s['component']=='sampling.V1')
                item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                    producer_calls=[c['id'] for c in producers],consumer_calls=[c['id'] for c in divide+caller],
                    consumer_mapping=[dict(spec_consumer=name,calls=[c['id']]) for name,c in zip(spec['consumers'],divide+caller)],
                    edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],
                        argument_mapping={'q':'global exponential draw or seeded row overwrite -> stream join -> probs.div_(q).argmax -> topk sampler token result'},
                        reason='The global draw fills unseeded rows; seeded rows overwrite their own q values. The current stream waits before division. Standard non-reduce random branch returns selected full-vocabulary indices.',evidence=refs)
                        for p in producers for c in divide+caller])
                meanings=dict(component_protocol='Actual AscendSampler uses AscendTopKTopPSampler.forward_native and Python random_sample; non-greedy, no batch-invariant fallback or reduce-sample.',
                    producer_consumer='All unseeded and seeded noise rows join the current stream then feed division/argmax and the caller token return.',
                    sharing='q is request-local. NoiseMode clones q and biases only the clone at division; original q and generator progression follow the unmodified one-pass sampler.',
                    unique_boundary='Exact sampler/topk callable and source, no speculative sampler or foreign instance wrapper; runtime checks selected dispatch and configuration.',
                    lifecycle_recovery='Remove noise wrapper, release call-local tensors, drain requests and reset downstream request state. No extra random draws or operator replay.')
                checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
                checks['sharing'].update(storage_owners=['request-local q and cloned operand'],alias_policy='original noise preserved; probabilities follow normal in-place division')
                checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='actual standard V1 sampler and top-k/top-p callable')
                checks['lifecycle_recovery'].update(lifetime='single sampling call',recovery_action=meanings['lifecycle_recovery'],recovery_owner='noise wrapper and request-state owner')
                review=dict(contract=contract['id'],graph_sha256=digest(graph),specifications_sha256=digest(specs),implementation=graph['root'],
                    image_digest=graph['image_digest'],selection=contract['selection'],condition_reviews=checks,source_evidence=refs,
                    boundaries={b:item for b in contract['boundary_types']},runtime_requirement='glm_v1_sampling',
                    request_requirements={'temperature':1.0,'seed':42,'all_greedy':False},deployment_requirements=['eager','PP1','no speculative','reduce_sample=False','VLLM_BATCH_INVARIANT=False'])
                results.append(dict(image=image,internal_name=contract['id'],review=review,facts=compile_facts(contract,graph,specs,review),prediction='NOT_FROZEN'))
            raw=(json.dumps(graph,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw
            records[image]=dict(sha256=hashlib.sha256(raw).hexdigest(),source_files=len(graph['source_files']))
    archive=OUT/(model_key+'-sampling-composed-graphs-v3.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,raw in raws.items():z.writestr(image+'.json',raw)
    rec=OUT/(model_key+'-sampling-composed-graphs-v3.json');rec.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n',encoding='utf-8')
    (OUT/(model_key+'-sampling-semantic-review-v3.json')).write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=rec.name,qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),new_image='explicit adapter missing in negative review',frozen=False)))


if __name__=='__main__':main()
