"""Resolve inherited Qwen gate contradictions from archived source/config facts."""
import hashlib
import runpy
import json
from pathlib import Path
import sys
import zipfile
from framework_analysis.composition_v3 import compile_prediction,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from generate_p3_framework_read_rules import IMAGES

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'


def main(product):
    product=Path(product);sys.path.insert(0,str(product))
    from fault_injection.b3.composition_gate import ADAPTERS
    from fault_injection.b3.composition_prediction import predict
    registry=runpy.run_path(str(product/'fault_injection/b3/component_rules.py'))['REGISTRY']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
    receipts=json.loads((DOC/'p3-deployment-inputs-20261210.json').read_bytes())['files']
    results=[];graphs={};contexts={};image='qwen4';image_digest=IMAGES[image]
    tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
    for model,folder,root,symbols in (
        ('qwen4','new_model','vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration',[
            'vllm.models.qwen4_exp.amd.model.Qwen4ExpDecoderLayer.__init__',
            'vllm.models.qwen4_exp.amd.model.Qwen4ExpDecoderLayer.forward',
            'vllm.models.qwen4_exp.amd.model.Qwen4ExpSparseMoeBlock.__init__',
            'vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration.__init__']),
        ('qwen38','original','vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration',[
            'vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration.__init__'])):
        cfg_path=ROOT/'.codex-tmp/p3-deployment-inputs-20261210'/folder/'config.json'
        cfg=json.loads(cfg_path.read_bytes());text=cfg.get('text_config',cfg)
        owned=[r for r in receipts if r['model']==folder]
        for row in owned:assert sha(ROOT/row['local_path'])==row['sha256']
        context_refs=[dict(path=str(ROOT/r['local_path']),sha256=r['sha256'],kind='model_configuration') for r in owned]
        for rel in ('fault_injection/b3/weights.py','fault_injection/b3/sampling.py','fault_injection/b3/role_profiles.py','fault_injection/b3/component_registry.py'):
            context_refs.append(dict(path=str(product/rel),sha256=sha(product/rel),kind='product_implementation'))
        refs=[evidence(tree,s) for s in symbols]
        sampler='vllm.v1.worker.gpu.sample.sampler.Sampler'
        refs.extend([evidence(tree,sampler),evidence(tree,'vllm_ascend.worker.worker.NPUWorker._make_model_runner')])
        graph=dict(root=root,image_digest=image_digest,source_files={},classes=[],calls=[],data_flow=[])
        graph=compose(graph,[calls(tree,s,image_digest) for s in symbols])
        for r in refs:graph['source_files'][r['path']]=r['sha256']
        context=dict(implementation=root,image_digest=image_digest,evidence=context_refs,
            deployment=dict(tp=2,pp=1,dp=1,pcp=1,dcp=1,eager=True,quantization='ascend',sampler='V2'),
            config_sha256=sha(cfg_path),artifact_verification='configuration/quantization description only; not complete weight hashes')
        if model=='qwen4':
            assert text['hc_count']==4 and text['dtype']=='bfloat16'
            body=tree.node(tree.resolve(symbols[0]));import ast
            assigned={ast.unparse(t) for node in ast.walk(body) if isinstance(node,ast.Assign) for t in node.targets}
            assert {'self.attn_hyper_connection','self.mlp_hyper_connection','self.mlp'}<=assigned
            assert not {'self.input_layernorm','self.post_attention_layernorm'}&assigned
            quant=json.loads((cfg_path.parent/'quant_model_description.json').read_bytes())
            projections={k:v for k,v in quant.items() if k.endswith('.self_attn.o_proj.weight')}
            assert projections and set(projections.values())=={'FLOAT'}
        graphs[model]=graph;contexts[model]=context
        for c in contracts:
            role=c['role'];state=None
            if c['kind']=='sampling':
                assert 'B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND' in (product/'fault_injection/b3/sampling.py').read_text(encoding='utf8')
                state='ADAPTER_MISSING';reason='The selected V2 sampler has no reviewed Python exponential-noise operand.'
                fact='The current sampling provider rejects the V2 sampler class before arm. Sampling logits and random-noise operands are separate boundaries.'
            elif model=='qwen4' and role.startswith('decoder.input_and_post_attention_norm'):
                state='ADAPTER_MISSING';reason='Selected input_layernorm/post_attention_layernorm slots do not exist in the HC decoder.'
                fact='Decoder construction creates attn_hyper_connection and mlp_hyper_connection; forward uses mix/combine_and_mix and carries multiple streams. A named HC proxy needs a separate producer/consumer and recovery contract.'
            elif model=='qwen4' and role=='decoder.swiglu_output':
                state='ADAPTER_MISSING';reason='The selected model uses routed MoE, not the ordinary dense act_fn boundary.'
                fact='Qwen4ExpSparseMoeBlock inherits the sparse expert execution path. The ordinary SwiGLU provider does not prove the fused expert activation operand or its dispatch row ownership.'
            elif model=='qwen4' and role=='decoder.mlp_output':
                wiring=registry['images'][image_digest]['model_role_wiring'].get(root,{}).get(role,{})
                wiring=wiring.get('variant_wiring',{}).get(c['id'],wiring)
                if (c['id'] in wiring.get('reviewed_internal_names',[]) and
                        'qwen_hc_moe_output' in wiring.get('runtime_requirements',[])):
                    # Historical absence is not a current negative after an
                    # explicit adapter was added. Its live failure stays in A3.
                    continue
                state='ADAPTER_MISSING';reason='The existing MLP output component declarations do not include Qwen4ExpSparseMoeBlock.'
                fact='The architecture has a real MoE result, but the current ordinary MLP adapter rejects this class. Reusing its output as a proxy requires an explicit component contract.'
            elif model=='qwen4' and c['kind']=='weight' and role=='attention.output_projection':
                state='INCOMPATIBLE';reason='The configured output projection is BF16/FLOAT, while the current weight primitive requires INT8 or W8A8 scale storage.'
                fact='All output projection entries in this quantization description are FLOAT and configured dtype is BF16. weights.activate requires INT8 outside its separate scale and LM-head branches. This prediction is bound to this artifact/configuration, not every Qwen4 artifact.'
            if state is None:continue
            review=dict(contract=c['id'],graph_sha256=digest(graph),specifications_sha256=digest(specs),implementation=root,
                image_digest=image_digest,context_sha256=digest(context),
                exclusion=dict(state=state,reason=reason,decisive_fact=fact,evidence=refs+context_refs,confidence='HIGH'))
            prediction=compile_prediction(c,graph,specs,review,ADAPTERS,predict,context)
            assert prediction['state']=='EXPECTED_CLOSED'
            results.append(dict(model=model,image=image,internal_name=c['id'],review=review,context=context,prediction=prediction))
    archive=OUT/'qwen-calibration-negative-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,graph in graphs.items():
            raw=(json.dumps(graph,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(name+'.json',raw);records[name]=hashlib.sha256(raw).hexdigest()
    result=dict(status='RETROSPECTIVE_SOURCE_CORRECTIONS_NOT_PROSPECTIVE_SCORE',results=results,
        archive=dict(path=archive.name,sha256=sha(archive),graphs=records),qualification_granted=False)
    (OUT/'qwen-calibration-negative-semantic-review-v3.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({model:sum(r['model']==model for r in results) for model in graphs}))


if __name__=='__main__':main(sys.argv[1])
