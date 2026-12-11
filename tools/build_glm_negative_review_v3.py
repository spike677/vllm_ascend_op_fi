"""Source + artifact exclusions, separate from incomplete GLM role analysis."""
import hashlib
import json
from pathlib import Path
import sys
from framework_analysis.composition_v3 import compile_prediction, digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE, LOCAL

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'


def ref(path, kind):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),kind=kind)


def main(product):
    product=Path(product).resolve();sys.path.insert(0,str(product))
    from fault_injection.b3.composition_prediction import predict
    from fault_injection.b3.composition_gate import ADAPTERS
    from fault_injection.b3.recipes import recipe
    cfgpath=OUT/'glm-metadata/config.json';headerpath=OUT/'glm-metadata/weight-headers.json'
    cfg=json.loads(cfgpath.read_bytes());headers=json.loads(headerpath.read_bytes())
    assert cfg['architectures']==['Glm4ForCausalLM'] and not cfg.get('quantization_config')
    assert set(headers['dtypes'])=={'BF16'} and headers['read_only'] is True
    paths=[product/'fault_injection/b3'/n for n in ('weights.py','quant.py','role_binding.py','role_profiles.py','rope.py','sampling.py','composition_gate.py','row26.py')]
    # These exact guards, not a model-name heuristic, make the exclusions decisive.
    assert 'weight.dtype == torch.int8' in paths[0].read_text()
    assert "type(scheme).__name__!='AscendW8A8DynamicLinearMethod'" in paths[1].read_text()
    assert "if not (reviewed or observed):continue" in paths[2].read_text()
    refs=[ref(cfgpath,'model_configuration'),ref(headerpath,'artifact_header')]
    refs += [ref(p,'product_implementation') for p in paths]
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
    results=[]
    for image in ('026','qwen4'):
        graph=json.loads((ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image/'graphs/e6b10a0f5329bdeb3eb8.json').read_bytes())
        for p,h in graph['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
        tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        architecture=[evidence(tree,'vllm.model_executor.models.glm4.'+n) for n in
            ('Glm4ForCausalLM.__init__','Glm4DecoderLayer.__init__','Glm4Attention.__init__')]
        context=dict(implementation=graph['root'],image_digest=graph['image_digest'],evidence=refs,
            deployment=dict(tp=2,eager=True,quantization=None),artifact_dtype='BF16',
            artifact_verification='safetensors header only; full weight bytes not hashed')
        for contract in contracts:
            role=contract['role'];kind=contract['kind'];state=None
            definition,_=recipe(contract['id'])
            if role=='vision.patch_conv3d':
                state='ABSENT';reason='Configured Glm4ForCausalLM constructs a text decoder and LM head, with no vision tower or patch convolution.'
                fact='Glm4ForCausalLM -> Glm4Model -> Glm4DecoderLayer; no visual subtree in this configured architecture.'
            elif kind=='weight' and role=='attention.output_projection':
                state='INCOMPATIBLE';reason='Current projection-weight implementation requires INT8 weights or W8A8 scale storage; this artifact and unquantized deployment use BF16.'
                fact='All stored tensors are BF16; quantization=None. weights.activate requires INT8 outside its separate LM-head and scale branches.'
            elif kind=='quant':
                state='INCOMPATIBLE';reason='Named primitive requires the Ascend W8A8 dynamic DQ/QMM path, absent in this unquantized BF16 deployment.'
                fact='quant.install requires AscendW8A8DynamicLinearMethod; configured linear weights are unquantized.'
            elif kind in ('input','native_input') and role in ('decoder.dynamic_quant_projection','decoder.native_residual_projection'):
                state='ADAPTER_MISSING';reason='The current role selector and provider target a reviewed INT8 quantization scheme; the mathematical perturbation itself is not declared impossible for BF16.'
                fact='role_binding selects these roles only for reviewed dynamic-quant or observed INT8+scale matrix input. Neither exists with quantization=None.'
            elif role=='attention.rope' or (kind=='kv' and definition.get('scale_source')=='pre'):
                state='ADAPTER_MISSING';reason='GLM uses standalone partial rotary embedding; the current provider handles reviewed Qwen fused rotary or MLA, not this standalone producer.'
                fact='Glm4Attention calls rotary_emb(positions,q,k), is_neox_style=False. rope.validate requires the reviewed rope.attention source, and RopeMode intercepts triton_split_qkv_rmsnorm_mrope; no GLM path is implemented.'
            elif role=='sampler.exponential_noise' and image=='qwen4':
                assert 'B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND' in (product/'fault_injection/b3/sampling.py').read_text()
                state='ADAPTER_MISSING';reason='The reviewed new-image V2 sampler creates categorical noise inside its kernel; the current Python exponential-noise provider explicitly rejects it.'
                fact='sampling.validate rejects vllm.v1.worker.gpu.sample.sampler.Sampler before install. Changing logits or seed is not an equivalent exponential-noise boundary.'
            elif contract['id']=='b3.row26.attention_destination':
                code=(product/'fault_injection/b3/row26.py').read_text()
                assert 'RESIDUAL_COLUMNS=5120' in code and cfg['hidden_size']==4096
                state='ADAPTER_MISSING';reason='Current Native destination mapping fixes residual width at 5120; GLM residual width is 4096. C3 must replace the fixed geometry before this role can run.'
                fact='row26.prepare requires residual.shape[1] == RESIDUAL_COLUMNS (5120), while this model configuration declares hidden_size=4096. Native ABI availability does not remove that explicit rejection.'
            elif role=='tp.collective_buffers':
                from fault_injection.b3.composition_gate import patterns_for_role
                assert patterns_for_role(role)==[dict(adapter='missing',pattern='ROLE_COMPOSITION_ADAPTER_REQUIRED')]
                state='ADAPTER_MISSING';reason='Communication implementations exist, but their all-worker-control and data-group composition is not connected to the shared prediction/runtime gate yet; batch C2 must add that connection.'
                fact='patterns_for_role(tp.collective_buffers) returns the undeclared missing adapter. This is a current composition wiring gap, not an absence of TP communication in GLM.'
            if state is None:continue
            review=dict(contract=contract['id'],graph_sha256=digest(graph),specifications_sha256=digest(specs),
                implementation=graph['root'],image_digest=graph['image_digest'],context_sha256=digest(context),
                exclusion=dict(state=state,reason=reason,decisive_fact=fact,evidence=architecture+refs,confidence='HIGH'))
            result=compile_prediction(contract,graph,specs,review,ADAPTERS,predict,context)
            assert result['state']=='EXPECTED_CLOSED'
            results.append(dict(image=image,internal_name=contract['id'],review=review,context=context,prediction=result))
    value=dict(status='PARTIAL_SOURCE_ANALYSIS_NOT_A4_FREEZE',results=results,
        remaining_analysis='All other contracts remain pending or in separately reviewed positive joins.',
        qualification_granted=False)
    path=OUT/'glm-negative-semantic-review-v3.json';path.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(path=str(path),reviewed=len(results),frozen=False)))


if __name__=='__main__':main(sys.argv[1])
