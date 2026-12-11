"""Prove specific V2-Lite adapter exclusions; missing analysis stays pending."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from framework_analysis.composition_v3 import compile_prediction,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from build_model_runner_graphs_v3 import ROOT,OUT


def main(product):
    product=Path(product).resolve();sys.path.insert(0,str(product))
    from fault_injection.b3.composition_prediction import predict
    from fault_injection.b3.composition_gate import ADAPTERS
    metadata=ROOT/'.codex-tmp/v2lite-prediction-20261211'
    cfg=json.loads((metadata/'config.json').read_bytes())
    assert cfg['architectures']==['DeepseekV2ForCausalLM'] and cfg['hidden_size']==2048
    assert cfg['first_k_dense_replace']==1 and cfg['moe_layer_freq']==1 and cfg['n_routed_experts']==64
    files={n:(product/'fault_injection/b3'/n).read_text(encoding='utf8') for n in ('attention.py','runtime.py','row26.py','sampling.py','role_profiles.py','native.py','mla_rope.py','rope.py','stack.py','reviewed_source_contracts.py','reviewed_source_contracts_030.py')}
    assert "type(impl).__name__!='AscendAttentionBackendImpl'" in files['attention.py']
    assert "type(getattr(m, 'impl', None)).__name__ == 'AscendAttentionBackendImpl'" in files['runtime.py']
    assert 'RESIDUAL_COLUMNS=5120' in files['row26.py']
    assert "('last', ('mlp.down_proj',))" in files['role_profiles.py']
    refs=[dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),kind=kind)
        for p,kind in [(metadata/'config.json','model_configuration'),(metadata/'quant_model_description.json','model_configuration')]
        +[(product/'fault_injection/b3'/n,'product_implementation') for n in files]]
    specs=json.loads((OUT.parent/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
    receipt=json.loads((OUT/'v2lite-model-runner-graphs-v3.json').read_bytes());archive=OUT/'v2lite-model-runner-graphs-v3.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    results=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            g=json.loads(raw);tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            for path,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/path).read_bytes()).hexdigest()==h
            cls='vllm.model_executor.models.deepseek_v2.'
            source=[evidence(tree,cls+n) for n in ('DeepseekV2ForCausalLM.__init__','DeepseekV2DecoderLayer.__init__','DeepseekV2MLAAttention.__init__','DeepseekV2MoE.__init__')]
            assert all(g['source_files'].get(r['path'])==r['sha256'] for r in source)
            context=dict(implementation=g['root'],image_digest=g['image_digest'],evidence=refs,
                deployment=dict(tp=2,pp=1,dp=1,pcp=1,dcp=1,eager=True,quantization='ascend',use_mla=True,VLLM_MLA_DISABLE=False),
                deployment_status='PLANNED_PREDICTION_CONTEXT_NOT_NEW_DEVICE_EVIDENCE',
                artifact_verification='configuration and quantization description, not complete weight hashes')
            for c in contracts:
                kind,role=c['kind'],c['role'];state=None
                if role=='vision.patch_conv3d':
                    state='ABSENT';reason='The selected DeepseekV2ForCausalLM text architecture has no visual patch convolution.'
                    fact='The model constructor creates a decoder, LM head and logits processor; no visual tower exists in this configuration.'
                elif kind in ('kv','alias','attention','native_kv'):
                    state='ADAPTER_MISSING';reason='This configured MLA backend is not the ordinary full-attention backend required by the current KV/alias/attention provider.'
                    fact='use_mla=True selects DeepseekV2MLAAttention and its latent wrapper. Runtime KV requires AscendAttentionBackendImpl; attention.validate makes the same exact-type check for alias, output proxy and Native tail. Resetting MLA state is not a numeric MLA fault provider.'
                elif c['id']=='b3.row26.attention_destination':
                    state='ADAPTER_MISSING';reason='Current Native residual destination geometry is fixed at 5120 columns; this artifact uses 2048.'
                    fact='row26.prepare checks residual.shape[1] against RESIDUAL_COLUMNS=5120. Model hidden_size is 2048; a dynamic geometry implementation and reader proof are still needed.'
                elif role=='attention.rope':
                    from fault_injection.b3.stack import StackAdapter
                    assert "getattr(parent,'attn',None)" in files['mla_rope.py']
                    assert 'self.mla_attn =' in (SOURCE/image/'vllm/model_executor/models/deepseek_v2.py').read_text(encoding='utf-8')
                    probe=StackAdapter().check_source('rope.attention',SOURCE/image/'vllm/model_executor/models/deepseek_v2.py')
                    assert not probe.get('admissible',False)
                    state='ADAPTER_MISSING';reason='The current MLA rotary provider resolves parent.attn.impl; these images instantiate the new parent.mla_attn wrapper chain.'
                    fact='DeepseekV2MLAAttention.forward calls self.mla_attn. mla_rope.backend therefore cannot bind the current parent; fallback rope.validate rejects its non-Qwen fused attention source. Row6 additionally has no MLA position_clip implementation (only position_row_swap). This is a specific provider/layout gap, not absence of rotary position encoding.'
                elif c['id']=='b3.row20.input_buffer_swap':
                    from fault_injection.b3.stack import StackAdapter
                    probe=StackAdapter().check_source('native.decoder',SOURCE/image/'vllm/model_executor/models/deepseek_v2.py')
                    assert not probe.get('admissible',False)
                    state='ADAPTER_MISSING';reason='Native input substitution requires an actual decoder residual contract; the current contract alternatives do not include DeepseekV2DecoderLayer.'
                    fact='native.validate_residual_sources checks each decoder before installing the provider. The source contract alternatives require Qwen3NextDecoderLayer or AscendQwen3_5DecoderLayer. Reusing a width-compatible projection does not supply the missing residual lifecycle and row association proof.'
                elif c['id']=='b3.row23.nonfinite_projection':
                    state='ADAPTER_MISSING';reason='The final decoder layer is routed MoE, with no single mlp.down_proj matching this named variant.'
                    fact='Layer 26 satisfies is_moe_layer (first dense replacement=1, frequency=1). DeepseekV2MoE owns experts/shared experts rather than a direct down_proj; the named selector is last layer mlp.down_proj. An expert-only subprojection cannot be silently substituted.'
                elif kind=='sampling' and image=='qwen4':
                    assert 'B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND' in files['sampling.py']
                    state='ADAPTER_MISSING';reason='The new-image V2 sampler has no reviewed Python exponential-noise operand for the current provider.'
                    fact='sampling.validate explicitly rejects the V2 sampler class; changing logits is not equivalent to modifying the random-noise operand.'
                if state is None:continue
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),
                    implementation=g['root'],image_digest=g['image_digest'],context_sha256=digest(context),
                    exclusion=dict(state=state,reason=reason,decisive_fact=fact,evidence=source+refs,confidence='HIGH'))
                result=compile_prediction(c,g,specs,review,ADAPTERS,predict,context)
                assert result['state']=='EXPECTED_CLOSED'
                results.append(dict(image=image,internal_name=c['id'],review=review,context=context,prediction=result))
    value=dict(status='PARTIAL_SOURCE_ANALYSIS_NOT_A4_FREEZE',results=results,
        remaining_analysis='All non-listed variants require individual positive or negative source review.',qualification_granted=False)
    path=OUT/'v2lite-negative-semantic-review-v3.json';path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    print(json.dumps({image:sum(r['image']==image for r in results) for image in ('026','qwen4')}))


if __name__=='__main__':main(sys.argv[1])
