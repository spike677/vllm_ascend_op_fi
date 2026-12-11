"""M1 retrospective source predictions, separate from measured qualification."""
import hashlib,json
from pathlib import Path
from collections import Counter
from p3_architecture_wiring_m1 import deployment
from generate_p3_framework_read_rules import DOC,IMAGES

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def ref(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def predict(role,architecture,image,*,vision=True):
    if architecture=='qwen4' and image=='026':
        return 'ENVIRONMENT_UNREGISTERED','This installed image has no Qwen4 model registration/source entry.'
    if role=='vision.patch_conv3d':
        return ('CANDIDATE_SUPPORTED','Actual vision tower and image request required; forward_oot -> F.conv3d.') if vision else ('OBJECT_ABSENT_IN_PROFILE','Vision is disabled in this launch, not absent from the model architecture.')
    if role=='sampler.exponential_noise' and image=='qwen4':
        return 'ADAPTER_REQUIRED','Current recipe wraps V1 random_sample; selected V2 categorical kernel is a different callable/ABI.'
    if architecture=='qwen4':
        reasons={
          'attention.output_projection':'QSA o_proj is FLOAT in this quantization description; existing INT8 weight/requant recipe does not apply unchanged.',
          'decoder.swiglu_output':'Routed W4A8 experts use fused expert execution; dense mlp.act_fn binding does not cover it.',
          'decoder.input_and_post_attention_norm':'HyperConnection replaces the ordinary input/post RMSNorm roles; needs a fused mix/combine adapter.',
          'decoder.final_mlp_output_projection.last_valid_token':'MoE has no single dense mlp.down_proj output with the old ownership.',
          'decoder.native_residual_projection':'HC input/merge layout and local projection widths differ from dense input_layernorm residual geometry.',
          'attention.full_attention_backend':'QSA main/indexer/group selection is not the ordinary FIA backend contract.',
          'attention.new_key_all_layers':'QSA has main KV and raw/compressed side-cache owners; existing full-attention writer/reset is insufficient.',
          'decoder.dynamic_quant_projection':'Shared PreparedLinearInput and fused projection branches require producer/consumer-specific binding.',
          'decoder.local_column_projection':'W8A8 QSA projections coexist with W4A8 expert weights; enumerate reviewed column targets and reject packed-expert reinterpretation.',
          'attention.rope':'QSA fused norm/RoPE plus indexer positions require explicit event and consumer binding.',
          'tp.collective_buffers':'TP/SP reduction and EP dispatcher use distinct groups; actual selected path must match the recipe.',
          'decoder.generic_activation':'HC multi-stream/tuple returns and expert outputs need role-specific adapters.',
        }
        return 'ADAPTER_REQUIRED',reasons.get(role,'Object exists in the source architecture; current complete binding/consumer/recovery contract has not been adapted for this deployment.')
    supported={
      'attention.output_projection','decoder.swiglu_output','attention.rope','decoder.dynamic_quant_projection',
      'decoder.mlp_output','decoder.lm_head','attention.new_key_all_layers','attention.full_attention_backend',
      'decoder.input_and_post_attention_norm','decoder.native_residual_projection',
      'decoder.final_mlp_output_projection.last_valid_token','sampler.exponential_noise','tp.collective_buffers',
      'decoder.local_column_projection','decoder.generic_activation','decoder.logits'}
    if role not in supported:return 'UNREVIEWED_ROLE','No reviewed static rule; do not infer support from a name.'
    return 'CANDIDATE_SUPPORTED','Dense Qwen3.8 reviewed component path exists; exact callable, all-worker ownership and recovery remain real-device checks.'


def main():
    catalogue=DOC/'p3-base65-catalogue-20261210.json';base=read(catalogue)
    protocols=DOC/'p3-component-specs-20261210.json';wiring=DOC/'p3-architecture-wiring-20261210.json'
    entries=[]
    for image,architecture in [('026','qwen38'),('qwen4','qwen38'),('qwen4','qwen4'),('026','qwen4')]:
        dep=deployment('original' if architecture=='qwen38' else 'new_model')
        registry=DOC/('p3-architecture-registry-'+image+'-20261210.json')
        registrations={r['architecture']:r for r in read(registry)['architectures']}
        registered=all(a in registrations for a in dep['architectures'])
        layer_types=dep['layer_types'];variants=[]
        for item in base['entries']:
            state,reason=predict(item['component_role'],architecture,image)
            if not registered:assert state=='ENVIRONMENT_UNREGISTERED'
            variants.append(dict(row=item['row'],public_name=item['public_name'],internal_name=item['internal_name'],
                component_role=item['component_role'],prediction=state,reason=reason,
                fidelity=item['fidelity'],conditions=item['required_conditions'],
                execution='UNVERIFIED_BY_THIS_STATIC_TABLE',qualification_granted=False))
        row_table=[]
        for number in range(1,42):
            matching=[v for v in variants if v['row']==number]
            row_table.append(dict(row=number,variants=[v['internal_name'] for v in matching],
                state='SEE_VARIANTS' if matching else 'OUT_OF_RUNTIME_SCOPE' if number in (1,4,5,29,36) else 'NO_NAMED_RECIPE_IN_BASE65',
                note='No named recipe is not proof that the original fault object does not exist.'))
        entries.append(dict(image=image,image_digest=IMAGES[image],architecture=architecture,deployment=dep,
            registration=[registrations.get(a) for a in dep['architectures']],
            source_evidence=[ref(registry),ref(protocols),ref(wiring)],
            launch_conditions=dict(eager=True,tensor_parallel_size=2,prefix_caching=False,speculative_config=None,
                vision_loaded=True,scope='M0 full-profile assumptions; changes require reevaluation, not automatic qualification'),
            selected_components=dict(full_attention_layers=layer_types.get('full_attention',0),gdn_layers=layer_types.get('linear_attention',0),
                attention='QSA' if architecture=='qwen4' else 'ordinary full attention',
                mlp='routed W4A8 MoE plus shared expert' if architecture=='qwen4' else 'dense W8A8 SwiGLU',
                norm='HC mix/combine' if architecture=='qwen4' else 'input/post RMSNorm'),
            rows=row_table,variants=variants,counts=dict(Counter(v['prediction'] for v in variants))))
    result=dict(schema='p3.version-support-prediction.v1',purpose='M1_RETROSPECTIVE_SOURCE_PREDICTION',
        catalogue=ref(catalogue),entries=entries,qualification_granted=False,
        not_m4_prediction=True,limits=['Candidate support predicts binding/semantics under listed conditions, not answer degradation or successful cleanup.',
          'Adapter-required objects are not marked inapplicable. Partial component rules remain visible.',
          'Per-variant same-candidate real-device comparison is a separate report; no role-to-all-recipes promotion.'])
    p=DOC/'p3-version-support-prediction-20261211.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps([(x['image'],x['architecture'],x['counts']) for x in entries]))

if __name__=='__main__':main()
