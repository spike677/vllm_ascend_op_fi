"""Source-proven exclusions for corrected identities; unreviewed rows stay separate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from framework_analysis.composition_v3 import compile_prediction,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def decision(c,model,image):
    role=c['role'];kind=c['kind']
    if role=='vision.patch_conv3d':
        if model=='glm51':
            return 'ABSENT','The official text architecture has no visual patch convolution.','GlmMoeDsaForCausalLM inherits the text decoder and LM head; the selected configuration has no vision tower.'
        return 'INCOMPATIBLE','V4.1 patch embedding is Linear, not the required Conv3d.','DeepseekV41PatchEmbed flattens spatial RGB patches and applies nn.Linear. vision.validate requires a five-dimensional weight with kernel (2,16,16); a Linear substitute would change the named mechanism.'
    if kind in ('kv','native_kv','alias','attention','native_attention'):
        return 'ADAPTER_MISSING','Current ordinary full-attention providers cannot bind this cache/backend.','The selected architecture uses '+('sparse MLA plus an indexer' if model=='glm51' else 'V4.1 SWA and compressed/shared cache owners')+'; the current providers require AscendAttentionBackendImpl and its ordinary paged-K ownership. A state reset implementation alone is not a numeric fault adapter.'
    if c['id']=='b3.row23.nonfinite_projection':
        return 'ADAPTER_MISSING','The final layer has no direct mlp.down_proj for this exact variant.','The final layer is routed MoE and owns experts/shared experts. The named selector is last-layer mlp.down_proj; an expert projection or whole combined output cannot be substituted silently.'
    if model=='glm51' and role in ('decoder.dynamic_quant_projection','decoder.local_column_projection'):
        return 'INCOMPATIBLE','The declared official BF16 configuration has no W8A8 DQ/QMM boundary.','This prediction explicitly assumes no CLI quantization override. The named providers select actual INT8 weights and scales and require a reviewed quantization method; the unquantized linear cannot satisfy that operand contract.'
    if model=='glm51' and c['id'] in ('b3.row2.weight_requant','b3.row2.weight_bit_corruption','b3.row21.weight_scale_corruption'):
        return 'INCOMPATIBLE','The named quantized-weight variant does not apply to unquantized BF16 weights.','The declared profile has no quantization configuration or CLI override. weights.prepare requires INT8 for these named weight edits and the scale-corruption path requires actual quantization scales.'
    if kind=='sampling' and image=='qwen4':
        return 'ADAPTER_MISSING','The V2 sampler lacks the reviewed Python exponential-noise operand.','sampling.validate explicitly rejects the V2 sampler for this variant; a logits edit is a different mechanism.'
    return None


def main(product):
    product=Path(product).resolve();sys.path.insert(0,str(product))
    from fault_injection.b3.composition_gate import ADAPTERS
    from fault_injection.b3.composition_prediction import predict
    receipt=read(OUT/'a4-corrected-identities-20261212.json')
    archive=OUT/receipt['archive']['path'];assert sha(archive)==receipt['archive']['sha256']
    contracts=read(OUT/'boundary-contracts-v3.json')['contracts']
    specs=read(OUT.parent/'p3-component-specs-20261210.json')['entries']
    product_names=('attention.py','runtime.py','vision.py','role_profiles.py','role_binding.py','weights.py','sampling.py')
    product_text={n:(product/'fault_injection/b3'/n).read_text(encoding='utf8') for n in product_names}
    assert "type(impl).__name__!='AscendAttentionBackendImpl'" in product_text['attention.py']
    assert "weight.ndim!=5" in product_text['vision.py']
    assert "('last', ('mlp.down_proj',))" in product_text['role_profiles.py']
    assert 'weight.dtype == torch.int8' in product_text['weights.py']
    assert 'B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND' in product_text['sampling.py']
    product_refs=[dict(path=str(product/'fault_injection/b3'/n),sha256=sha(product/'fault_injection/b3'/n),kind='product_implementation') for n in product_names]
    results=[];pending=[];graph_payloads={}
    with zipfile.ZipFile(archive) as z:
        for key,item in receipt['models'].items():
            model,image=key.rsplit('-',1)
            if item['status']=='ARCHITECTURE_NOT_REGISTERED':
                pending.append(dict(model=model,image=image,status='ENVIRONMENT_ARCHITECTURE_UNAVAILABLE',requires='Separate registry closure proof; no fabricated model graph'))
                continue
            raw=z.read(key+'.json');assert hashlib.sha256(raw).hexdigest()==item['graph_sha256'];g=json.loads(raw)
            if model=='glm51':
                tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files'])
                g=compose(g,[calls(tree,'vllm_ascend.ops.mla.AscendMultiHeadLatentAttention.__init__',g['image_digest'])])
            for path,h in g['source_files'].items():assert sha(SOURCE/image/path)==h
            graph_payloads[key+'.json']=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode()
            prefix='vllm_ascend/models/deepseek_v41/'
            paths=[prefix+'model.py',prefix+'vl_model.py',prefix+'vision.py'] if model=='deepseek_v41' else ['vllm/model_executor/models/deepseek_v2.py','vllm_ascend/ops/mla.py']
            framework_refs=[dict(path=p,sha256=g['source_files'][p]) for p in paths]
            if model=='glm51':
                config_path=OUT/'glm51-public-metadata/config.json';cfg=read(config_path)
                assert cfg['architectures']==['GlmMoeDsaForCausalLM'] and cfg['index_topk']==2048
                assert cfg['num_hidden_layers']>cfg['first_k_dense_replace'] and cfg['moe_layer_freq']==1
                assert cfg['dtype']=='bfloat16' and not cfg.get('quantization_config')
                text=(SOURCE/image/paths[0]).read_text(encoding='utf8')
                assert 'self.is_v32 = hasattr(config, "index_topk")' in text and 'is_sparse=self.is_v32' in text
                assert 'use_sparse=mla_modules.is_sparse' in (SOURCE/image/paths[1]).read_text(encoding='utf8')
            else:
                meta=item['metadata']['artifact_variants']['w4a8'];config_path=Path(meta['evidence'][0]['path']);cfg=read(config_path)
                text=(SOURCE/image/(prefix+'vision.py')).read_text(encoding='utf8')
                assert 'self.proj = nn.Linear(3 * config.vision_patch_size**2, config.vision_dim)' in text
                text=(SOURCE/image/(prefix+'model.py')).read_text(encoding='utf8')
                assert 'self.mlp = DeepseekV41MoE(' in text and 'self.v41_impl = get_v41_cp_classes()[1](' in text
            refs=product_refs+[dict(path=str(config_path),sha256=sha(config_path),kind='model_configuration')]
            context=dict(implementation=g['root'],image_digest=g['image_digest'],evidence=refs,
                deployment=dict(tp=2,pp=1,dp=1,pcp=1,dcp=1,eager=True,speculative=False,
                    quantization='none; no CLI override' if model=='glm51' else 'archived W4A8/W8A8; only quantization-independent exclusions here'),
                deployment_status='STATIC_DECLARED_PROFILE_NOT_DEVICE_EVIDENCE')
            for c in contracts:
                d=decision(c,model,image)
                if d is None:
                    pending.append(dict(model=model,image=image,internal_name=c['id'],status='SOURCE_REVIEW_PENDING_NOT_DYNAMIC_BRANCH'));continue
                state,reason,fact=d
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),
                    implementation=g['root'],image_digest=g['image_digest'],context_sha256=digest(context),
                    exclusion=dict(state=state,reason=reason,decisive_fact=fact,evidence=framework_refs+refs,confidence='HIGH'))
                prediction=compile_prediction(c,g,specs,review,ADAPTERS,predict,context)
                assert prediction['state']=='EXPECTED_CLOSED'
                results.append(dict(model=model,image=image,internal_name=c['id'],review=review,context=context,prediction=prediction))
    graph_archive=OUT/'a4-exclusion-graphs-20261212.zip'
    with zipfile.ZipFile(graph_archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in graph_payloads.items():z.writestr(name,raw)
    out=dict(status='PARTIAL_REVIEW_NOT_A4_FREEZE',results=results,pending=pending,identity_receipt='a4-corrected-identities-20261212.json',
        graph_archive=dict(path=graph_archive.name,sha256=sha(graph_archive),members={n:hashlib.sha256(v).hexdigest() for n,v in graph_payloads.items()}),qualification_granted=False)
    (OUT/'a4-corrected-exclusions-20261212.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({key:sum(r['model']+'-'+r['image']==key for r in results) for key in receipt['models']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('product');main(p.parse_args().product)
