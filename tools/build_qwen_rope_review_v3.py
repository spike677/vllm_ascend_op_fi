"""Qwen fused MRope operand substitution, not a rotary-module output hook."""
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
from build_qwen_calibration_negatives_v3 import DOC,OUT


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']=='attention.rope']
    assert len(contracts)==2
    archive=OUT/'qwen-activation-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-activation-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    graphs={};extras=[];pending=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            g=json.loads(raw);tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            parent='vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3NextAttention.forward'
            kernel='vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope.triton_split_qkv_rmsnorm_mrope'
            g=compose(g,[calls(tree,kernel,g['image_digest'])])
            refs=next(p['review']['source_evidence'] for p in json.loads((OUT/'qwen-activation-semantic-review-v3.json').read_bytes())['results'] if p['image']==image)
            refs += [evidence(tree,kernel),evidence(tree,'vllm.model_executor.models.qwen3_next.Qwen3NextAttention.__init__')]
            if image=='qwen4':refs.append(evidence(tree,'vllm_ascend.patch.worker.patch_qwen3_5._uses_multimodal_rope'))
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            def one(callee):
                cs=[c for c in g['calls'] if c['method']==parent and c['callee']==callee];assert len(cs)==1;return cs[0]
            fused=one('torch.ops.vllm.triton_split_qkv_rmsnorm_mrope');attn=one('self.attn')
            assert fused['keywords']['cos_sin']=='cos_sin' and attn['arguments']==['q','k','v']
            # Check the actual defining parent, not another class in this file.
            resolved=tree.resolve(parent);source=(SOURCE/image/resolved['path']).read_text(encoding='utf-8')
            assert 'cos_sin = self.rotary_emb.cos_sin_cache[positions]' in source
            spec=dict(image=image,image_digest=g['image_digest'],component='QwenDense.fused_mrope',
                boundary='distinct full-attention parent, private cos_sin operand of fused split/QK-normalization/MRope',
                producer='Actual position-indexed rotary cache lookup; preserve the shared cache and replace only this call operand',
                consumers=['fused operation consumes replacement cos_sin','Attention consumes the resulting Q/K with unchanged V'],
                binding='after effective parent patch and dense decoder selection; actual multimodal MRope branch and complete full-attention parent set',
                recovery='Remove parent wrapper and private operand substitution after drain; reset downstream full-attention and GDN request state or rebuild.',
                conditions=['eager BF16 dense Qwen3.8; no SP/auxiliary/speculative branches','three position planes at fused boundary, valid bounds and exact cache lookup equality','one fused call per selected parent; actual schema and consumed operand recorded'],
                semantics='Position clip uses min(position,4095); position-row replacement uses (position+4095) modulo cache length. Neither mutates the shared rotary cache.',
                source_evidence=refs,runtime_qualification=False)
            extras.append(spec);graphs[image]=g
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[fused['id']],consumer_calls=[fused['id'],attn['id']],
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[fused['id']]),dict(spec_consumer=spec['consumers'][1],calls=[attn['id']])],
                edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=fused['id'],consumer=c['id'],
                    argument_mapping={'cos_sin':'fused MRope input','fused Q/K':'Attention query/key'},
                    reason='The named custom-op is both the intervention operand consumer and Q/K producer. Its returned Q/K are passed directly to the same parent Attention; the non-multimodal branch is excluded by the live predicate.',evidence=refs) for c in (fused,attn)])
            meanings=dict(component_protocol=spec['producer'],producer_consumer='; '.join(spec['consumers']),sharing='Rotary objects and read-only cache may be shared; injection ownership is the distinct parent and private operand.',unique_boundary='Exact full-attention parents, effective bound forward, multimodal configuration, cache geometry and source; GDN layers have no rotary intervention.',lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['read-only shared rotary cache','private replacement cos_sin operand'],alias_policy='no mutation of shared cache; distinct parent pins')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='full-attention parent identity, not shared rotary object identity')
            checks['lifecycle_recovery'].update(lifetime='one fused invocation plus downstream request state',recovery_action=spec['recovery'],recovery_owner='injector and all-worker drained reset owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,
                    boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=checks,runtime_requirement='qwen_fused_rope',
                    coverage='All full-attention parents; GDN layers explicitly excluded because they have no MRope boundary')
                pending.append((image,c,g,review))
    specs=base+extras;results=[]
    for image,c,g,review in pending:
        review['specifications_sha256']=digest(specs)
        results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN'))
    supplement=OUT/'qwen-rope-component-specs-v3.json';supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base)),indent=2)+'\n')
    archive=OUT/'qwen-rope-composed-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,g in graphs.items():
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(image+'.json',raw);records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    receipt=OUT/'qwen-rope-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-rope-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
