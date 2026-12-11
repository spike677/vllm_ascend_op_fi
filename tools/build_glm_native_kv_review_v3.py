"""Native row41: V-cache tail, not the historical K-cache description."""
import copy
import hashlib
import json
import zipfile
from pathlib import Path
from build_glm_kv_review_v3 import ROOT,DOC,OUT
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL


def main(product):
    product=Path(product)
    code=product/'fault_injection/b3/native.py';text=code.read_text(encoding='utf-8')
    for literal in ('cache=self.impl.value_cache','range(cache.shape[-1]-32,cache.shape[-1])','r.native.consumed(token);r.native.restore(token)'):
        assert literal in text,literal
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    c=next(c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['id']=='b3.row41.kv_tail_corruption')
    kv=json.loads((OUT/'glm-kv-semantic-review-v3.json').read_bytes())
    archive=OUT/kv['graph_archive'];receipt=json.loads((OUT/kv['graph_receipt']).read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extra=[];pending=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            graph=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            old=next(p for p in kv['results'] if p['image']==image)['review']
            refs=old['source_evidence']+[evidence(tree,'vllm_ascend.attention.utils.using_paged_attention')]
            for r in refs:assert graph['source_files'][r['path']]==r['sha256']
            spec=dict(image=image,image_digest=graph['image_digest'],component='GLM.Native_V_tail',
                boundary='actual decode writer slot in value_cache, immediately before eager paged FIA reads that same allocation',
                producer='reshape_and_cache writes the current request value row; engine notice and writer-byte comparison prove the selected slot',
                consumers=['eager FIA reads the exact same V-cache allocation through value argument and non-null block table'],
                binding='actual backend cache after warmup; trusted Native library SHA and ABI, all Workers, eager non-PA decode',
                recovery='Lease the current V row, zero last 32 columns of every local head, execute the real FIA reader once, mark consumed, restore exact bytes and release the Native region; drain/reset request state.',
                conditions=['one request; one decode token with token_start > 0','BF16 ND cache and head_size >= 32','no FULL_DECODE_ONLY PA branch or 512-head PA fallback','no speculative, prefix sharing, external KV owner or context parallelism'],
                semantics='Current implementation is a V-cache tail effect proxy. It does not reproduce an established historical K-cache mechanism.',
                source_evidence=refs,runtime_qualification=False)
            extra.append(spec)
            item=copy.deepcopy(next(iter(old['boundaries'].values())))
            readers={x['id'] for x in graph['calls'] if x['callee']=='DeviceOperator.npu_fused_infer_attention_score'}
            item['consumer_calls']=[x for x in item['consumer_calls'] if x in readers];assert len(item['consumer_calls'])==1
            item.update(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=item['consumer_calls'])])
            item['edges']=[e for e in item['edges'] if e['consumer'] in readers]
            checks=copy.deepcopy(old['condition_reviews'])
            changes=dict(component_protocol=spec['producer'],producer_consumer=spec['consumers'][0],
                sharing='Only one current-request V row is leased. Slot generation and actual writer bytes must agree; the original row is restored immediately after its reader.',
                unique_boundary='Exact value cache pointer/span, current engine page ticket, one decode token and per-head tail; no substitution of a K-cache or full prefill row.',
                lifecycle_recovery=spec['recovery'])
            for k,v in changes.items():checks[k].update(reason=v,evidence=refs)
            checks['sharing'].update(storage_owners=['current request V-cache row'],alias_policy='Native lease; no restore over another allocation generation')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='actual writer slot, value allocation and real paged FIA reader')
            checks['lifecycle_recovery'].update(lifetime='one real FIA invocation',recovery_action=spec['recovery'],recovery_owner='Native lease owner and request-state owner')
            review=dict(contract=c['id'],graph_sha256=digest(graph),implementation=graph['root'],image_digest=graph['image_digest'],
                selection=c['selection'],condition_reviews=checks,source_evidence=refs,boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},
                runtime_requirement='glm_native_vtail',product_implementation_review=dict(path=str(code.resolve()),sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
                    actual_region='V cache',historical_region='unconfirmed; legacy contract text says K',fidelity='effect_proxy'))
            pending.append((image,graph,review))
    specs=base+extra;results=[]
    for image,g,r in pending:
        r['specifications_sha256']=digest(specs)
        results.append(dict(image=image,internal_name=c['id'],review=r,facts=compile_facts(c,g,specs,r),prediction='NOT_FROZEN'))
    supplement=OUT/'glm-native-kv-component-specs-v3.json'
    supplement.write_text(json.dumps(dict(entries=extra,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    (OUT/'glm-native-kv-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=kv['graph_receipt'],
        specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),actual_region='V cache',frozen=False)))


if __name__=='__main__':
    import sys
    main(sys.argv[1])
