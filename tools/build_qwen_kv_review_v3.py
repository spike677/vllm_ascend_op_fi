"""Full-attention KV joins for Qwen; GDN state is outside this contract."""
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
from build_glm_kv_review_v3 import DOC,OUT,BACKEND


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']=='attention.new_key_all_layers']
    assert len(contracts)==17
    archive=OUT/'qwen-rope-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-rope-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extras=[];pending=[];graphs={}
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            symbols=[BACKEND+'.'+n for n in ('do_kv_cache_update','reshape_and_cache','forward','forward_impl','_get_fia_params','forward_fused_infer_attention','forward_paged_attention')]
            symbols+=['vllm.model_executor.layers.attention.attention.Attention.forward','vllm.model_executor.layers.attention.attention.unified_attention_with_output']
            g=compose(g,[calls(tree,s,g['image_digest']) for s in symbols])
            refs=next(p['review']['source_evidence'] for p in json.loads((OUT/'qwen-rope-semantic-review-v3.json').read_bytes())['results'] if p['image']==image)
            refs += [evidence(tree,s) for s in symbols+['vllm_ascend.attention.utils.using_paged_attention']]
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            writers=[c for c in g['calls'] if c['method'] in (BACKEND+'.do_kv_cache_update',BACKEND+'.reshape_and_cache') and c['callee']=='DeviceOperator.reshape_and_cache']
            fia=[c for c in g['calls'] if c['method']==BACKEND+'.forward_fused_infer_attention' and c['callee']=='DeviceOperator.npu_fused_infer_attention_score']
            pa=[c for c in g['calls'] if c['method']==BACKEND+'.forward_paged_attention' and c['callee']=='torch_npu._npu_paged_attention']
            fused=[c for c in g['calls'] if c['method']=='vllm_ascend.patch.worker.patch_qwen3_5.AscendQwen3NextAttention.forward' and c['callee']=='torch.ops.vllm.triton_split_qkv_rmsnorm_mrope']
            assert len(writers)==2 and len(fia)==len(pa)==len(fused)==1
            for c in writers+fia+pa:
                assert c['keywords']['key_cache']=='self.key_cache' and c['keywords']['value_cache']=='self.value_cache'
            graphs[image]=g
            def edge(p,c,m,why):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs)
            for group in ('post','pre','native'):
                readers=fia if group=='native' else fia+pa
                reference=('The existing provider executes a private identity-rotation reference (cos=1, sin=0) to obtain normalized pre-RoPE K. Its scale is then used to quantize actual post-RoPE K; this is not mutation of the original pre-RoPE operand.' if group=='pre' else '')
                recovery=('Native leases only the actual current V row, zeros its last 32 columns per head immediately before FIA, executes one reader, restores exact bytes and releases the region.' if group=='native' else 'Drain actual cache readers; restore owned request slots only while allocation and last-writer generations match; verify bytes and release the per-request ledger.')
                recovery+=' Reset downstream full-attention and GDN request state under all-worker ownership proof or rebuild.'
                names=['actual full-attention writer consumes fused K/V','paged FIA consumes the same cache allocation']+([] if group=='native' else ['paged attention consumes the same cache allocation'])
                spec=dict(image=image,image_digest=g['image_digest'],component='QwenDense.KV.'+group,
                    boundary='actual full-attention K/V writer slots and later cache reader in the same request allocation generation',
                    producer='Fused QK normalization/MRope returns K/V; selected backend writes those actual values to cache. '+reference,
                    consumers=names,binding='after complete dense decoder and full-attention parent selection; actual cache layout, writer args, request rows, slot generation and consumer views checked live',
                    recovery=recovery,conditions=['eager BF16 ND cache; PP/PCP/DCP1; no prefix reuse, speculative decoding, external KV owner, shared cache, sink or window',
                    'only layer_type=full_attention; every GDN layer explicitly excluded','fresh-prefill direct K/V is not a cache-read proof; an actual cache reader is mandatory'],
                    semantics=('V-cache tail effect proxy, not a historical K-cache fault' if group=='native' else 'Named key quantization/new-slot redirection or generic K/V transform; '+reference),source_evidence=refs,runtime_qualification=False)
                extras.append(spec)
                ps=fused+writers;cs=writers+readers
                edges=[edge(fused[0],w,{'fused k/v':'Attention input -> actual backend key/value'},'Only the multimodal full-attention branch is selected. Writer binding verifies the same actual K/V and slot mapping; GDN storage is not a target.') for w in writers]
                edges += [edge(w,r,{'writer.key_cache':'self.key_cache','writer.value_cache':'self.value_cache','ownership':'request row, block allocation and writer generation'},'The backend retains the exact cache allocations across the writer and paged reader. Direct fresh-prefill operands cannot satisfy cache consumption.') for w in writers for r in readers]
                mappings=[dict(spec_consumer=names[0],calls=[w['id'] for w in writers])]+[dict(spec_consumer=n,calls=[r['id']]) for n,r in zip(names[1:],readers)]
                item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,producer_calls=[p['id'] for p in ps],consumer_calls=[c['id'] for c in cs],edges=edges,consumer_mapping=mappings)
                meanings=dict(component_protocol=spec['producer'],producer_consumer='All selected backend writers and reachable paged consumers are explicit; each actual call is joined by request/slot identity.',sharing='No cross-layer cache sharing; ledger owns only the selected request generation and must not restore over a later legal write.',unique_boundary='Exact full-attention parent/backend set, effective callables, cache pointers and layouts; exclude GDN and unrelated/MTP objects.',lifecycle_recovery=recovery)
                checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
                checks['sharing'].update(storage_owners=['request block allocator','actual per-layer backend cache views'],alias_policy='lease only current request slots; no cross-generation restore')
                checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact full-attention target set plus live writer/reader allocations')
                checks['lifecycle_recovery'].update(lifetime='request allocation through last reader, or one FIA invocation for Native V-tail',recovery_action=recovery,recovery_owner='per-request ledger or Native lease owner plus all-worker reset owner')
                for c in contracts:
                    selected='native' if c['kind']=='native_kv' else ('pre' if c['id'].endswith('_pre') else 'post')
                    if selected!=group:continue
                    review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,
                        boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=checks,runtime_requirement='qwen_full_attention_kv',
                        coverage='Complete full-attention layer set; excludes every linear_attention/GDN layer because its recursive cache is a different protocol')
                    pending.append((image,c,g,review))
    specs=base+extras;results=[]
    for image,c,g,review in pending:
        review['specifications_sha256']=digest(specs)
        results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN'))
    supplement=OUT/'qwen-kv-component-specs-v3.json';supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base)),indent=2)+'\n')
    archive=OUT/'qwen-kv-composed-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,g in graphs.items():
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(image+'.json',raw);records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    receipt=OUT/'qwen-kv-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-kv-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
