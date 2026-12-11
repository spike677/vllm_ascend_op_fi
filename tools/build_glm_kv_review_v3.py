"""GLM decoder KV writer/readers, limited to existing post-RoPE providers."""
import copy
import hashlib
import json
import zipfile
from pathlib import Path
from framework_analysis.composition_v3 import compile_facts, digest
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE, LOCAL

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'
BACKEND='vllm_ascend.attention.attention_v1.AscendAttentionBackendImpl'


def main():
    specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']
               if c['role']=='attention.new_key_all_layers' and c['kind']=='kv' and not c['id'].endswith('_pre')]
    assert len(contracts)==12
    archive=OUT/'glm-runner-composed-graphs-v3.zip'
    receipt=json.loads((OUT/'glm-runner-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    results=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256']
            graph=json.loads(raw)
            for name,h in graph['source_files'].items():
                assert hashlib.sha256((SOURCE/image/name).read_bytes()).hexdigest()==h
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            refs=[evidence(tree,s) for s in [
                'vllm.model_executor.models.glm4.Glm4ForCausalLM.__init__',
                'vllm.model_executor.models.glm4.Glm4Attention.__init__',
                'vllm.model_executor.models.glm4.Glm4Attention.forward']+
                [BACKEND+'.'+n for n in ('do_kv_cache_update','reshape_and_cache','forward',
                    'forward_impl','_get_fia_params','forward_fused_infer_attention','forward_paged_attention')]]
            writer=[c for c in graph['calls'] if c['method'] in (BACKEND+'.reshape_and_cache',BACKEND+'.do_kv_cache_update')
                    and c['callee']=='DeviceOperator.reshape_and_cache']
            assert len(writer)==2
            # The chosen deployment is causal, eager, no sink/window, PCP=DCP=1,
            # one request. Its live provider rejects cache sharing and records
            # actual cache reads; fresh-prefill bypass does not count as a read.
            fia=[c for c in graph['calls'] if c['method']==BACKEND+'.forward_fused_infer_attention'
                 and c['callee']=='DeviceOperator.npu_fused_infer_attention_score']
            pa=[c for c in graph['calls'] if c['method']==BACKEND+'.forward_paged_attention'
                and c['callee']=='torch_npu._npu_paged_attention']
            assert len(fia)==len(pa)==1
            readers=fia+pa
            for c in writer:
                assert c['keywords']['key_cache']=='self.key_cache' and c['keywords']['value_cache']=='self.value_cache'
            for c in readers:
                assert c['keywords']['key_cache']=='self.key_cache' and c['keywords']['value_cache']=='self.value_cache'
            spec=next(s for s in specs if s['image']==image and s['component']=='KV.paged_attention')
            edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=w['id'],consumer=r['id'],
                argument_mapping={'writer.key_cache':'self.key_cache','reader.key_cache':'self.key_cache',
                    'writer.value_cache':'self.value_cache','reader.value_cache':'self.value_cache',
                    'ownership':'slot_mapping and block_table must resolve to the same live request ticket and block generation'},
                reason='Persistent backend fields carry the same allocation from the actual writer to the paged reader; this is not a lexical return-value edge. Fresh-prefill direct K/V is not proof of a cache read.',
                evidence=refs) for w in writer for r in readers]
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[c['id'] for c in writer],consumer_calls=[c['id'] for c in readers],edges=edges,
                consumer_mapping=[dict(spec_consumer=c,calls=[r['id'] for r in readers]) for c in spec['consumers']])
            meanings=dict(component_protocol='GLM explicitly constructs ordinary causal Attention; its post-RoPE K/V feed the reviewed Ascend full-attention cache backend.',
                producer_consumer='Both actual writer entries update the same key/value cache fields used by eager FIA and PA. Prefill may consume direct operands; decode/cache-read evidence remains mandatory.',
                sharing='No KV sharing target, sink, sliding window, speculative branch or context parallelism. A per-request slot ledger records storage, allocation generation, actual written slots and later legal rewrites.',
                unique_boundary='Every GLM self_attn.attn instance is selected. Cache tensors, BF16 ND layout, actual writer arguments and request slot mapping are verified before mutation.',
                lifecycle_recovery='Use the existing per-request lease ledger: drain readers, restore owned original slots only while allocation/writer generation still matches, verify bytes, release leases; reset contaminated full-attention request state or rebuild if reset is unavailable.')
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['actual request block allocator and backend cache view'],alias_policy='no cross-layer cache sharing; never restore over later legal writes')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='all selected actual backend objects; exact source and bound methods, live cache allocations and request tickets')
            checks['lifecycle_recovery'].update(lifetime='request allocation generation through last cache reader',recovery_action=meanings['lifecycle_recovery'],recovery_owner='slot ledger plus drained framework cache owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(graph),specifications_sha256=digest(specs),
                    implementation=graph['root'],image_digest=graph['image_digest'],selection=c['selection'],
                    boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=copy.deepcopy(checks),source_evidence=refs,
                    deployment_requirements=['TP2','PP1','PCP1','DCP1','eager','single request','BF16 ND cache','no prefix reuse','no speculative decoding','no KV sharing'],
                    branch_exclusions={'captured_graph':'eager','A5_mixed_chunk_split':'A2 and single request',
                        'sink_and_sliding_window':'backend validate rejects','encoder_and_cross_attention':'GLM causal decoder construction',
                        'context_parallel':'PCP1/DCP1 deployment'},
                    runtime_requirement='glm_causal_full_attention')
                facts=compile_facts(c,graph,specs,review)
                results.append(dict(image=image,internal_name=c['id'],review=review,facts=facts,
                    prediction='NOT_FROZEN',runtime_registry_join='PENDING'))
    (OUT/'glm-kv-semantic-review-v3.json').write_text(json.dumps(dict(results=results,
        graph_archive=archive.name,graph_receipt='glm-runner-composed-graphs-v3.json',qualification_granted=False),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(compiled=len(results),variants=len(contracts),frozen=False)))


if __name__=='__main__':main()
