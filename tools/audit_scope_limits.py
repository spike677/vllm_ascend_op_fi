"""Trace overbroad scope rules to exact source lines; no automatic rewrites."""
import argparse,hashlib,json,re
from pathlib import Path

ROWS=[
('mla_recipes','C','fault_injection/b3/mla_admission.py','INITIAL_RECIPES','MLA model: all but three recipes refused','Historical V2-Lite three-recipe test scope','Delete model-wide allowlist; each fault uses its component conditions'),
('mla_topology','B','fault_injection/b3/mla_admission.py','INITIAL_TP2|EP_DISABLED|CP1|LAYER_LAYOUT','MLA model: TP2, EP off, CP1, no indexer','Attention projection/cache/rotary layout and group dependencies','Check only affected attention component; unrelated Norm/logits/MLP unaffected'),
('mla_source','B','fault_injection/b3/mla_admission.py','MODEL_SOURCE_CHANGED','All MLA recipes depend on one model source pin','Relevant component implementation and wiring must be known','Use per-component source and producer/consumer evidence'),
('group_count','C','fault_injection/b3/group.py','len\(self.members\) == 2|TOPOLOGY_VALIDATION_REQUIRED','Four sharding classes refuse N != 2','Actual partition and group facts required','Any N with verified shards/groups; prior TP2 testing is a label'),
('group_frame','B','fault_injection/b3/group.py','MULTI_REQUEST_OWNED_REGION_SKIPPED','Whole multi-request frame skipped for vocabulary/KV','Target request row ownership','Resolve exact request rows/slots; preserve unrelated rows'),
('group_control','B','fault_injection/b3/group.py','def actual_group','Control and audit cover TP only','All deployment Workers must acknowledge','Separate deployment-control roster/exchange from tensor-parallel data group'),
('kv_observer','B','fault_injection/b3/kv_backend_observer.py','SINGLE_LIVE_TICKET|SINGLE_REQUEST_METADATA','Only one request observed','Map rows, block tables and per-request notices','One joined record per request, no whole-frame skip'),
('mla_rope_requests','B','fault_injection/b3/mla_rope.py','SINGLE_REQUEST|MIXED_FRAME','Only single prefill/decode frame','Each actual rotary row must map to request/position','Use metadata row partitions; transform only selected request rows'),
('score_request','B','fault_injection/b3/measurement.py','EXACT_SINGLE_REQUEST','Prefix matching requires one stored request','Scoring must identify one concrete request choice','Allow exact request key in a batch; reject ambiguous prefix unless choice specified'),
('attention_protocol','B','fault_injection/b3/attention.py','AscendAttentionBackendImpl|SLIDING|FULL_CAUSAL','Exact class and full-causal checks govern whole recipe','Backend method/operand protocol and causal semantics per layer','Source-bound protocol adapter; unsupported layer excluded with reason'),
('runtime_layers','B','fault_injection/b3/runtime.py','for _,m in pairs:validate|B3_KV_BACKEND_ADAPTER_REQUIRED','Any invalid attention layer rejects all targets','Per-layer consumer/cache protocol','Filter each layer and retain structured exclusions'),
('runtime_kv_requests','B','fault_injection/b3/runtime.py','len\(self.request_ids\) != 1','Multi-request KV writer skipped','Per-request notice/slot/restoration ownership','Join each request; one original writer invocation and per-request ledger'),
('binding_model','B','fault_injection/b3/component_registry.py','M2_ARCHITECTURE_WIRING_REQUIRED','Unregistered model class refuses every component','Source-reviewed composition needed per fault','Common composition gate per fault; model name not the criterion'),
('binding_empty','B','fault_injection/b3/role_binding.py','if not result:|SEMANTIC_ROLE_UNRESOLVED','Missing role refuses its recipe','No matching target or ambiguous binding','Retain per-fault refusal; do not escalate to model-wide refusal'),
('decoder_empty','B','fault_injection/b3/model_roles.py','B3_DECODER_ADAPTER_REQUIRED','No decoder.layers aborts entire catalogue','Decoder roles missing; other roles may exist','Missing decoder affects decoder roles only'),
('prefix','B','dcatpfi_tools/b3_serve.py','enable_prefix_caching','Prefix enabled refuses service startup','Clean must reset prefix/request state','Allow prefix; use existing verified state reset and isolate if unproven'),
('effect_ranks','C','dcatpfi_tools/effect_consistency.py','\[0,1\]|len\(rows\)!=2','Effect review requires two ranks numbered 0,1','Complete actual Worker roster and process identity','Use declared roster and unique identities; reject missing/duplicate Workers'),
('equivalence_tp','C','dcatpfi_tools/equivalence.py','TP2_EAGER_REQUIRED|value\[.tp.\]!=2','Equivalence requires TP2','Same complete environment and eager execution','Any positive TP; compare full topology, retain eager requirement'),
('row26_geometry','B','fault_injection/b3/native_row26_join.py','3072|3276|5120','Only fault26 geometric ranges','Fault geometry and real producer/consumer alignment','Read actual shape; keep fault-specific geometric relation'),
('inventory_geometry','B','fault_injection/b3/capability_inventory.py','3072|3276|5120','Inventory can mark fault26 unavailable','Actual local width and residual alignment','Use actual geometry and expose affected fault only'),
('native_requests','B','fault_injection/b3/native.py','len\(r.request_ids\)!=1','Native residual whole frame skipped','Actual input/residual row mapping','Join request slices; preserve same one-call reader semantics'),
('quant_requests','B','fault_injection/b3/quant.py','len\(self.r.request_ids\)!=1','Residual input swap whole frame skipped','Full residual/input mapping','Use per-request mapping and no collective desynchronization'),
('pre_rope_requests','B','fault_injection/b3/rope.py','pre and len\(r.request_ids\)!=1','Pre-RoPE KV frame skipped','Pre/post rotary row association','Join exact slices; leave other requests unchanged'),
('deployment_foundation','A','fault_injection/b3/deployment_bindings.py','FOUNDATION_UNPROVEN|需要 eager','Whole deployment before control and eager prerequisites','Actual deployment-wide prerequisites','Retain; distinguish unsupported fault from unknown deployment'),
]

def main():
    p=argparse.ArgumentParser();p.add_argument('product');p.add_argument('output');a=p.parse_args()
    root=Path(a.product);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    result=[]
    for ident,category,name,pattern,old,cause,new in ROWS:
        path=root/name;raw=path.read_bytes();lines=raw.decode('utf-8').splitlines()
        refs=[dict(line=i,text=line.strip()) for i,line in enumerate(lines,1) if re.search(pattern,line)]
        result.append(dict(id=ident,category=category,path=name,sha256=hashlib.sha256(raw).hexdigest(),locations=refs,
            old_scope=old,actual_cause=cause,target_scope=new,status='AUDITED_PENDING_IMPLEMENTATION',implementation_commit=None))
    scan=[]
    pattern=r'TP2|SINGLE_REQUEST|\[0, ?1\]|len\([^\n]*request[^\n]*\)\s*!=\s*1|AscendAttentionBackendImpl|enable_prefix_caching'
    for folder in ('fault_injection/b3','dcatpfi_tools'):
        for path in sorted((root/folder).glob('*.py')):
            for i,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
                if re.search(pattern,line):scan.append(dict(path=path.relative_to(root).as_posix(),line=i,text=line.strip()))
    record=dict(schema='dcat.scope-audit.v1',source_commit='59c4e612458b98f14cb7919c782594feecf963e4',
        rows=result,additional_static_candidates=scan,scope='Current P3 product and host; frozen historical release trees unchanged',
        static_candidates_are_not_all_defects=True,qualification_granted=False)
    (out/'audit-v1.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(audited=len(result),static_candidates=len(scan),unlocated=[r['id'] for r in result if not r['locations']])))

if __name__=='__main__':main()
