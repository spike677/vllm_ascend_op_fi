"""Inventory actual observer dependencies; distinguish importing from installing."""
import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
FACTS=set('capability_inventory model_profile model_roles role_profiles role_binding component_registry component_rules runner_adapters runner_source_contracts reviewed_runner_contracts readonly_v2_rows readonly_api_profile group kv_cache_identity source_contracts stack reviewed_source_contracts reviewed_source_contracts_030 reviewed_source_contracts_qwen4 environment component_interfaces component_profile'.split())
PROOF=set('runtime runner_control runner_control_strict reviewed_component_readers daily_consumers opaque_consumers operator_readers consumer_aliases frame_evidence effect_changes request_state_reset daily_recovery control_contract contract_runtime deployment_bindings foundation_binding foundation_protocol execution_policy tp_execution_policy kv_release_contracts kv_release_contract_protocol kv_release_contract_monitor kv_slot_contract kv_head_contract kv_route_contract kv_writer_fragment kv_reader_fragment vocabulary_contract storage weights weight_trace quant_trace acceptance_trace kv_trace misdirect_trace native_trace prepared_linear prepared_runtime'.split())


def scan(product):
    product=Path(product);folder=product/'fault_injection/b3'
    files={p.stem:p for p in folder.glob('*.py')}
    graph={};docs={}
    for name,path in files.items():
        tree=ast.parse(path.read_bytes());docs[name]=ast.get_docstring(tree) or ''
        deps=set()
        for n in ast.walk(tree):
            if isinstance(n,ast.ImportFrom) and n.level==1:
                if n.module:deps.add(n.module.split('.')[0])
                else:deps.update(a.name for a in n.names)
        graph[name]=deps&files.keys()
    roots={name for name in files if name.endswith('_observer')}|{'role_observations','survey','survey_compare','contract_survey'}
    # Full static dependency closure is an upper bound, not proof a hook runs.
    selected=set();pending=list(roots)
    while pending:
        name=pending.pop()
        if name in selected:continue
        selected.add(name);pending.extend(graph[name]-selected)
    rows=[]
    for name in sorted(selected):
        category='FRAMEWORK_FACTS' if name in FACTS else 'EXECUTION_PROOF' if name in PROOF else 'DIAGNOSTIC_OR_SHARED_HELPER'
        if name=='contract_observer':
            category='FRAMEWORK_FACTS'
            reason='request_rows reads actual framework rows; ReadonlyObserver/ObserveMode are explicit diagnostic capture, not daily installation'
        elif name in roots:
            reason='Explicit capture/survey entry; retain for diagnostic/qualification evidence; daily Runtime does not install this observer'
        elif category=='FRAMEWORK_FACTS':
            reason='Read source-selected objects/metadata; retain access and guards, do not infer mapping from a trace'
        elif category=='EXECUTION_PROOF':
            reason='Execution/consumer/ownership/recovery evidence remains required; no retirement based on static support'
        else:
            reason='Dependency of diagnostic capture; may also expose shared helpers, so importing is not treated as active observation'
        path=files[name]
        rows.append(dict(path=str(path.relative_to(product)).replace('\\','/'),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            category=category,reason=reason,module_description=docs[name],direct_dependencies=sorted(graph[name]),
            imported_by=sorted(k for k,v in graph.items() if name in v),deleted=False))
    for path in sorted((product/'experiments/v11_20261206').glob('test_*.py')):
        text=path.read_text(encoding='utf8')
        if any('b3.'+root in text for root in roots):
            rows.append(dict(path=str(path.relative_to(product)).replace('\\','/'),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                category='DEVELOPMENT_TEST',reason='CPU tests for retained observation helpers; not installed as runtime hook',deleted=False))
    result=dict(schema='m2.observer-dependency-classification.v1',scope='current candidate observer roots plus static local dependency closure and direct CPU tests',
        historical_85_list_available=False,owner_approved_actual_scope=True,roots=sorted(roots),
        counts=dict(Counter(r['category'] for r in rows)),files=rows,
        daily_change='RoleBinder registry path disables trace-derived quant selection and structural role fallback; Runtime normal daily mode has no contract_store observer installation.',
        retained_boundaries='Actual numeric consumption, owned-page lifetime and restoration are still execution evidence.',
        no_claim='Static import reachability does not prove a hook is running; no files deleted; historical 85 count is not asserted.')
    (DOC/'m2-observer-classification-20261211.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(files=len(rows),counts=result['counts'],roots=len(roots))))


if __name__=='__main__':scan(sys.argv[1])
