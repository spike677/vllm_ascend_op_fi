"""Reconcile source-only predictions with A2 facts without inventing a Runtime."""
import ast
import collections
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.entry_contract_catalog import REGISTRY


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def required(definition):
    keys=[];kind=definition['kind'];handler=definition['handler']
    if kind in ('quant','input','native_input') or handler=='weight_scale':keys+=['quant.dynamic']
    if kind=='rope' or (kind=='kv' and definition.get('scale_source')=='pre'):
        keys+=['rope.attention']
        if definition.get('scale_source')=='pre':keys+=['rope.kernel']
    if kind in ('attention','alias','native_attention','native_kv','kv'):keys+=['attention.backend']
    if kind in ('native_input','native_attention'):keys+=['native.decoder','native.norm']
    if kind=='sampling':keys+=['sampling.exponential']
    if kind=='communication':keys+=['tp.parallel_state','tp.communicator']
    if handler=='vocabulary_zero':keys+=['legacy.lm_head']
    if kind in ('transient','quant','input','matmul','attention','alias','rope'):
        keys+=['gdn.device','gdn.kernel']
    return sorted(set(keys))


def main(revision):
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    old=ROOT/'.codex-tmp/contracts-candidates/b-cpu-r2-20261209'
    before=json.loads((old/'source-manifest.json').read_bytes())
    after=json.loads((candidate/'source-manifest.json').read_bytes())
    changed=[dict(path=n,before=before.get(n),after=after.get(n)) for n in sorted(set(before)|set(after)) if before.get(n)!=after.get(n)]
    for n,h in after.items():assert sha(ROOT/n)==h,('STALE_CANDIDATE',n)
    product=[r for r in changed if r['path'].startswith(('fault_injection/','dcatpfi_tools/','src/'))]
    assert [r['path'] for r in product]==['fault_injection/b3/runtime.py'],product
    old_raw=subprocess.check_output(['git','show','427d2bdc:fault_injection/b3/runtime.py'],cwd=ROOT)
    new_raw=(ROOT/'fault_injection/b3/runtime.py').read_bytes()
    def consumption(raw):
        node=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name=='Consumption')
        return b''.join(raw.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    assert consumption(old_raw)==consumption(new_raw)
    legacy_path='src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py'
    assert subprocess.check_output(['git','show','427d2bdc:'+legacy_path],cwd=ROOT)==(ROOT/legacy_path).read_bytes()
    cpu=json.loads((candidate/'cpu.json').read_bytes())
    import_dir=candidate/'sampler-import-confirmation'
    for n,h in json.loads((import_dir/'SHA256SUMS.json').read_bytes()).items():assert sha(import_dir/n)==h,n
    import_result=json.loads((import_dir/'stdout.txt').read_bytes())
    assert import_result['type']=='ModuleNotFoundError' and import_result['name']=='vllm_ascend.sample'
    reports={};predictions={};a2=json.loads((DOCS/'a2-component-model-20261209/name-state-reconciliation.json').read_bytes())
    names=sorted({r['public_name'] for r in REGISTRY['recipes'].values()})
    for profile,prior_key in [('026','026-qwen38-ca63-r1-bootstrap'),('qwen4','qwen38-w05')]:
        directory=candidate/('guard-audit-'+profile+'-r2')
        hashes=json.loads((directory/'SHA256SUMS.json').read_bytes())
        for n,h in hashes.items():assert sha(directory/n)==h,n
        check=json.loads((directory/'check.json').read_bytes());reports[profile]=check
        assert check['source_manifest_sha256']==sha(candidate/'source-manifest.json')
        assert check['tests']==dict(total=17,failures=0,errors=0,skipped=0)
        lookup={c['key']:c['observation']['admissible'] for c in check['source_checks']}
        lookup['legacy.lm_head']=all(c['admissible'] for c in check['legacy_lm_head'])
        prior={r['public_name']:r for r in a2[prior_key]}
        rows=[]
        for name in names:
            internal=[n for n,r in REGISTRY['recipes'].items() if r['public_name']==name]
            obligations=sorted({k for n in internal for k in required(RECIPES[n])})
            rejected=[k for k in obligations if not lookup[k]]
            known_false=list(prior[name].get('known_false',[]))
            differences=[]
            if 'MULTI_REQUEST_BATCH_REQUIRED' in known_false:
                known_false.remove('MULTI_REQUEST_BATCH_REQUIRED')
                differences.append('A2 w05 max_num_seqs=1; V3 uses 8. This removes the configuration-only exclusion, not proof of actual batch consumption.')
            if rejected:differences.append('Added installed-source guards absent from A2 structural prediction: '+','.join(rejected))
            if profile=='qwen4' and name=='sampling.noise_bias':
                differences.append('Legacy sampling module is absent; import occurs before sampler type/source refusal and escapes the per-recipe boundary.')
            # Public shared admission overwrites the provider state until the
            # foundation is proved. Keep the provider refusal separately.
            provider_state='unavailable' if known_false or 'legacy.lm_head' in rejected else 'unknown'
            state='unavailable' if known_false else 'unknown'
            rows.append(dict(public_name=name,internal_names=internal,source_obligations=obligations,
                rejected_sources=rejected,known_false=known_false,predicted_state=state,
                predicted_provider_state=provider_state,
                provider_reason='LM_HEAD_SOURCE_CHANGED' if 'legacy.lm_head' in rejected else None,
                prior_a2_state=prior[name]['proposed_state'],prior_a2_reasons=prior[name].get('observed_reasons',[]),
                differences=differences or ['No source-only change to the A2 unknown state; fresh foundation and live binding remain required.'],
                catalogue_emitted=False,allowed=False,
                outstanding=['fresh C23/C36/C37/C38','actual class/function binding','dynamic geometry/layout/storage/lease conditions'],
                evidence_level='SOURCE_AND_PRIOR_FACTS_PREDICTION_NOT_RUNTIME'))
        assert len(rows)==65 and sum(len(r['internal_names']) for r in rows)==67
        predictions[profile]=dict(rows=rows,counts=dict(collections.Counter(r['predicted_state'] for r in rows)),
            runtime_executed=False,model_loaded=False,qualification_granted=False,
            catalogue_completion='BLOCKED_BY_SAMPLER_IMPORT' if profile=='qwen4' else 'REQUIRES_REAL_RUNTIME_CONFIRMATION')
        save(DOCS/('v3-r3-'+profile+'-offline-catalogue.json'),predictions[profile])
        save(DOCS/('v3-r3-'+profile+'-source-checks.json'),check)
    report=dict(status='BLOCKED_BEFORE_NEXT_DEVICE_WINDOW',updated_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        candidate=json.loads((candidate/'prepare.json').read_bytes()),changed_files=changed,
        unchanged_manifest_files=len(set(before)&set(after))-len([r for r in changed if r['before'] and r['after']]),
        product_changed_files=product,consumption_byte_identical=True,lm_head_provider_byte_identical=True,
        cpu={k:v for k,v in cpu.items() if k!='files'},cpu_receipt_sha256=sha(candidate/'cpu.json'),
        cpu_file_count=len(cpu['files']),
        installed_checks={n:dict(tests=r['tests'],installed_files=len(r['installed'])) for n,r in reports.items()},
        unique_cpu_tests=cpu['tests'],local_passed=cpu['tests']-cpu['skipped'],local_skips_completed_in_images=4,
        actual_new_runtime_catalogue_generated=False,predicted_name_count_per_image=65,
        additional_display_gap=dict(path='fault_injection/b3/contract_runtime.py:205',
            description='When shared admission is unproven, public entries overwrite provider reason/state with FOUNDATION_UNPROVEN; LM-head refusal remains in the underlying provider catalogue/checks.',
            product_modified=False),
        blocker=dict(path='fault_injection/b3/sampling.py:11',exception='ModuleNotFoundError / ImportError',
            missing_module='vllm_ascend.sample.sampler',
            call_chain=['Runtime.__init__','SemanticTargets.resolve(sampler.exponential_noise)','sampling.validate','import vllm_ascend.sample.sampler'],
            condition='Loaded completion runner has a sampler; V2 sample() asserts non-null sampler and invokes it for non-MTP requests.',
            cpu_reproduced=True,actual_image_import=import_result,
            actual_image_import_sha256=sha(import_dir/'SHA256SUMS.json'),product_changed_to_handle_this=False),
        first_source_check_attempt_preserved=True,
        tool_path_correction='0.26 quant.dynamic and native.decoder paths replaced by actual ca63 initialization source paths; no product/source contract was changed.',
        hardware_window_started=False,qualification_granted=False,tags_changed=False,latest_changed=False)
    save(DOCS/'v3-r3-guard-audit-review-20261209.json',report)
    inventory_path=DOCS/'runtime-guard-inventory-20261209.json'
    inventory=json.loads(inventory_path.read_bytes())
    save(DOCS/'runtime-guard-inventory-summary-20261209.json',dict(
        guard_candidates=len(inventory['guards']),device_conditions=sum(len(g['device_conditions']) for g in inventory['guards']),
        detail_path=inventory_path.name,detail_sha256=sha(inventory_path),
        scope=inventory['scope'],runtime_execution_claimed=False,qualification_granted=False))
    index=json.loads((DOCS/'current-evidence-index.json').read_bytes())
    for key,name in [('V3_guard_audit','v3-r3-guard-audit-review-20261209.json'),('F_device_guards','runtime-guard-inventory-summary-20261209.json')]:
        index['sources'][name]=sha(DOCS/name);index['phase_reports'][key]=name
    index['directives']['B']='R3_CPU_PASS_OFFLINE_SAMPLER_IMPORT_BLOCKER_NO_NEW_WINDOW'
    save(DOCS/'current-evidence-index.json',index)
    print(json.dumps(dict(candidate=revision,cpu=cpu['tests'],changed_product=len(product),predictions={k:v['counts'] for k,v in predictions.items()},blocker=report['blocker']['missing_module'])))


if __name__=='__main__':main(sys.argv[1])
