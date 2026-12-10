"""Evidence-derived documentation, never a runtime admission/registration input."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/v1.1-20261206/entry-audit-20261207'
STATES = ('满足', '限定范围满足', '效果代理', '未实现', '未验证', '不适用')
DEPLOYMENTS = ('original_026', 'original_new_image', 'new_model_new_image')
AXES = ('object', 'timing', 'readers_and_scope', 'recovery')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(path, pointer=''):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path), pointer=pointer)


def valid_live(result):
    counts = result.get('counts', [])
    return (result.get('status') == 'INDEPENDENTLY_PASSED'
            and result.get('same_instance_bitwise_restored') is True
            and result.get('audit_zero') is True
            and result.get('consumer_verification') == 'HIT_AND_CONSUMER_PROVEN'
            and not result.get('unrecognized_reader_targets')
            and sorted(c.get('rank', -1) for c in counts) == [0, 1]
            and all(c.get('failed') == 0 and c.get('consumed', 0) > 0 for c in counts))


def load_live(manifest):
    out = {d: {} for d in DEPLOYMENTS}
    sources = []
    for path in sorted(DOC.glob('p3-w*-independent-review-20261210.json')):
        review = read(path)
        if review['source_manifest_sha256'] != manifest:
            continue
        daily = review.get('daily', {})
        if not daily:
            continue  # A representative role does not validate every recipe in that role.
        dep = {'026': 'original_026', 'qwen4': 'original_new_image'}[daily['profile']]
        assert daily['source_manifest_sha256'] == manifest, 'DAILY_IDENTITY_MISMATCH'
        sources.append(reference(path))
        for name, result in daily['results'].items():
            # Later failed runs supersede earlier passes in the same identity/deployment.
            out[dep][name] = dict(passed=bool(valid_live(result)),
                evidence=reference(path, '/daily/results/' + name), result=result)
    return out, sources


def state_for(variant, dep, live, policy, generic=False, row=None):
    name = variant['public_name']
    result = live[dep].get(name)
    if variant.get('ambiguous_public_name') and result and result['result'].get('internal_name') != variant['internal_name']:
        result = None
    refs = list(variant['contract_evidence'])
    if result:
        refs.append(result['evidence'])
    status = dict(conformance='未验证', execution='未验证', evidence=refs,
        reason='本固定候选尚缺该变体的实机闭环和四项契约核对。')
    if dep == 'new_model_new_image':
        assessment=policy.get('new_model_variant_applicability',{}).get(name)
        if assessment:
            assert assessment['state'] in STATES and assessment.get('evidence'), 'VARIANT_APPLICABILITY_EVIDENCE_REQUIRED'
            status.update(conformance=assessment['state'],reason=assessment['reason'])
            status['evidence'].extend(assessment['evidence'])
        elif name in policy.get('new_model_binding_gap_names',[]):
            status.update(current_binding='未实现',reason=policy['new_model_scope_evidence']['reason'])
            status['evidence'].append(policy['new_model_scope_evidence'])
        return status
    if variant.get('static_conformance') == '效果代理':
        status.update(conformance='效果代理', reason=variant['difference'])
    if result:
        status['execution'] = '实机复核通过' if result['passed'] else '实机复核未通过'
    if result and result['passed'] and generic:
        status.update(conformance='限定范围满足', reason='固定原语、固定语义角色与本次请求范围；真实消费、逐位恢复及双 rank 审计通过，不扩展到其他目标或部署。')
    elif result and result['passed'] and status['conformance'] != '效果代理':
        reviewed=variant.get('semantic_review')
        if reviewed:
            status.update(conformance=reviewed['conformance'],reason=reviewed['scope'])
        else:
            status['reason'] = '实机执行通过；原故障的对象、时机、读取者范围仍待逐项语义复核，不能按旧入口等级自动升级。'
    return status


def summarize(contracts, generics):
    result = {}
    for dep in DEPLOYMENTS:
        variants = [v for r in contracts for v in r['variants']]
        c = Counter(v['deployments'][dep]['conformance'] for v in variants)
        g = Counter(v['deployments'][dep]['conformance'] for v in generics)
        result[dep] = dict(
            library_variant_states={s: c[s] for s in STATES},
            generic_states={s: g[s] for s in STATES},
            library_rows_with_original_contract_pass=sorted({r['row'] for r in contracts
                if any(v['deployments'][dep]['conformance'] in STATES[:2] for v in r['variants'])}),
            library_rows_with_proxy=sorted({r['row'] for r in contracts
                if any(v['deployments'][dep]['conformance'] == '效果代理' for v in r['variants'])}),
            generalization_original_contract_variants=c[STATES[0]]+c[STATES[1]],
            generalization_generic_primitives=g[STATES[0]]+g[STATES[1]],
            fidelity_proxy_variants=c['效果代理'],
            live_passed_proxy_variants=sum(v['deployments'][dep]['conformance']=='效果代理'
                and v['deployments'][dep]['execution']=='实机复核通过' for v in variants))
    return result


def completion_units(variant, policy):
    """Framework components stay unknown until instantiated F1 evidence exists."""
    return {dep:dict(
        component=dict(status='unknown',value=None,
            candidate_role_hint=variant.get('current_scope',variant.get('scope')),
            reason='等待 F1 实例化框架事实；角色名和 recipe 不能代替组件证据'),
        object=dict(contract_object=variant['contract_axes']['object'],
            implementation_scope=variant.get('current_scope',variant.get('scope')),
            difference=variant.get('difference')),
        fault_category=variant.get('fault_category',variant.get('parameters',{}).get('mode')),
        execution=dict(entry_hint=variant.get('entry_type','site_adapter'),
            actual_path_status=('observed_pending_F1_component_join' if variant['deployments'][dep]['execution']=='实机复核通过' else 'unknown'),
            reason='实际调用证据与 F1 声明关联；不从基类声明推断命中'),
        deployment=dict(policy['deployments'][dep],
            additional_framework_configuration='unknown until F1: EP, graph, prefix cache, speculative mode'),
        conformance=variant['deployments'][dep]['conformance'],
        execution_validation=variant['deployments'][dep]['execution'],
        evidence=variant['deployments'][dep]['evidence']) for dep in DEPLOYMENTS}


def generate():
    seed_path = DOC/'fault-contracts-41.source.json'
    seed = read(seed_path)
    policy_path = DOC/'p3-conformance-policy-20261210.json'
    policy = read(policy_path)
    assert sha(seed_path) == policy['source_contract_sha256'], 'CONTRACT_SEED_DRIFT'
    if policy.get('new_model_scope_evidence'):
        ref=policy['new_model_scope_evidence']
        assert sha(ROOT/ref['path'])==ref['sha256'],'NEW_MODEL_SCOPE_EVIDENCE_DRIFT'
    candidate = ROOT/'.codex-tmp/contracts-candidates/p3-core-r3-20261210'
    manifest = sha(candidate/'source-manifest.json')
    assert manifest == read(candidate/'prepare.json')['source_manifest_sha256']
    live, sources = load_live(manifest)
    primitive_path = DOC/'generic-primitive-contracts-20.source.json'
    primitives = read(primitive_path)
    assert primitives['source_manifest_sha256'] == manifest, 'PRIMITIVE_SOURCE_IDENTITY'
    source_files = read(candidate/'source-manifest.json')
    for reviewed in policy.get('semantic_reviews',{}).values():
        assert reviewed['source_manifest_sha256']==manifest and set(reviewed['axes'])==set(AXES), 'SEMANTIC_REVIEW_IDENTITY_OR_AXES'
        assert reviewed['conformance'] in STATES[:2], 'SEMANTIC_REVIEW_STATE'
        for source in reviewed['source_evidence']:
            assert source_files[source['path']]==source['sha256'], 'SEMANTIC_REVIEW_SOURCE'
    for item in primitives['contracts']:
        assert set(item['contract_axes']) == set(AXES), 'PRIMITIVE_AXES'
        for source in item['source_evidence']:
            assert source_files[source['path']] == source['sha256'], 'PRIMITIVE_FILE_IDENTITY'
    public_counts = Counter(name for r in seed['contracts'] for impl in r['current_implementations'] for name in impl['public_names'])
    contracts = []
    for i, original in enumerate(seed['contracts']):
        row = dict(original)
        row['historical_registration'] = row.pop('current_registration', None)
        row['variants'] = []
        for impl in original['current_implementations']:
            for name in impl['public_names']:
                override = policy['variant_overrides'].get(name, {})
                proxy = impl['fidelity']=='effect_proxy' or override.get('conformance')=='效果代理'
                variant = dict(public_name=name, internal_name=impl['internal_name'],
                    ambiguous_public_name=public_counts[name]>1,
                    fault_category=impl['handler'],entry_type=impl['entry_type'],
                    static_conformance='效果代理' if proxy else '未验证',
                    difference=override.get('reason', impl['difference']),
                    contract_axes=dict(original['equivalence_criteria']),
                    current_scope=impl['logical_scope'],
                    contract_evidence=[reference(seed_path, '/contracts/'+str(i)), reference(policy_path)])
                reviewed=policy.get('semantic_reviews',{}).get(name)
                if reviewed:
                    assert reviewed['internal_name']==impl['internal_name'], 'SEMANTIC_VARIANT_MISMATCH'
                    variant['semantic_review']=reviewed
                variant['deployments'] = {d:state_for(variant,d,live,policy,row=row['row']) for d in DEPLOYMENTS}
                variant['completion_units']=completion_units(variant,policy)
                row['variants'].append(variant)
        row['deployments'] = {}
        for dep in DEPLOYMENTS:
            states = {v['deployments'][dep]['conformance'] for v in row['variants']}
            conformance = next(iter(states)) if len(states)==1 else '未验证'
            reason = '逐变体查看；混合状态不合并成原机理通过。' if states else '无独立注册实现；配置、工具关联和待开发项分开记录。'
            if row['row'] in policy['out_of_runtime_scope_rows']:
                conformance='不适用'; reason='本运行时验证线不具备契约对象；详见适用范围决定，不表示历史故障不存在。'
            row['deployments'][dep] = dict(conformance=conformance, reason=reason,
                variant_names=[v['public_name'] for v in row['variants']],
                evidence=[reference(seed_path, '/contracts/'+str(i)), reference(policy_path)])
        contracts.append(row)
    generic = []
    for i, item in enumerate(primitives['contracts']):
        v=dict(item, contract_evidence=[reference(primitive_path, '/contracts/'+str(i))])
        v['deployments']={d:state_for(v,d,live,policy,generic=True) for d in DEPLOYMENTS}
        v['completion_units']=completion_units(v,policy)
        generic.append(v)
    assert sorted(r['row'] for r in contracts)==list(range(1,42))
    assert len(generic)==20 and len({g['public_name'] for g in generic})==20
    assert len({v['public_name'] for r in contracts for v in r['variants']})==45
    body=dict(schema_version=2, status='DOCUMENTATION_ONLY_NO_RUNTIME_ADMISSION',
        source_manifest_sha256=manifest, conformance_states=list(STATES),
        deployment_definitions=policy['deployments'],
        completion_unit_dimensions=['component','object','fault_category','execution','deployment','conformance','evidence'],
        counting_policy='按内部实现+公开名计变体；同一公开名的不同内部实现不合并。代理静态标注不等于实机通过，另列已通过代理数。库行覆盖按集合统计，不与通用原语混加。',
        evidence_sources=sources, contracts=contracts, generic_contracts=generic,
        summary=summarize(contracts,generic), qualification_granted=False)
    return body


def render(body):
    lines=['# 契约符合程度与部署状态', '',
        '由 `tools/generate_p3_contract_status.py` 生成。判断轴：对象、时机、读取者与范围、恢复。入口变化本身不降级。', '',
        '效果代理是实现的语义标注，不表示本候选已实测通过；执行状态和证据在 JSON 中另列。角色代表项通过不转记到同角色其他配方。历史资格不转记到当前候选。', '',
        '| 部署 | 原机理满足变体 | 满足的通用原语 | 效果代理变体 | 其中本候选实机通过 |', '|---|---:|---:|---:|---:|']
    for dep,s in body['summary'].items():
        lines.append(f"| {body['deployment_definitions'][dep]['label']} | {s['generalization_original_contract_variants']} | {s['generalization_generic_primitives']} | {s['fidelity_proxy_variants']} | {s['live_passed_proxy_variants']} |")
    lines += ['', '| 库行 | 原文对象 | 原环境原镜像 | 原环境新镜像 | 新环境 |', '|---|---|---|---|---|']
    for r in body['contracts']:
        cells=[]
        for dep in DEPLOYMENTS:
            variants=r['variants']; states=sorted({v['deployments'][dep]['conformance'] for v in variants})
            cells.append(' / '.join(states) if len(states)>1 else r['deployments'][dep]['conformance'])
        lines.append('| '+ ' | '.join([str(r['row']),r['reference_fault'],*cells])+' |')
    lines += ['', '## 通用原语（独立于库行）', '', '| 名称 | 语义范围 | 原环境原镜像 | 原环境新镜像 | 新环境 |', '|---|---|---|---|---|']
    for v in body['generic_contracts']:
        lines.append('| '+' | '.join([v['public_name'],v['scope'],*[v['deployments'][d]['conformance'] for d in DEPLOYMENTS]])+' |')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    body=generate()
    outputs={'fault-contracts-41.json':json.dumps(body,ensure_ascii=False,indent=2)+'\n',
             'fault-contracts-deployment-status-20261210.md':render(body)}
    for name,value in outputs.items():
        path=DOC/name
        if args.check:
            assert path.read_text(encoding='utf-8')==value, 'GENERATED_STATUS_STALE:'+name
        else:
            path.write_text(value,encoding='utf-8',newline='\n')
    print(json.dumps(body['summary'],ensure_ascii=False))


if __name__=='__main__':main()
