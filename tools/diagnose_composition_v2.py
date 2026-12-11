"""A1: preserve v2 and diagnose every unknown condition against its sealed rules."""
import argparse, collections, hashlib, importlib.util, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
CATEGORIES=('missing_component_protocol','architecture_wiring_not_extracted','producer_consumer_not_derived','lifecycle_recovery_not_mapped','residual_global_gate')

def load(path):
    spec=importlib.util.spec_from_file_location('a1_sealed_rules',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.REGISTRY
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def diagnose(row,rule,wiring):
    details=[]
    protocols=rule.get('protocols',[])
    for condition,proof in row['conditions'].items():
        if proof['state']=='MATCHED':continue
        categories=[];facts=[]
        if not protocols:
            categories.append('missing_component_protocol');facts.append('No protocol in the frozen role rule.')
        elif condition=='component_protocol':
            facts.append('Protocol exists; v2 from_protocols additionally ANDs this condition with model-role wiring.')
        if not wiring or wiring.get('conditions',{}).get(condition,{}).get('state')!='MATCHED':
            categories.append('architecture_wiring_not_extracted');facts.append('Frozen model_role_wiring has no matching proof for this condition.')
        if condition=='producer_consumer':
            categories.append('producer_consumer_not_derived')
            facts.append('Component consumers are declared, but no reviewed model edge joins them.' if protocols else 'Component and model edges are missing.')
        if condition=='lifecycle_recovery':
            categories.append('lifecycle_recovery_not_mapped');facts.append('No model-level proof joins the component recovery contract to the request-state owner.')
        if any(v.startswith('UNDECLARED_COMPOSITION') for v in row['static_gate']['missing']):
            categories.append('residual_global_gate');facts.append('Role has no declared adapter pattern in the shared gate.')
        details.append(dict(condition=condition,old_state=proof['state'],categories=list(dict.fromkeys(categories)),facts=facts))
    primary=('missing_component_protocol' if not protocols else 'architecture_wiring_not_extracted')
    return dict(public_name=row['public_name'],internal_name=row['internal_name'],row=row['row'],role=row['component_role'],
        unknown_conditions=details,primary_category=primary,component_protocols=[p['component'] for p in protocols],
        wiring_present=bool(wiring),old_missing=row['missing_components_or_proofs'],
        known_absence='NO_VISION_TOWER' if row['component_role'].startswith('vision.') else None,
        proposed_change=('Emit an evidenced negative for absent vision rather than an unknown.' if row['component_role'].startswith('vision.') else
            'Extract source/config wiring and evaluate each contract boundary against component protocol, all consumers, storage ownership and recovery. Missing implemented adapter is a negative, not an unspecified dynamic branch.'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('product');a=ap.parse_args()
    product=Path(a.product);registry=load(product/'fault_injection/b3/component_rules.py')
    out=DOC/'weekend-20261211';out.mkdir(exist_ok=True)
    reports=[]
    for path in sorted((DOC/'composition-predictions-v2-20261211').glob('v2lite-*.json')):
        old=json.loads(path.read_bytes())
        assert sha(product/'fault_injection/b3/component_rules.py')==old['gate_identity']['component_registry_sha256'],'USE_V2_SEALED_RULES'
        image=registry['images'][old['image_digest']];wiring=image['model_role_wiring'].get(old['implementation'].replace(':','.'),{})
        rows=[diagnose(r,image['roles'].get(r['component_role'],{}),wiring.get(r['component_role'])) for r in old['faults'] if not r['static_gate']['eligible_for_role_trial']]
        unique={r['public_name'] for r in rows}
        counts={c:len({r['public_name'] for r in rows if any(c in d['categories'] for d in r['unknown_conditions'])}) for c in CATEGORIES}
        report=dict(model=old['id'],prediction_sha256=sha(path),image_digest=old['image_digest'],
            public_names_total=len({r['public_name'] for r in old['faults']}),variants_total=len(old['faults']),
            unknown_public_names=len(unique),unknown_variants=len(rows),
            category_public_counts_overlapping=counts,
            unknown_condition_public_counts={c:len({r['public_name'] for r in rows if any(d['condition']==c for d in r['unknown_conditions'])}) for c in old['faults'][0]['conditions']},
            primary_category_public_counts=dict(collections.Counter({n:next(r['primary_category'] for r in rows if r['public_name']==n) for n in unique}.values())),rows=rows)
        (out/(old['id']+'-a1.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        reports.append({k:v for k,v in report.items() if k!='rows'})
    summary=dict(schema='dcat.predictor-v3.a1',v2_preserved=True,models=reports,
        findings=['65 public names expand to 67 internal variants; both denominators are kept.',
            'The five unknown flags are coupled by missing model_role_wiring, even where component protocols already exist.',
            'Known absent vision is a negative; absent adapter support must be distinguished from an unresolved runtime branch.',
            'Dynamic predictions must identify selector/config and both alternatives; no target-count based promotion.'],
        changes=['Extract exact model constructor/call/config edges and component recovery owners.',
            'Evaluate each fault boundary with the same pure gate used at runtime.',
            'Return evidence-backed predicted open/closed with confidence; retain actual dynamic selectors only.',
            'Calibrate Qwen histories retrospectively, freeze new model predictions before new windows.'])
    (out/'a1-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# A1：v2 待确认诊断','', '旧预测不修改。65 个公开名称对应 67 个内部变体；下面分别计数。','', '| 镜像 | 待确认名称/变体 | 缺组件协议 | 架构接线未抽取 | 生产消费未推导 | 恢复未对应 | 门槛残留 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in reports:lines.append('| '+r['model']+' | '+str(r['unknown_public_names'])+'/'+str(r['unknown_variants'])+' | '+' | '.join(str(r['category_public_counts_overlapping'][c]) for c in CATEGORIES)+' |')
    lines+=['','各原因可重叠，不加总。每个内部变体的五项条件、原始 UNKNOWN、现存协议和缺口见同目录 `*-a1.json`。',
      '', '主要问题：v2 把组件协议与模型接线五项逐一相与；模型接线缺失时，已有协议的组件也全部显示 UNKNOWN。需要补源码和配置推导，不能把 UNKNOWN 批量改成通过。',
      '', '无视觉塔应给有依据的不可开。已有模型/组件路径、但缺运行时适配器，也应明确不可开及缺失适配器；仅确实由配置或运行条件选择的分支允许待确认。',
      '', '修改顺序：构造/调用边→契约边界与全部消费者→共享和生命周期→预测与运行时同门槛→Qwen 回溯校准→四模型冻结。']
    (out/'a1-diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k in ('model','unknown_public_names','unknown_variants','category_public_counts_overlapping')} for r in reports]))

if __name__=='__main__':main()
