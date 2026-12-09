"""Evidence-only full-schema inventory; does not register or admit operators."""
import collections
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from fault_injection.b3.module_contracts import RULES
from fault_injection.b3.quant_contract_join import quant_rules, DQ, QMM
from fault_injection.b3.parameter_observer import PARAMETER_RULES
from fault_injection.b3.logits_contract_join import LOGITS_RULES
from fault_injection.b3.vision_contract_join import rules as vision_rules
import torch

DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'


def main():
    known={}
    for scope,rules in [('module',RULES),('quant',quant_rules()),('parameter',PARAMETER_RULES),
                        ('logits',LOGITS_RULES),('vision',vision_rules())]:
        for rule in rules:known.setdefault(rule.schema,[]).append(dict(scope=scope,kind=rule.kind,inputs=rule.inputs))
    sources=[];schemas=collections.defaultdict(collections.Counter)
    for model in ('qwen38-w05','qwen4-w01'):
        root=ROOT/'.codex-tmp/v2-20261209'/model
        manifest=json.loads((root/'SHA256SUMS.json').read_bytes())
        counts=collections.Counter();pages=collections.Counter(); totals={}; cursors={}
        for p in sorted(root.glob('capture-page-*.json')):
            raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==manifest[p.name]
            for rank in json.loads(raw)['ranks']:
                rid=rank['rank'];assert rank['cursor']==cursors.get(rid,0)
                assert not rank.get('truncated') and not rank.get('errors')
                cursors[rid]=rank['next_cursor'];totals[rid]=rank['total_events'];pages[rid]+=1
                for e in rank['events']:
                    if e['kind']=='operator':schemas[e['schema']][model+':rank'+str(rid)]+=1;counts[rid]+=1
        assert cursors==totals and set(counts)=={0,1}
        sources.append(dict(source=model,rank_operator_events=dict(counts),rank_total_events=totals,
            manifest_sha256=hashlib.sha256((root/'SHA256SUMS.json').read_bytes()).hexdigest()))
    z=zipfile.ZipFile(ROOT/'.codex-tmp/v3-20261209/w02-review/originals.zip')
    manifest=json.loads(z.read('SHA256SUMS.json'));verified=0
    for name in z.namelist():
        if name in manifest:assert hashlib.sha256(z.read(name)).hexdigest()==manifest[name];verified+=1
        if name.startswith('module-baseline-capture-page-'):
            for rank in json.loads(z.read(name)):
                for e in rank['value']['events']:
                    if e['kind']=='operator':schemas[e['schema']]['w02:rank'+str(rank['rank'])]+=1
    rows=[]
    for schema,counts in sorted(schemas.items()):
        parsed=torch._C.parse_schema(schema)
        writes=[a.name for a in parsed.arguments if a.alias_info is not None and a.alias_info.is_write]
        aliases=[i for i,r in enumerate(parsed.returns) if r.alias_info is not None]
        reviewed=known.get(schema,[])
        if parsed.name=='aten::record_stream':action='LIFETIME_ONLY_NO_CONSUMPTION_REVIEW_PROPOSED'
        elif reviewed:action='SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION'
        elif writes or aliases:action='UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP'
        else:action='UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION'
        rows.append(dict(schema=schema,observations=dict(counts),existing_rules=reviewed,
            writes=writes,alias_returns=aliases,proposed_daily_action=action,
            registered_by_this_tool=False))
    result=dict(status='DESIGN_INVENTORY_ONLY',sources=sources,w02_verified_original_files=verified,
        schema_count=len(rows),not_in_dataflow_rule_sets=sum(not r['existing_rules'] for r in rows),rows=rows,
        known_limitation='Specialized handler/operator proofs outside DataflowIndex are not global schema admission. New policy is not implemented.',
        w03_gate='PAUSED_PENDING_DAILY_ADMISSION_DESIGN_APPROVAL',qualification_granted=False)
    (DOCS/'v3-schema-inventory-20261209.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    lines=['# V2 + w02 全量 schema 对账（仅设计资料）','',
        '逐页核对原件 SHA、cursor 与 total_events。没有修改算子名单或发布新候选。表中是拟议日常策略，不是实际准入结果。', '',
        '| 完整 schema | 现有审查范围 | 写入参数 / 返回别名 | 拟议处理 |','|---|---|---|---|']
    for row in rows:
        lines.append('| `'+row['schema'].replace('|','\\|')+'` | '+(', '.join(r['scope']+':'+r['kind'] for r in row['existing_rules']) or '未在这些 Dataflow 规则中审查')+' | '+str(row['writes'])+' / '+str(row['alias_returns'])+' | '+row['proposed_daily_action']+' |')
    lines += ['', '当前 w02 首次拒绝为 record_stream；在撤回的本地草案中，仅排除这一生命周期操作后，离线重放还发现 npu_add_rms_norm 的完整 schema 缺口。没有继续逐项补名单。新设计将区别未知算子、明确数值读取者和私有存储安全，批准前不启动 w03。', '',
              '量化路径的 DQ/QMM 同时有专门 join/实参检查，完整 schema 在本表中列出；Tensor/Prepared 两条路径仍须分别证明。本表不能单独证明注入后的新路径、跨流完成或恢复。']
    (DOCS/'v3-schema-inventory-20261209.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ('schema_count','not_in_dataflow_rule_sets','w02_verified_original_files')}))


if __name__=='__main__':main()
