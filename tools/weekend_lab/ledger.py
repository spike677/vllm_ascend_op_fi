"""Generate separate diagnostic and prospective ledgers from independent reviews."""
from score_extension import aggregate,P,json,Counter


LABEL={'PASSED':'通过','FAILED':'失败','REFUSED_BEFORE_ARM':'改写前拒绝','UNRESOLVED':'证据不全','NOT_OBSERVED':'未运行'}
def why(r):
    if r.get('rank_failure'):return '、'.join(sorted(set(filter(None,r['rank_failure'])))) or r['code']
    if r.get('outcome')=='PASSED':return '—'
    code=r.get('code') or '—'
    if code.startswith('B3_NOT_APPLICABLE:['):
        return '、'.join(sorted(set(json.loads(code.split(':',1)[1]))))
    if code.startswith('RANK_REJECTION:'):
        return '、'.join(sorted(set(json.loads(code.split(':',1)[1]).values())))
    return code
def render(data):
    lines=['# 独立诊断和前瞻逐项记录','',
        '每个组合按内部名合并第一次回执，跳过未执行的计划占位。改写和消费为两 rank 各站点的计数之和。没有站点记录时用横线表示。为避免混淆，改写前拒绝没有恢复结论。自动清理仅在独立复算基线、恢复请求并核对审计后记录。','']
    for k,v in sorted(data.items()):
        hold=k=='qwen2-026'
        cat=P/'holdout-qwen2-026-v4.json' if hold else P.parent/f'composition-predictions-v3-20261212/{k}.json'
        idx={t['internal_name']:t for t in json.loads(cat.read_bytes())['rows']}
        lines.extend(['## '+k+(' 前瞻' if hold else ' 诊断'),'',
          '| 预计 | 内部变体 | 结果 | 改写 | 消费 | 数值变化 | 读取者或未通过原因 | 恢复 |',
          '|---|---|---|---:|---:|---|---|---|'])
        for r in v['rows']:
            n=r['internal_name']
            measured=bool(r.get('per_rank') and sum(t['sites'] for t in r['per_rank']))
            pred='可开' if idx[n]['state']=='EXPECTED_OPEN' else '不可开'
            detail='、'.join(r.get('readers',[]))
            if not detail and r.get('reader_boundary'):detail='按消费边界核验 '+r['reader_boundary']
            if not detail and r.get('consumed') and r.get('applied')==0:detail='仅有读取计数，未改写'
            if r['outcome']!='PASSED':
                detail=(detail+' / ' if detail else '')+why(r)
            detail=detail.replace('|','/').replace(chr(10),' ')
            reset=('原位重置' if r.get('reset') else '自动清理、输出和审计已核' if r.get('clean_audit_and_output') else '未证实，关停' if r['outcome']=='UNRESOLVED' else '—')
            counts=[str(r[z]) if measured else '—' for z in ('applied','consumed')]
            change=('有' if r['changed'] else '未观察到') if measured else '—'
            lines.append('| '+' | '.join([pred,n,LABEL[r['outcome']],*counts,change,detail or '无算子名回执',reset])+' |')
        lines.append('')
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    data=aggregate()
    (P/'weekend-independent-live.json').write_bytes((json.dumps(data,indent=2)+'\n').encode())
    (P/'weekend-live-ledger.md').write_bytes(render(data).encode())
    for k,v in data.items():print(k,v['counts'])

