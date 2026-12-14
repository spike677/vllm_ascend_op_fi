"""Count reviewed incremental outcomes and actual device windows, not catalogue predictions."""
from v4_1214 import OUT,ROOT,BASE,sha,pack,json,subprocess
from collections import defaultdict

TYPES=('直接通过','仅改配置','框架适配','模型适配','新增原语','无法支持')
def delta(start,end):
    cmd=['git','--work-tree=.','-c','core.bare=false','diff','--numstat',start,end,'--','tools/weekend_lab','dcatpfi_tools']
    stats=defaultdict(lambda:[0,0])
    by_file={}
    for line in subprocess.check_output(cmd,cwd=ROOT).decode().splitlines():
        add,remove,path=line.split('\t')
        role={'position_adapter.py':'角色映射','position_products.py':'框架访问',
              'routing_probe.py':'组件适配器','more_probe.py':'组件适配器','projection_probe.py':'组件适配器'}.get(
            path.split('/')[-1],'测试与工具')
        stats[role][0]+=int(add)
        stats[role][1]+=int(remove)
        by_file[path]=[role,int(add),int(remove)]
    return dict(start=start,end=end,added_deleted=stats,files=by_file)

def main():
    sheet=json.loads((OUT/'matrix41.json').read_bytes())
    result={'code':delta('595472e29','390aff2e1'),'sessions':{},'qualification_granted':False}
    lines=['# v1.6 新增适配与复测成本','','范围从 595472e29 后的新增实验开始。已有能力不算新模型首次直接复用。仅统计本轮有实测回执的行。未完项另列，零项不表示已经全部验证。','','|组合|直接通过|仅改配置|框架适配|模型适配|新增原语|无法支持|窗口|卡窗秒数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model,prefixes in [('v4',['projection','more','routing']),('v41',['projection','more','routing']),
                           ('q4',['survey-r3','survey-r4','qproduct']),('v4-032',['cross'])]:
        slot=model.split('-')[0]
        rows={k:[] for k in TYPES}
        sessions=[]
        for folder in sorted(BASE.glob('dcat-blue-1214-'+slot+'-*')):
            key=folder.name[len('dcat-blue-1214-'+slot+'-'):]
            if not any(key.startswith(x) for x in prefixes) or not (folder/'SHA256SUMS.json').is_file():continue
            manifest=(folder/'SHA256SUMS.json').read_bytes()
            raw=(folder/'state.json').read_bytes()
            assert sha(raw)==json.loads(manifest)['state.json']
            state=json.loads(raw)
            if not state.get('closed'):continue
            sessions.append(dict(window=folder.name,sha256=sha(manifest),phase=state['phase'],seconds=state['elapsed']))
            receipt=OUT/'local-trials'/(folder.name+'.json')
            if receipt.exists():
                t=json.loads(receipt.read_bytes())
                assert t['manifest_sha256']==sha(manifest)
                for name in t['accepted']:
                    row=int(name.split('.')[1][3:])
                    kind='框架适配' if row==24 else '模型适配'
                    if model=='v4-032':kind='直接通过'
                    if row not in rows[kind]:rows[kind].append(row)
        for k in rows:rows[k].sort()
        elapsed=round(sum(x['seconds'] for x in sessions),2)
        result['sessions'][model]=dict(rows=rows,windows=sessions,seconds=elapsed,
             independent_scope=sheet['summary'][slot]['denominator'],end_to_end_seconds=None,
             note='相同代码复用拆分按主线新增适配类型记录。Qwen4 仅为原模型复测，跨镜像首次评分待完整位置复核。')
        lines.append('|'+model+'|'+'|'.join(str(len(x)) for x in rows.values())+f'|{len(sessions)}|{elapsed}|')
    lines+=['','第 24 行适配采样器。共享专家、索引器、注意力投影与路由按模型适配计。两款小样共用代码，变更量只列一次。仅计已归档的实际运行时间，启动前端口拒绝不计卡窗。接入起始时间无完整回执时总历时留空。','','## 首批代码量','','Git 595472e29 → 390aff2e1，按文件主责统计，逐文件见 JSON。','']
    for kind,(a,b) in result['code']['added_deleted'].items():lines.append(f'- {kind}新增 {a} 行，删除 {b} 行。')
    (OUT/'metrics16.md').write_bytes(('\n'.join(lines)+'\n').encode())
    (OUT/'metrics16.json').write_bytes(pack(result))
if __name__=='__main__':main()
