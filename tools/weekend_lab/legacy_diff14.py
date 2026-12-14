"""Offline comparison of reviewed outcomes. Preserve original refusals."""
import json
from v4_1214 import OUT,BASE,pack,sha
from collections import Counter

def reasons(k,r):
    if r['status']=='PASSED':return '保留通过'
    txt=((r.get('code') or '')+' '+(r.get('attribution') or '')).lower()
    if 'stride' in txt or 'padded pages' in txt:return '工具未适配，需现场 KV 页布局和读写证明'
    if 'sampler consumer' in txt:return '工具未适配，缺采样计算消费'
    if 'role_composition' in txt:return '工具未适配，原角色门禁拒绝，待实例重匹配'
    if 'join' in txt:return '工具未适配，核对请求与槽的关联'
    return '工具未适配，保留原拒绝，待补现场证据'

def score(model,image):
    path=OUT.parent/'weekend-20261211'/f'{model}-{image}-v3-score.json'
    data=json.loads(path.read_bytes())
    states={}
    for item in data['latest_reviewed_attempt']['rows']:
        k=item['internal_name']
        matches=[r for r in data['history'].get(k,[]) if r.get('reviewed') and
                 r['receipt_sha256']==item.get('receipt_sha256') and r['status']==item['outcome']]
        if not matches:
            assert item['outcome']!='PASSED'
            states[k]=dict(status=item['outcome'],reason='缺已审原件',receipt=item.get('receipt_sha256'))
            continue
        last=matches[-1]
        assert last['model']==model and last['image']==image
        if item['outcome']=='PASSED':assert last['injection_proven'] and last['recovery_proven'] and last['all_workers_proven']
        states[k]=dict(status=last['status'],reason=reasons(k,last),receipt=last['receipt_sha256'],
            detail=last.get('attribution') or last['code'],window=last['window'],image=last['image_digest'],
            config=last['model_config_sha256'],source=last['source_manifest_sha256'])
    assert len(states)==67
    return dict(score=path.name,sha256=sha(path.read_bytes()),items=states,counts=Counter(v['status'] for v in states.values()))

def main():
    out={}
    lines=['# 两版实测差异复核','','按已审查的最后一次变体回执比较。67 个内部变体包含通用原语，不按库行相加。旧预测不授予或撤销实测资格。历史窗口有绑定和审计摘要，缺少当前匹配器所需的双 rank 完整模块、别名、参数与消费事件。下列差异不外推为模型缺少能力。','']
    for m in ('glm','v2lite'):
        profiles={i:score(m,i) for i in ('026','qwen4')}
        a,b=[{k for k,v in p['items'].items() if v['status']=='PASSED'} for p in profiles.values()]
        assert profiles['026']['items'].keys()==profiles['qwen4']['items'].keys()
        out[m]=dict(profiles=profiles,both=sorted(a&b),only026=sorted(a-b),only_new=sorted(b-a),
                    pending_discovery={i:sorted(k for k,v in p['items'].items() if v['status']!='PASSED')
                                       for i,p in profiles.items()},qualification_granted=False)
        lines.extend([f'## {m}', '',f'0.26 通过 {len(a)}，Qwen4 镜像通过 {len(b)}，共同 {len(a&b)}。','','|变体|通过镜像|另一镜像所缺证据|','|---|---|---|'])
        for k in sorted(a^b):
            other='qwen4' if k in a else '026'
            lines.append(f"|{k}|{'0.26' if k in a else 'Qwen4'}|{profiles[other]['items'][k]['reason']}|")
        lines.extend(['','按两镜像分别补同制品的发现窗口。长输入、随机采样、KV 跨块和直接权重读取按机制触发。先取两个 rank 的实际绑定和消费者，逐项复核 pending_discovery，已通过的配置不重复登记。',''])
    (OUT/'legacy-diff.json').write_bytes(pack(out))
    (OUT/'legacy-diff.md').write_bytes(('\n'.join(lines)+'\n').encode())
if __name__=='__main__':main()
