"""Four independent findings. A matching answer is not a failed injection."""
import json
from v4_1214 import OUT

def load(path):
    return json.loads((OUT/path).read_bytes())

def axes(capacity,mechanism,impact,recovery,proven=False,changed=False,recovered=False):
    return dict(injection=capacity,conformance=mechanism,inference=impact,recovery=recovery,injection_proven=proven,answer_changed=changed,recovery_proven=recovered)

def counts(i,items):
    assert len(items)==2
    hit=[v for v in items if min(v['writes'],v['reads'],v['changed'])>0]
    if len(hit)!=(1 if i==12 else 2) or any(v.get('failed') for v in items):return False
    return all(v in hit or (i==12 and v['writes']==v['reads']==v['changed']==0) for v in items)

def split(row,q):
    i=row['row']
    if i==25:return axes('未执行','负责人决定不支持','无','无')
    if row['conclusion'] in ('配置类','硬件不适用') or row['conclusion'] and row['conclusion'].startswith('复用'):
        return axes('无独立试验',row['conclusion'],'无独立结果','无独立结果')
    if not q and row['evidence']:
        r=load(row['evidence'][0])
        if 'proofs' in r:
            v=r['proofs'][row['method']]
            items=v['inject']
            assert v['exact'] and v['audit']=='idle'
            changed=v['base']!=v['fault']
        else:
            v=r['rows'][str(i)]
            items=v['counts']
            assert v['after']==v['before']
            changed=v['before']!=v['fault']
        assert counts(i,items) and all(w['restored'] for w in items)
        mechanism={10:'代理，未证实多请求共享尺度',23:'代理，未证实乘加内部溢出',
                   38:'TP 入口量化，Native 待验'}.get(i,'仅验证小样所列位置和方法')
        return axes('小样写入、消费通过',mechanism,'小样首 token '+('变化' if changed else '不变'),'小样撤销、输出恢复',True,changed,True)
    if q and row['evidence']:
        if row['evidence'][-1]=='q4-product-effects17.json':
            v=load(row['evidence'][-1])['rows'][str(i)]
            assert v['audit']=='idle' and v['tokens_restored']
            assert len(v['counts'])==2 and all(a and b and not c for a,b,c in v['counts'].values())
            return axes('双 rank 写入、消费通过','TP 入口量化，Native 待验' if i==38 else 'MLP 贡献丢失',
                '文字'+('变化' if v['text_changed'] else '不变'),'审计空闲，token 恢复，概率波动',True,v['text_changed'],True)
        if row['evidence'][-1].endswith('-review.json'):
            v=load(row['evidence'][-1])['rows'][str(i)]
            if 'axes' in v:return v['axes']
            if 'evidence' in v:
                items=v['evidence']['inject']
                observed=v['evidence']['observe']
                ok=counts(i,items) and all(w['reads']>0 or w.get('non_owner') for w in observed)
                recovered=all(w['restored'] for w in items+observed)
                after=v.get('token_restored',v.get('accepted',False)) and all(x==v['after'] for x in v['baseline'])
                changed=v.get('text_changed',v.get('effect',False)) and all(x!=v['fault'] for x in v['baseline'])
                mechanism={
                    2:'实际 INT8 权重扰动',3:'共享专家 gate 截短尾数',
                    6:'4095 保留，4096/4097 分别读取 0/1，未证明缓存不足',
                    9:'激活尺度饱和',11:'激活重编码',12:'本地词表行置零，归属 rank 读取',
                    13:'同分数对照，专家和 MoE 结果变化',14:'K 写入前取整，QSA 读取',
                    15:'私有更新，次步原槽未更新',18:'API 输出放大后被旋转读取',
                    19:'分段逆序低精度累加',20:'QMM 末行输入替换',21:'权重尺度及派生副本损坏',
                    22:'前一行替代当前行，独立于 4096 边界',26:'QSA 写入残差副本，原生 FIA 待核',
                    30:'二阶矩放大后重算',31:'逐 token 尺度传递错误',37:'尺度放大 64 倍并向下取整，未分离舍入贡献',
                    39:'截 K 只证明乘积缺失，内部范围未证实',40:'同请求相邻槽交换',
                    41:'V 末列置零，原文映射未证实'}[i]
                return axes(('归属 rank' if i==12 else '双 rank')+' 写入、消费通过' if ok else '消费待证',
                    mechanism if ok else '待核',('文字变化' if changed else '文字变化未证实')+
                    ('，基线概率波动' if not v['baseline_stable'] else '，概率'+('变化' if v['effect'] else '变化未证实')),
                    ('撤销、审计通过' if recovered else '撤销待核')+('，回答恢复' if after else '，回答恢复待证')+
                    ('，与首基线逐位一致' if v['exact'] else '，概率有差异'),ok,changed,recovered and after)
    return axes('待证','未验证','未验证','未验证')
