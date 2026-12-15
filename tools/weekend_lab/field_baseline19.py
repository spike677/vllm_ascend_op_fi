"""Freeze the shipped code, constraints and facts for each target. Never execute kit sources."""
import hashlib
import io
import json
from pathlib import Path
import subprocess as sp
from zipfile import ZipFile

from q4_preflight19 import O,D,read,check,sha,CONFIG
from q4_compare19 import pack

ROOT=D.parents[1]
DEST=O/'upgrade19'
COMMIT='28aceeb432e361c96d50d9ad24fb59c8a98f5957'
RELEASE='c350cca896dd4e070d5e345a496a042c6af728636afcc0ac93fe873a25fda568'
# Read the signed-off classification together with the exact implementation
# and per-rank observations. Do not promote labels from the row number.
LEVELS={'原机理一致':2,'部分机理一致':3,'效果代理':4}


Q= {2,9,10,11,20,21,31,37}
QKV={14,15,26,28,40}
FKV={14,15,26,28,40,41}
COMMON={
    2:'持久写入。按独占分片快照，排空所有读取者，恢复原址字节。',
    7:'整体贡献丢失。需另核真实分发和合并后部分专家或 token 丢失。',
    9:'重编码并钳位，检查实际整数饱和及尺度共同送入 QMM。',
    11:'重量化后检查输入码及 QMM 的实际操作数。',
    13:'验证选择器消费、专家 ID、EP 分发和合并后的真实输出。',
    19:'分段逆序和降低局部精度同时生效。核实局部 BF16 词表投影与汇聚。',
    20:'相邻有效输入必须同请求，排除 padding 和跨请求读取。',
    21:'持久尺度及其实际派生副本全部复原，排空所有读者。',
    26:'输出重定向至残差私有副本，核实后继读者。不能推定原生 FIA 地址错误。',
    28:'固定分子重复分母贡献，核实首因果行，不复用到形状及 tiling。',
    31:'仅改尺度传递，量化整数保持。确认真实 QMM 读取尺度。',
    37:'原尺度下 floor 与最近舍入对照，负数 floor 与向零截断分开。',
}
Q4={
  3:'共享专家独立激活且局部宽 512。核对是否并入 MegaMoE。',
  6:'_forward_prepared 的 4095、4096、4097 逻辑位置，核对融合 MRoPE 与分段。',
  7:'固定第 3→4 层和 127×2048，未支持 HC 序列并行。',
  10:'实测 B8。匹配器可识别 2–8，同调度批和逐请求区间需实证。共享 absmax/7 叠加码域缩小。',
  12:'首个基线 token 的本地词表归属，非目标 rank 零写。单行清零未证明错误量化引发碰撞。',
  13:'第 0 层路由，256 专家、top8、输出 2048，核对 EP 与 MC2。',
  14:'真实旋转后 K。r1 要求非快速路径及 BF16 页 128×1×256。独立写入和 LIv2 合并写入分验。',
  15:'GDN 状态副本。单请求、非投机。检查卷积 3×4096、SSM 16×128×128 与本地槽。',
  16:'真实视觉塔及图像，Conv3d 降低操作数精度，不能证明内部乘加位宽。',
  17:'真实图块输入，Conv3d 左上补零，核实步幅与后续读者。',
  18:'q_norm → rotary_emb。×256 是整体增益，保留强度，单元素和类型转换分列。',
  22:'_forward_prepared 上一逻辑位置，第 6 行另查跨 4096 回绕。',
  23:'独立 lm_head 的单行 mm/linear。输出 Inf 代理，不受 qspec17 的注意力检查限制。',
  26:'非快速路径、无 HC 序列并行，核对 127+1、GBSA 显式 out 或回拷与残差读取。',
  28:'非快速路径。核对首因果行和 aten.mul，融合 sigmoid_mul_ 要另核。',
  30:'q_norm 重算二阶矩 ×64，保留 epsilon，核实是否被 MRoPE 融合。',
  32:'视觉图块按 E4M3 舍入，检查视觉缓存有无绕过投影。',
  38:'CANN 9.3.0.P253、库 SHA、预加载顺序、真正 HcclAllReduce 和全组时序。不得覆盖已有预加载。',
  39:'词表投影截 K=32，不能推断硬件累加器类型、初值、分段或原始溢出。',
  40:'同请求两槽交换。非快速路径。确认物理页、source_row_map、KV 读者和回收。',
}
DS={
  2:'原始 1280×4096 分片。确认 shape、NZ 存储和恢复快照。',
  6:'4098 输入，旋转、scatter 与 MLA 实际消费。核实绝对位置。',
  7:'独立 MoE forward 与后继数值读者，核 EP 和融合专家。',
  10:'原整数不变，QMM 前 scale ×64，按尺度传递错误关联第 31 行，不能算离群值挤压。',
  12:'本地词表 10–12 的归属、清零及恢复，检查跨 token 向量及 logits 碰撞。',
  13:'实际非哈希层的选择器，核对 gating、路由、EP 与真实消费。',
  14:'消费者私有页只改旋转尾部。按物理页号展开，上限 512 MiB。',
  15:'旋转写入副本，跟踪原槽、scatter 与下游 MLA。',
  18:'独立 RMSNorm 输出增益 ×256 和后继数值读者。',
  19:'BF16 无偏置词表投影及 gather，检查分布式采样。',
  20:'首个比例 2 索引层，1280/32/128 几何及 64 有效行。',
  21:'另要求 FP32 派生尺度，检查实际副本读取。',
  22:'旋转读取前一位置，核实 scatter 和 MLA 读取。',
  23:'最末层共享专家 INT8 down_proj，64 行和 muls_add_triton。输出 Inf 代理。',
  24:'使用真实随机采样路径。贪心时记未触发，保留用户 temperature。',
  26:'dsa_v41_forward 输出与 HC 残差的真实读取。',
  28:'首因果键、sink、分母重放与逆旋转，保持分子不变。',
  30:'独立 RMSNorm 输出 ×8。忽略 epsilon 时对应二阶矩 /64，仅作代理。',
  37:'首个压缩比 2 的索引源，1280/32/128 及 64 有效行。',
  38:'全组 TP 入口至 device communicator，不能替代原生 HCCL 验收。',
  40:'在消费者私有页交换有效槽，副本上限 512 MiB，不改共享原页。',
  41:'私有页末列置零，副本上限 512 MiB。联合 KV 与历史 K、V 或输入替换仍有冲突。',
}

def constraints(m,i,active):
    if not active:return []
    q=m=='q4'
    hints=[]
    if i in Q:
        hints.append('动态 W8A8 独立 INT8 NZ29、无补齐、精确 QKV 宽度。核对合并 Indexer 后的列与 GMM。'
                     if q else '压缩层 indexer.wq_b 的 INT8 NZ29、可见动态量化、逐 token 尺度和 QMM。核实 smooth/group。')
    if q and i in (12,19,23,39):hints.append('单行本地词表，核实采样有效行、gather 或实际读者。')
    if q and i in (16,17,32):hints.append('真实视觉输入、forward_oot、固定卷积形状和步幅。')
    if not q and i in (6,14,15,22,26,28,40,41):
        hints.append('第 0 层未压缩 SWA、BF16 页 128×1×512。分段、有效行和实际读者须另证。')
    if i in (QKV if q else FKV):
        hints.append('旧包统一要求无前缀缓存及外部 KV 传输。区分真写、私有副本和输出观察。')
    if i in (2,12,21,38):hints.append('缺少全组隔离时只读。')
    return hints+[s for s in [COMMON.get(i),(Q4 if q else DS).get(i)] if s]

def git(*args):
    return sp.check_output(['git','--work-tree=.','-c','core.bare=false',*args],cwd=ROOT)

def review_fact(m,a,f,version,zip_sha):
    import re
    if not (f and version and version==f.get('version') and a.get('injection_proven') is True
            and a.get('recovery_proven') is True and f.get('restored_tokens') is True):
        return None
    path=O/'review18'/f['source']
    if path.parent!=O/'review18' or not path.is_file():
        return None
    doc=read(path)
    r=doc['rows'].get(str(a['row']),{})
    raw=r.get('phases',{}).get('inject',{})
    calc=a['calculation']
    counts=raw.get('counts',{})
    ids=[version,zip_sha,doc.get('archive_sha256'),r.get('evidence_sha256'),r.get('binding_sha256')]
    if not (doc.get('closed') and doc.get('zip_sha256')==zip_sha
            and all(re.fullmatch('[0-9a-f]{64}',x or '') for x in ids)
            and r.get('version')==version and r.get('site')==f['site']
            and r.get('observed') and r.get('status')=='OBSERVED' and raw.get('idle') is True
            and (raw.get('restored_tokens') is True or raw.get('health_exact_controls'))
            and set(counts)=={'0','1'} and calc.get('modified') and calc.get('consumer')
            and calc.get('timing') and calc.get('requirement')):
        return None
    # Zero is legitimate only on a documented non-owning vocabulary shard.
    if not all(isinstance(v,list) and len(v)==3 and all(type(k) is int and k>=0 for k in v)
               for v in counts.values()) or not any(min(v)>0 for v in counts.values()):
        return None
    for rank,v in counts.items():
        if min(v)>0:continue
        witnesses=(calc.get('receipt') or {}).get('ranks',[])
        if not (v==[0,0,0] and f['site'].endswith('.lm_head') and
                any(w['rank']==int(rank) and w['site'].removesuffix('.weight')==f['site'] and w['restored'] and
                    w['reads']==w['writes']==w['changed']==0 for w in witnesses)):
            return None
    # Preserve later corrections. A conflict may reduce confidence, never increase it.
    labels=(a.get('mechanism'),r.get('mechanism_review'))
    grade=max(LEVELS[x] for x in labels) if all(x in LEVELS for x in labels) else None
    return dict(model=m,version=version,reference=f['source'],review_sha256=sha(path.read_bytes()),
                archive=doc['archive_sha256'],evidence=r['evidence_sha256'],binding=r['binding_sha256'],
                classifications=labels,grade=grade,counts=counts,provisional=r['provisional'],
                effect=3 if f.get('token_change') else 1)


def fact_level(m,i,a,f,version,zip_sha):
    check(i==a['row'],'FACT_ORDER')
    fact=review_fact(m,a,f,version,zip_sha)
    return (fact['grade'],fact['effect']) if fact else (None,None)


def model(m,release):
    spec=release['models'][m]
    label=spec['tag']
    check(git('rev-parse',label+'^{commit}').decode().strip()==COMMIT,'TAG')
    name=spec['zip']
    raw=git('show',COMMIT+':'+(O/'field18'/name).relative_to(ROOT).as_posix())
    check(sha(raw)==spec['zip_sha256'] and (O/'field18'/name).read_bytes()==raw,'ZIP')
    old=read(O/'review18/targets.json')[m]['rows']
    facts=read(O/('active41-'+m+'.json'))['rows']
    q=m=='q4'
    with ZipFile(io.BytesIO(raw)) as z:
        prefix='' if q else 'increment/'
        mi=prefix+'manifest18.json'
        rows=json.loads(z.read(mi))
        inv=json.loads(z.read('profiles/text18/inventory18.json' if q else prefix+'inventory18.json'))
        inputs={p:sha(z.read(p)) for p in sorted(z.namelist())}
        check(len(inputs)==len(z.namelist()) and len(inv)==41,'CONTENTS')
        for sub in ([''] if q else ['yellow-kit/','increment/']):
            listed={sub+n:h for h,n in (l.split() for l in z.read(sub+'SHA256SUMS').decode().splitlines())}
            check(listed=={k:v for k,v in inputs.items() if k.startswith(sub) and k!=sub+'SHA256SUMS'},'FILE_SET')
        summary=[]
        for i in range(1,42):
            k=str(i)
            v=rows.get(k)
            ref=old[k]
            a=facts[i-1]
            check(a['row']==i,'FACT_ORDER')
            f=a.get('field_validation')
            if v:
                check(v['version']==spec['versions'][k]==f['version']==inv[k]['version'],'VERSION')
                check(all(inputs[n]==h for n,h in ref['adapter_hashes'].items()),'RELEASED_ADAPTER')
            grade,effect=fact_level(m,i,a,f,v['version'] if v else None,spec['zip_sha256'])
            entry=ref['entry']
            site=inv[k].get('expected',{}).get('site')
            facts_row=a['calculation']
            summary.append(dict(row=i,original=facts_row.get('original'),object=facts_row.get('modified'),
                  mismatch=facts_row.get('difference'),blue_scope=a['verification_scope'],
                  effect_grade=effect,mechanism_grade=grade,prior_classification=a['mechanism'],
                  consumer=facts_row.get('consumer'),recovery=ref['restore'],stages=entry,
                  validation_profile=ref['profile'] if q else 'rows' if v else None,
                  version=v['version'] if v else None,variant=(v['implementation']['spec'].get('variant') or
                    ('r1.'+str(i)+'@'+ref['profile'])) if v else None,expected_site=site,
                  rule=v['implementation']['spec'].get('rule') if v else None,
                  suffixes=inv[k].get('suffixes',[]),adapters=ref['adapter_hashes'],
                  entry_sha256={n:inputs[n] for n in entry},target_files=v['files'] if v else {},
                  discovery=True,experimental_entry=bool(v),profile_measured=bool(f and f.get('restored_tokens')),
                  official_same_code_proven=False,official_entry=None,qualification_granted=False,
                  historical_receipt=ref['blue_result'],evidence=f,onsite=None,
                  excluded=ref['why_closed'],checks=constraints(m,i,bool(v))))
        check(sum(r['experimental_entry'] for r in summary)==len(rows),'COUNT')
        check(all(r['checks'] for r in summary if r['experimental_entry']),'MISSING_CHECKS')
        return dict(tag=label,commit=COMMIT,name=name,sha256=sha(raw),manifest_sha256=inputs[mi],
                    files=inputs,rows=summary,qualification_granted=False,onsite=None)

def main():
    DEST.mkdir(exist_ok=True)
    p=O/'field18/release.json'
    check(sha(p.read_bytes())==RELEASE,'RELEASE')
    record=read(p)
    c=read(CONFIG)
    catalogs={}
    for m in ('q4','v41'):
        spec=model(m,record)
        (DEST/(m+'-baseline.json')).write_bytes(pack(spec))
        catalogs[m]=dict(tag=spec['tag'],zip_sha256=spec['sha256'],rows=[
            {k:r[k] for k in ('row','version','validation_profile','expected_site','suffixes','experimental_entry')} for r in spec['rows']])
        for zone in (['a2','a3'] if m=='q4' else ['a3']):
            target=m+'-'+zone
            ref=c['profiles'][zone]['reference_image_id'] if m=='q4' else record['models'][m]['image']
            lines=['# '+target+' · 原配置适配清单','',f"验证包 {spec['tag']}，参考镜像 "+chr(96)+ref+chr(96)+'。','',
              '已发版本按专用配置验证。下表不表示现场通过。eager 是支持前提，容量与实际同批数分开检查。'
              '蓝区实机与原始机理、效果分列。等级释义和现场差异见[说明](README.md)，完整文件与版本见[基线]('+m+'-baseline.json)。','',
              '|行|入口|蓝区通过|机理 / 效果|保留业务配置时要复核的条件|','|---:|---|---|---|---|']
            for r in spec['rows']:
                i=r['row']
                detail=''.join(r['checks']) if r['experimental_entry'] else r['excluded']
                if m=='q4' and zone=='a3' and r['experimental_entry']:
                    extra={14:'LIv2 可能合并写入主 KV。',40:'LIv2 可能绕过独立写点。',26:'qspec17 明拒快速路径。',28:'qspec17 明拒快速路径。',18:'融合入口可能绕过 q_norm.forward。',22:'融合 MRoPE 可能绕过准备函数。',13:'注意 FUSED_OR_CAPACITY 硬件分派。'}
                    detail=extra.get(i,'')+detail
                    if i in Q: detail='重点确认是否已并入索引列。'+detail
                grade='L'+str(r['mechanism_grade']) if r['mechanism_grade'] else '待核'
                eff='E'+str(r['effect_grade']) if r['effect_grade'] is not None else '未测'
                lines.append('|'+str(i)+'|'+(r['validation_profile'] or '未入包')+'|'+
                  (('A2 真实权重' if m=='q4' else 'A2 小样') if r['profile_measured'] else '—')+
                  '|'+grade+' / '+eff+'|'+str(detail).replace('|','/').replace('\n',' ')+'|')
            (DEST/(target+'-41.md')).write_bytes(('\n'.join(lines)+'\n').encode())
        print(m,len(spec['files']),sum(bool(r['experimental_entry']) for r in spec['rows']))
    (DEST/'discovery-catalog.json').write_bytes(pack(catalogs))

if __name__=='__main__':main()
