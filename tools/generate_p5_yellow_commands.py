"""Generate exact-name yellow review commands from frozen CFE and reviewed L3."""
import argparse,configparser,hashlib,json
from pathlib import Path

def read(p,reference=None):
    raw=p.read_bytes()
    if reference and hashlib.sha256(raw).hexdigest()!=reference['sha256']:
        raise ValueError('REVIEW_ORIGINAL_SHA_MISMATCH:'+str(p))
    return json.loads(raw)

def generate(core,originals,metadata,output):
    cfg=configparser.ConfigParser(interpolation=None,strict=True);cfg.optionxform=str
    cfg.read(core/'registration/acceptance.cfe',encoding='utf-8-sig')
    records=read(core/'registration/l3.json')['records'];meta={m['mechanism']:m for m in read(metadata)['mechanisms']}
    passed={r['mechanism']:r for r in records if r['implementation_status']=='FORMAL_PASS'}
    sections={v['mechanism']:k for k,v in cfg.items() if k!='DEFAULT' and v.get('row_only')!='true'}
    if len(passed)!=48 or set(sections)!=set(passed):raise ValueError('P5_A_48_CFE_FORMAL_SET_MISMATCH')
    profiles={};envs={};provenance=[]
    for name,record in passed.items():
        sec=sections[name].strip()
        if sec!='m'+name.encode().hex():raise ValueError('CFE_CANONICAL_SECTION_MISMATCH')
        chain=read(originals/record['release_chain']['path'],record['release_chain'])
        env=read(originals/chain['final_environment']['path'],chain['final_environment'])
        profile=env['profile'];profiles.setdefault(profile,[]).append(name)
        key={k:env[k] for k in ('deployment_parameters','range')}
        if profile in envs and key!=envs[profile]:raise ValueError('PROFILE_PARAMETERS_CONTRADICT')
        envs[profile]=key
        provenance.append(dict(mechanism=name,section=sec,profile=profile,environment=chain['final_environment']))
    lines=['# P5-A：48项逐项命令（自动生成）','',
        '只供黄区用自己的dcat ELF审视命令格式、CFE和返回码。全部48项的FORMAL_PASS是蓝区A2验收与RF证据状态；当前只验证了验收许可运行路径，不能据此声明黄区A3或正式免许可运行通过。registered.cfe和l3.json目前仅看格式；正式运行等P5-B。', '',
        '## 接入步骤（所有机制共用）','',
        '1. 校验P5-A主包及本审视包SHA，再按manifest核对逐文件。用同一Python环境安装主包三个wheel：`python -m pip install --no-index --no-deps --no-compile ./candidate/wheels/*.whl`。',
        '2. 把本包acceptance.cfe、acceptance-l3.json放到部署只读目录；设置 `DCAT_L3=/可信目录/acceptance-l3.json`、`DCAT_SOCKET=/可信会话/session.sock`。将acceptance.cfe交给黄区现有ELF配置加载入口；这里不虚构ELF的启动选项。',
        '3. 可信Worker初始化在模型加载后、Worker执行线程上建立authority及部署鉴权回调，配置固定profile、实际census和Native身份；详见README.md。只有受权部署可安装本轮验收permit；CLI不能自建信任。',
        '4. 真实服务profile与下表匹配后，逐rank核对capabilities。在黄区dcat命令输入位置执行本文件四条命令，中间真实推理；clean后核对恢复、audit=0，再移除许可。名称不可改写成库行号或任意数值参数。',
        '5. 后续P5-B切换正式L3与registered.cfe，语法保持；若有变化更新审视包。当前不要把格式样例当成免许可接入完成。','',
        '公共列举命令：`list fault`、`list fault (all) values (true)`、`list fault (class) values (<class>)`；全会话查询：`query fault`。class请使用实际列表返回值。', '',
        '提示口径：除B8外均为串行验证，需要提示“该机制只验证过串行请求；并发请求可能触发守卫，使服务进入C隔离，需要重建服务。”P5-A尚未统一自动输出此句，本文件是审视说明，R7补齐show/inject。B8已验证2–8请求同一decode批次，不套用只验证串行的提示。']
    n=0
    for profile,names in sorted(profiles.items()):
        p=envs[profile]['deployment_parameters'];rr=envs[profile]['range'];visual=rr['image_grid'] is not None
        lines+=['',f'## {profile}（{len(names)}项）','',
            f"服务配置：max_model_len={p['max_model_len']}；max_num_batched_tokens={p['max_num_batched_tokens']}；max_num_seqs={p['max_num_seqs']}；生成{rr['max_tokens']} token；TP2/eager/BF16。图片：{'需要真实64×64图片，grid=[1,4,4]' if visual else '不需要，文本profile'}；本轮验收为single_chunk=true。上下文包含prompt和生成token。"]
        for name in sorted(names):
            n+=1;m=meta[name];special=[]
            if name=='quant.batch_shared_scale':special+=['必须有2–8个真实用户请求同时进入同一decode批次；prefill和B1跳过，保留原因。']
            if name=='external.row6_rope_clip4096':special+=['实际RoPE位置必须达到4096；短输入负例不注入；实测prompt4608、生成4。']
            if name=='28.fia.query_partition_proxy':special+=['只在fresh prefill注入；decode和cached prefix跳过，不是原硬件tiling变更。']
            if name=='41.tail_column':special+=['只在合法paged decode读取cache的路径注入；prefill直接KV路径跳过；必须装载匹配CANN9.1.0的已审Native库。']
            if name in ('20.buffer_substitute','26.fia_destination'):special+=['须匹配Native库/sidecar SHA、真实活跃对象与独占消费窗口；恢复不明时不注入。']
            if name.startswith('external.row14_') or name.startswith('external.row40_'):special+=['必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。']
            if name=='external.row12_lm_head_weight':special+=['只在目标词表行所属rank写入；非目标rank合法零写入并提供归属证明。']
            if name.startswith('external.row38_'):special+=['真实TP2通信入口，全rank一致执行；原生hccl变体另核对匹配的拦截库SHA。']
            if name=='external.row24_exponential_noise':special+=['实际非贪心采样，temperature>0；每rank32次中29次采样得分变化，模型logits与4token文本未变，NLL/PPL为空。']
            if visual:special+=['仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。']
            lines+=['',f'### {n}. `{name}`','',f"CFE section：`{sections[name].strip()}`；class：`{m['class_id']}`；profile：`{profile}`。",'',
                '触发条件：'+m['trigger']+' '+m.get('semantic_role','')+'。 '+' '.join(special),'',
                '串行提示：'+('否；B8已有并发decode验证，仍受真实批次触发条件约束。' if name=='quant.batch_shared_scale' else '需要；P5-A以本说明提示，R7计划在show/inject自动输出。'),'',
                '```text',f'show {name}',f'inject {name}',f'query {name}',f'clean {name}','```']
    lines+=['','## 第15行','', '`15.alias_detach`：v1关闭，待重新验收。P5-A不导出其可执行CFE；不生成inject/clean命令冒充已通过。新三循环及跨进程按非确定性故障口径复核，命中位置/消费者/OFF与health恢复仍须严格通过。','',
        '生成依据：冻结acceptance.cfe + FORMAL_PASS L3精确集合 + 每项release_chain所引用的final_environment原件；不是从历史机制名手工拼接。生成器和输入SHA见commands-48-provenance.json。']
    output.mkdir(parents=True,exist_ok=True)
    (output/'commands-48.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    sources=[core/'registration/acceptance.cfe',core/'registration/l3.json',metadata,Path(__file__)]
    (output/'commands-48-provenance.json').write_text(json.dumps(dict(count=n,items=provenance,profiles=envs,inputs={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return n

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('core','originals','metadata','output'):p.add_argument('--'+key,type=Path,required=True)
    print('GENERATED',generate(**vars(p.parse_args())))
