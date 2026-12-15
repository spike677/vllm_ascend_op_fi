"""Condense recorded development results without treating deployment qualification as implied."""
from v4_1214 import OUT as O
from release18 import F,R,read,digest

def main():
    doc=read(F/'release.json')
    cpu=read(R/'cpu18.json')
    rows=['# 12 月 15 日 · 蓝区开发验证交接','',
      '按 [取件说明](../field18/README.md) 获取两个验证包。蓝区只在 124 的 A2 卡 2、5 上实跑。黄区 Qwen4 A2、Qwen4 A3、V4.1 A3 的结果尚未回传。旧标签和 LATEST 保持原样，未登记资格。','',
      '|模型|历次写入消费与恢复|原机理一致|部分机理一致|效果代理|证据不足|历次效果|开发未结案|本包实跑|其中暂定|',
      '|---|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    models=doc['models']
    for m,title in [('q4','Qwen4'),('v41','V4.1')]:
        info=read(O/('active41-'+m+'.json'))
        x=info['metric_counts']
        assert x['injected']==x['recovered'] and x['yellow_executable']==len(models[m]['packaged'])
        answers=('短回答改变 '+str(x['answer_changed'])) if m=='q4' else '首 token 改变 '+str(x['sample_token_changed'])
        rows.append('|[{}](../active41-{}.md)|{}|{}|{}|{}|{}|{}|{}|{}|{}|'.format(title,m,
                   x['injected'],x['original'],x['partial'],x['proxy'],x['insufficient'],answers,x['undecided'],
                   x['yellow_executable'],x['field_provisional']))
    rows+=['','第 10 行按 D032 离群值挤压复核。Qwen4 共享 absmax/7 的组合已证实分辨率损失，尚缺保持有效位宽的对照，归入部分一致。V4.1 只改尺度，按传递错误记录。第 35 行单查形状与 tiling 引起的累加顺序，不能引用第 28 行的分母重放证据。第 27 行继续复用第 15 行。Qwen4 第 41 行保留已证实的写入和消费，待统一 K/V 末列与输入替换定义。V4.1 第 3 行仅在独立 BF16 条件下有证据，不计入量化包。历史缺陷完整复现为 0。未将三次基线最大偏差的 1.5 倍作为恢复条件。','',
           '## 本次实跑','',
           '|实例|耗时|行数|生成 token 变化的行|与首条基线一致|与任一正常对照一致|已验原件文件数|摘要及分 rank 记录|',
           '|---|---:|---:|---|---:|---:|---:|---|']
    total=files=0
    for m in ['q4','v41']:
        for s in models[m]['windows']:
            total+=len(s['rows'])
            files+=s['files']
            delta='、'.join(map(str,s['token_changed'])) or '无'
            rows.append('|{}|{:.1f} 秒|{}|{}|{}/{}|{}/{}|{}|[{}]({})|'.format(s['profile'],s['seconds'],
                  len(s['rows']),delta,len(s['token_matches_first']),len(s['rows']),len(s['token_matches_controls']),len(s['rows']),s['files'],s['archive_sha256'][:12],s['review']))
    rows+=['',f'共 {total} 项，核验 {files} 个归档文件。回执中的 counts 依次为写入次数、真实读取消费次数、发生偏差的元素或事件数。词表未归属 rank 只接受合法零写入。Qwen4 每题生成 4 个 token，V4.1 四层量化小样每题只记录首 token。不同请求的波动单列。','',
           '视觉第 32 行基线三次依次是 `black, purple,`、`black, blue,`、`black, blue,`。零写入观测和观测后请求也都是 `black, blue,`。注入后为 `blue, green,`，清理后为 `black, blue,`。两个 rank 均确认原始操作数保留、拆除成功、空闲且新请求完成。按实际字节与服务恢复判定，单列相对首条基线的差异。','',
           'Qwen4 第 10 行故障阶段两个 rank 记录的四批大小均为 8、8、7、7，各有四次真实矩乘消费。八题生成 token 未变化，清理后按 choice index 全部恢复。第 6 行使用实际 5063 个 token 核对 4095、4096、4097 边界。第 22 行独立核对前一行，未复用第 6 行的结果。','',
           '## 检查与故障处理','',
           f'- [CPU](cpu18.json) 共 {cpu["count"]} 项通过。覆盖改名、额外插件、依赖变化、封装、角色、分片、非连续组、清理和失败隔离。另用本轮实际事实做篡改及缺件负例，见 Qwen4 [文本](q4-return-negative.json)、[B8](q4-qbatch-r2-return-negative.json)、[视觉](q4-qvision-r1-return-negative.json)、[通信](q4-qhccl-r1-return-negative.json) 和 [V4.1](v41-return-negative.json)。',
           '- [现场脚本回放](roundtrip18.json) 使用隔离目录和归档副本重做导出与导入，篡改文件均被拒绝。V4.1 仅模拟宿主启动记录格式，逐行事实来自 A2 原件，不计入 A3 结果。',
           '- [目标环境核对](targets.md) 包含 123 条。此处 Qwen4 指 A2，另见 [Qwen4 A3 专用镜像核对单](../review19/README.md)。V4.1 和 V4 分别使用 0.32rc1 A3、0.30 A3。三个环境在无设备容器内检查了安装、导入、清单和 Native 入口。HCCL 符号能加载，A3 实际通信需现场证明。',
           '- Qwen4 文本首次启动时端口 19667 仍在占用，控制器在启动服务前返回 Errno 98。日志 SHA256 为 23adc2900ca26b3a0660ff7027711eb7413466920976ec2e375c691225dc1a6d。等待端口释放后原候选重跑。旧 14 项探索记录和端口冲突窗口均未计入。',
           '- [V4.1 初次尝试](../dcat-blue-1214-v41-dspair-r2-review.json) 用旧包 `080e0d74fd87` 完成 23 项。第 13、23 行的模型直接调用路由选择器和 QMM，未走对应模块的 forward。两行观测零写入后停止。新版在实际选择器校验分数与 topk 形状，在 QMM 校验同一权重和尺度的存储、形状、输出 dtype。全部 25 行重新验证，初次尝试不计入本次统计。旧包字节移至 review18 备查。',
           '- 使用 [版本清单](../field18/release.json) 识别实现和受影响行。单纯调整分类可离线复核。共享分派、绑定和恢复变化必须重测受影响范围。','',
           '## 现场尚需验证','',
           '三种环境分别记录真实权重与效果、多 Worker 入组和控制、硬件分派及闭源实现。V4.1 的视觉第 16、17、32 行仍缺真实图像消费证据。Qwen4 第 33 行尚需公开内核控制条件和分区证据。第 25 行按负责人决定不支持。']
    (R/'report-20261215.md').write_bytes(('\n'.join(rows)+'\n').encode())

if __name__=='__main__':main()
