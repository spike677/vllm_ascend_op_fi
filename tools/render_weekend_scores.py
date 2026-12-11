"""Render already-reviewed scores; never infer a runtime result from a catalogue."""
import datetime,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
def main():
    rows=['# A5 当前评分（自动汇总）','', '生成时间：'+datetime.datetime.now(datetime.timezone.utc).isoformat(),'',
      '首次尝试与最近审查分开列出。UNKNOWN 不计为预计不可开；这些开发验证结果不授予资格。','',
      '| 模型/镜像 | 预测版本 | 尝试 | 已观察 | 可判定 | 一致 | 通过 | 验证失败 | 写入前拒绝 | 未完成 |',
      '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in ('v2lite','glm'):
        for image in ('026','qwen4'):
            for version in ('v1','v2','v3'):
                f=P/f'{model}-{image}-{version}-score.json'
                if not f.exists():continue
                data=json.loads(f.read_bytes())
                for phase,label in [('first_attempt','首次'),('latest_reviewed_attempt','最近')]:
                    c=data[phase]['counts']
                    values=[f'{model}/{image}',version,label]+[c.get(k,0) for k in ('observed','decided','matched','PASSED','FAILED','REFUSED_BEFORE_ARM','UNRESOLVED')]
                    rows.append('| '+' | '.join(map(str,values))+' |')
    rows+=['','未出现在表中的组合尚无审查后的评分。GLM-4-9B 的 v1/v2 目前没有冻结预测，不能拿 GLM-5.1 代替。',
           '各项原件、SHA 与差异见相邻 *-score.json 和 w*-v3-observations.json。']
    (P/'a5-current-scoreboard.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
if __name__=='__main__':main()
