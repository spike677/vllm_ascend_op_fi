"""Render documentation from the catalog and independently reviewed A2 originals."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def binding_records(value, pointer='', rank=None):
    if isinstance(value, list):
        for i, child in enumerate(value):
            yield from binding_records(child, pointer+'/'+str(i), rank)
    elif isinstance(value, dict):
        rank = value.get('rank', rank)
        for key, child in value.items():
            here = pointer+'/'+key.replace('~', '~0').replace('/', '~1')
            if key == 'bindings' and isinstance(child, dict):
                for cid, record in child.items():
                    if (cid.startswith('C') and isinstance(record, dict)
                            and record.get('status') == 'PASS' and record.get('sites')):
                        sites = [s['site_id'] for s in record['sites'] if isinstance(s, dict) and s.get('site_id')]
                        if sites:
                            yield dict(contract=cid, rank=rank, sites=sites, pointer=here+'/'+cid,
                                       binding_sha256=record.get('sha256'),
                                       recovery_boundary=record.get('proofs', {}).get('recovery_boundary', []))
            yield from binding_records(child, here, rank)


def observations(catalog, progress, evidence_root, docs):
    candidate = progress['single_candidate']['candidate']
    manifest_sha = catalog['candidate_source_manifest_sha256']
    rows = [r for r in progress['rows'] if r.get('single_candidate_status') == 'INDEPENDENTLY_PASSED'
            and r.get('single_candidate') == candidate]
    if any(r['source_manifest_sha256'] != manifest_sha for r in rows):
        raise ValueError('PROGRESS_CANDIDATE_MISMATCH')
    output = {c['id']: [] for c in catalog['contracts']}
    for window in sorted({r['raw_window'] for r in rows}):
        selected = [r for r in rows if r['raw_window'] == window]
        matches = list(evidence_root.glob('*/'+window))
        if len(matches) != 1:
            raise ValueError('ONE_SEALED_WINDOW_REQUIRED:'+window)
        root = matches[0]
        raw_manifest = root/'SHA256SUMS.json'
        if any(r['raw_manifest_sha256'] != sha(raw_manifest) for r in selected):
            raise ValueError('RAW_MANIFEST_MISMATCH:'+window)
        for row in selected:
            review = load(docs/row['evidence'])
            if (review['status'] != 'PASSED' or review['source_manifest_sha256'] != manifest_sha
                    or review['results'][row['public_name']]['status'] != 'PASSED'):
                raise ValueError('INDEPENDENT_REVIEW_REQUIRED:'+row['public_name'])
        hashes = load(raw_manifest)
        paths = sorted(set(root.glob('*bind*.json')) | {root/'foundation-check.json'})
        for path in paths:
            if not path.is_file():
                continue
            digest = sha(path)
            if hashes.get(path.name) != digest:
                raise ValueError('BINDING_ORIGINAL_SHA_MISMATCH:'+str(path))
            for item in binding_records(load(path)):
                if item['contract'] not in output:
                    raise ValueError('UNKNOWN_BOUND_CONTRACT')
                item.update(window=window, file=path.name, file_sha256=digest,
                            raw_manifest_sha256=sha(raw_manifest))
                output[item.pop('contract')].append(item)
    return output


def cell(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def render(catalog, progress):
    lines = ['# 注入点总表（ca63 代码与 A2 原件）', '',
        '由 entry-contract-catalog.json 与 a2-65-progress.json 自动生成。位置仅来自已独立复核窗口的 PASS binding 原件；关闭窗口后这些位置不能直接开启。', '',
        '写入、消费、恢复字段是审查说明，不是可执行规则。控制/只读契约本身不注入。未观测分支保留缺口，不从函数名字推定存在。', '',
        '| 契约 | 执行层 | 观测位置 | 发现来源 | 写入 → 消费 → 恢复 | 开启期间影响 | 依赖维度 | 依赖公开名 |',
        '|---|---|---|---|---|---|---|---|']
    for c in catalog['contracts']:
        observed = c.get('a2_observations', [])
        sites = sorted({s for o in observed for s in o['sites']})
        position = ('未观测，不列可用位置' if not sites else
                    str(len(sites))+' 个位置；'+', '.join(sites[:2])+('；完整列表见下方' if len(sites)>2 else ''))
        provider = c['discovery_provider']
        discovery = '、'.join(provider.get('framework_entries', provider.get('source_refs', [])))
        life = c['lifecycle']
        timing = life['write_phase']+' → '+','.join(life['consume_phase'])+' → '+life['recovery_phase']
        lines.append('| '+' | '.join(cell(v) for v in (c['id']+' '+c['title'], c['fixed_layer'], position,
            discovery, timing, c['impact_scope']['while_enabled'], ', '.join(c['depends_on']),
            ', '.join(c['public_names'])))+' |')
    lines += ['', '## 已观测位置与原件索引', '']
    for c in catalog['contracts']:
        observed = c.get('a2_observations', [])
        if not observed:
            continue
        lines += ['### '+c['id']+' '+c['title'], '']
        for site in sorted({s for o in observed for s in o['sites']}):
            lines.append('- `'+site+'`')
        lines.append('')
        for file, digest, window in sorted({(o['file'], o['file_sha256'], o['window']) for o in observed}):
            lines.append('- 原件：`'+window+'/'+file+'`；SHA256 `'+digest+'`。')
        lines.append('')
    lines += ['## 只读发现但未用于配方的算子', '',
        '仅凭 binding 原件不能判定一个算子“未用于任何配方”。本版不虚构该清单；待只读普查逐算子原件与实际配方消费清单联合核对后追加。', '',
        '融合核内部未暴露的 aten/torch_npu 调用仍不可拦截；模块边界可见不代表内部算子可见。执行模式以对应窗口的实际启动与观测证据为准。', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--progress', type=Path, required=True)
    p.add_argument('--evidence-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--write-observations', action='store_true')
    a = p.parse_args()
    if a.output.resolve() in {a.catalog.resolve(), a.progress.resolve()}:
        raise ValueError('OUTPUT_OVERWRITES_INPUT')
    catalog, progress = load(a.catalog), load(a.progress)
    observed = observations(catalog, progress, a.evidence_root, a.progress.parent)
    for c in catalog['contracts']:
        c['a2_observations'] = observed[c['id']]
    if a.write_observations:
        a.catalog.write_text(json.dumps(catalog, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    a.output.write_text(render(catalog, progress), encoding='utf-8')
    print(json.dumps(dict(contracts=len(catalog['contracts']), observed_contracts=sum(bool(v) for v in observed.values()),
                         current_deployment_open_names=progress['current_open_names'], output=str(a.output))))


if __name__ == '__main__':
    main()
