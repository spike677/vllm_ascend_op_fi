"""Design-only golden-file and source-field checks; no product/NPU import."""
import copy
import json
import re
import tarfile
import unittest
from pathlib import Path
import build_preview as p


class PreviewTests(unittest.TestCase):
    def test_all_golden_files_are_reproducible_from_recorded_sources(self):
        index=p.read(p.OUT/'sample-index.json')
        self.assertEqual(index['r2_cases'],16)
        for e in index['samples']:
            with self.subTest(sample=e['sample']):
                src=e['source']
                if 'fixture_path' in src:
                    self.assertEqual(p.sha(p.OUT/src['fixture_path']),src['fixture_sha256'])
                    value=p.read(p.OUT/src['fixture_path'])
                else:
                    path=p.ROOT/src['path'];self.assertEqual(p.sha(path),src['sha256'])
                    if 'member' in src:
                        with tarfile.open(path) as archive:value=json.load(archive.extractfile(src['member']))
                    elif e['kind']=='REAL_PROGRESS_LOG':value=dict(lines=path.read_text(encoding='utf8').splitlines())
                    elif e['kind']=='REAL_R2_ORIGINAL_REPLAY':value=p.decode_embedded(path)
                    else:value=p.read(path)
                if e.get('join'):
                    j=e['join'];self.assertEqual(p.sha(p.ROOT/j['path']),j['sha256'])
                    if e['action']=='clean' and e['kind']=='REAL_R2_ORIGINAL_REPLAY':value=dict(value,audit=p.read(p.ROOT/j['path']))
                before=copy.deepcopy(value)
                actual=p.render(e['action'],value,**e['render_args'])
                self.assertEqual(value,before)
                self.assertEqual(actual,(p.OUT/e['sample']).read_text(encoding='utf8'))
                self.assertEqual(p.sha(p.OUT/e['sample']),e['output_sha256'])

    def test_layout_and_machine_contract(self):
        index=p.read(p.OUT/'sample-index.json')
        for e in index['samples']:
            with self.subTest(sample=e['sample']):
                lines=(p.OUT/e['sample']).read_text(encoding='utf8').splitlines()
                if e['action'] not in ('list','startup','progress'):self.assertLessEqual(len(lines),12)
                for line in lines:
                    if not line.startswith('JSON_FILE='):self.assertLessEqual(p.width(line),100)
                    self.assertNotRegex(line,r'\b(True|False|None)\b|\{["\']|Worker RPC:')
                marker=e['render_args'].get('marker')
                if marker:self.assertEqual(lines[-1],'JSON_FILE='+marker)
                if e['sample']=='samples/fixture-refused.txt':self.assertIn('PRODUCT_ATTACHMENT_CONTRACT_REJECTED','\n'.join(lines[:3]))
                if e['sample']=='samples/real-service-missing.txt':self.assertIn('SERVICE_INDEX_FILE_MISSING','\n'.join(lines[:3]))

    def test_real_statistics_not_attachment_guesses(self):
        facts={r['row']:r for r in p.read(p.OUT/'facts.json')}
        expected={7:(304,64,12464),14:(16,16,656),18:(161,64,9177)}
        for row,(targets,layers,calls) in expected.items():
            f=facts[row]
            self.assertEqual(f['targets']['total'],targets)
            self.assertEqual(len(f['targets']['layers']),layers)
            self.assertEqual(sum(f['targets']['groups'].values())+len(f['targets']['outside']),targets)
            self.assertEqual([r['counters']['applied'] for r in f['ranks']],[calls,calls])
            self.assertEqual(f['total']['known_rank_total']['applied'],calls*2)
            text=(p.OUT/f'samples/r3-row{row}-query.txt').read_text(encoding='utf8')
            self.assertIn(f'{calls:,}',text);self.assertIn(f'{calls*2:,}',text)
            self.assertIn('业务 1 / 测量 8 / 金丝雀 2',text)
        self.assertEqual(facts[18]['targets']['outside'],['language_model.model.norm'])
        self.assertEqual(facts[14]['query_snapshot']['ranks'][0]['bytes'],1873651)
        self.assertEqual(facts[14]['clean_snapshot']['ranks'][0]['bytes'],3746387)
        self.assertIn('1.79 MiB',(p.OUT/'samples/r3-row14-query.txt').read_text(encoding='utf8'))
        self.assertIn('ID/调用数未提供',(p.OUT/'samples/r3-row14-query.txt').read_text(encoding='utf8'))

    def test_report_question_count_and_values(self):
        for row in (7,14,18):
            text=(p.OUT/f'samples/r3-row{row}-measurement-report.txt').read_text(encoding='utf8')
            self.assertIn('4 题',text)
            self.assertNotIn('10 题',text)
            d=next((p.R3/'evidence/window1').glob(f'row-{row}-*'))
            summary=p.read(d/'measurement-report.json')['result']['summary']
            self.assertIn(f'{summary["delta_nll_mean"]:.6g}',text)
            self.assertIn(f'{summary["ppl_ratio"]:.6g}',text)
            self.assertIn('非注入元素数',text)

    def test_unknown_and_missing_recovery_never_claim_success(self):
        unknown=(p.OUT/'samples/fixture-missing-rank.txt').read_text(encoding='utf8')
        self.assertTrue(unknown.startswith('[UNKNOWN]'))
        self.assertIn('不按0次计',unknown)
        self.assertIn('不以已知rank代替全组',unknown)
        recovery=(p.OUT/'samples/fixture-recovery-unproven.txt').read_text(encoding='utf8')
        self.assertNotIn('可以继续服务',recovery)
        self.assertIn('暂停新流量',recovery)
        warning=(p.OUT/'samples/fixture-snapshot-warning.txt').read_text(encoding='utf8')
        self.assertIn('警告快照',warning);self.assertIn('(75.00%)',warning)

    def test_reuse_is_not_original_and_all49_described(self):
        ds=p.read(p.OUT/'descriptions.json')['rows']
        self.assertEqual(len(ds),49);self.assertEqual(len({d['mechanism'] for d in ds}),49)
        for d in ds:
            self.assertTrue(all(d[k] for k in ('description','location','kind','limits','display')))
            self.assertEqual(d['source_sha256'],p.sha(p.ROOT/'dcatpfi_tools/metadata.json'))
            self.assertNotEqual(d['kind'],'原机理复现')
        var=next(d for d in ds if d['mechanism']=='18.variance_under4')
        self.assertEqual([c['row'] for c in var['coverage']],[30])

    def test_progress_is_evidence_based_not_speculative_steps(self):
        for verb in ('inject','clean'):
            text=(p.OUT/f'samples/r3-{verb}-stderr.txt').read_text(encoding='utf8')
            self.assertIn('已等待',text)
            self.assertNotIn('RPC',text)
            self.assertNotIn('2/6',text)
            self.assertNotIn('完成',text)
            self.assertNotIn('恢复成功',text)


if __name__=='__main__':unittest.main()
