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
                ctx=e['render_args'].get('context') or {}
                if ctx.get('target_source'):
                    target=ctx['target_source'];path=p.ROOT/target['path']
                    self.assertEqual(p.sha(path),target['sha256'])
                    expected=p.decode_embedded(path) if path.suffix=='.stdout' else p.read(path)
                    self.assertEqual(ctx['target_record'],{'resolved_targets':expected.get('resolved_targets')})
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
                if e['action'] in ('show','inject','query','clean') and lines[0].startswith(('[可用]','[已开启]','[运行中]','[已关闭]')):self.assertLessEqual(len(lines),5)
                for line in lines:
                    if not line.startswith(('JSON_FILE=','详情：')):self.assertLessEqual(p.width(line),100)
                    self.assertNotRegex(line,r'\b(True|False|None)\b|\{["\']|Worker RPC:')
                marker=e['render_args'].get('marker')
                if marker:self.assertEqual(lines[-1],'详情：'+marker)
                if e['sample']=='samples/fixture-refused.txt':self.assertIn('当前配置不满足注入条件','\n'.join(lines))
                if e['sample']=='samples/real-service-missing.txt':self.assertIn('找不到故障控制服务','\n'.join(lines))

    def test_real_statistics_not_attachment_guesses(self):
        facts={r['row']:r for r in p.read(p.OUT/'facts.json')}
        expected={7:(304,64,12464),14:(16,16,656),30:(161,64,9177)}
        for row,(targets,layers,calls) in expected.items():
            f=facts[row]
            self.assertEqual(f['targets']['total'],targets)
            self.assertEqual(len(f['targets']['layers']),layers)
            self.assertEqual(sum(f['targets']['groups'].values())+len(f['targets']['outside']),targets)
            self.assertEqual([r['counters']['applied'] for r in f['ranks']],[calls,calls])
            self.assertEqual(f['total']['known_rank_total']['applied'],calls*2)
            text=(p.OUT/f'samples/r3-row{row}-query.txt').read_text(encoding='utf8')
            self.assertNotIn(f'{calls:,}',text);self.assertNotIn(f'{calls*2:,}',text)
            self.assertIn('已注入 1 个请求 · 失败 0',text)
            self.assertNotIn('算子调用',text)
        self.assertEqual(facts[30]['targets']['outside'],['language_model.model.norm'])
        self.assertEqual(facts[14]['query_snapshot']['ranks'][0]['bytes'],1873651)
        self.assertEqual(facts[14]['clean_snapshot']['ranks'][0]['bytes'],3746387)
        self.assertNotIn('快照',(p.OUT/'samples/r3-row14-query.txt').read_text(encoding='utf8'))
        self.assertNotIn('#9',(p.OUT/'samples/r3-row14-query.txt').read_text(encoding='utf8'))

    def test_report_question_count_and_values(self):
        for row in (7,14,30):
            text=(p.OUT/f'samples/r3-row{row}-measurement-report.txt').read_text(encoding='utf8')
            self.assertIn('4 题',text)
            self.assertNotIn('10 题',text)
            d=next((p.R3/'evidence/window1').glob(f'row-{18 if row==30 else row}-*'))
            summary=p.read(d/'measurement-report.json')['result']['summary']
            self.assertIn(f'{summary["delta_nll_mean"]:,.6g}',text)
            self.assertIn(f'{summary["ppl_ratio"]:,.6g}',text)
            self.assertIn('原 4 题回答',text)
            self.assertNotIn('非注入元素数',text)
            self.assertTrue(text.splitlines()[-1].startswith('详情：'))
            self.assertNotIn('变化不等于退化',text)
            self.assertNotIn('SHA',text)
            values=p.report_values(p.read(d/'measurement-report.json')['result']['record'],summary)
            self.assertAlmostEqual(values[1]-values[0],summary['delta_nll_mean'])
            self.assertAlmostEqual(values[3]/values[2],summary['ppl_ratio'])

    def test_unknown_and_missing_recovery_never_claim_success(self):
        unknown=(p.OUT/'samples/fixture-missing-rank.txt').read_text(encoding='utf8')
        self.assertTrue(unknown.startswith('[状态未知]'))
        self.assertIn('rank 1',unknown)
        self.assertIn('状态未知',unknown)
        recovery=(p.OUT/'samples/fixture-recovery-unproven.txt').read_text(encoding='utf8')
        self.assertNotIn('已恢复，可以继续服务',recovery)
        self.assertIn('暂停新流量',recovery)
        warning=(p.OUT/'samples/fixture-snapshot-warning.txt').read_text(encoding='utf8')
        self.assertIn('警告：证据快照',warning);self.assertIn('请先 clean',warning)

    def test_reuse_is_not_original_and_all49_described(self):
        ds=p.read(p.OUT/'descriptions.json')['rows']
        self.assertEqual(len(ds),49);self.assertEqual(len({d['mechanism'] for d in ds}),49)
        for d in ds:
            self.assertTrue(all(d[k] for k in ('description','location','kind','limits','display')))
            self.assertEqual(d['source_sha256'],p.sha(p.ROOT/'dcatpfi_tools/metadata.json'))
            self.assertIn(d['kind'],('原机理复现','机理模拟','现象代理'))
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

    def test_revision_wording_spacing_and_paths(self):
        for e in p.read(p.OUT/'sample-index.json')['samples']:
            text=(p.OUT/e['sample']).read_text(encoding='utf8')
            for line in text.splitlines():
                if line.startswith(('JSON_FILE=','详情：')):continue
                self.assertNotIn('未提供',line)
                self.assertNotRegex(line,r'[\u4e00-\u9fff][A-Za-z0-9]|[A-Za-z0-9][\u4e00-\u9fff]')
                for removed in ('金丝雀','owner','代际','请求来源','元素级统计','已验证范围','服务容量','覆盖性质'):
                    self.assertNotIn(removed,line)
            if e['action']!='progress':self.assertTrue(text.splitlines()[-1].startswith('详情：'))
            if e['action']=='report':
                self.assertIn('基线',text);self.assertIn('故障',text);self.assertIn('变化',text)
                self.assertNotIn('下一步',text)
                self.assertNotIn('6 位有效数字',text)
            if e['action']=='inject':
                self.assertNotIn('  范围：',text);self.assertNotIn('  提示：',text)
            if e['action']=='clean' and text.startswith('[已关闭]'):self.assertIn('已恢复，可以继续服务',text)
        inject=(p.OUT/'samples/r3-row14-inject.txt').read_text(encoding='utf8')
        self.assertIn('16 层',inject)
        report=(p.OUT/'samples/r3-row7-measurement-report.txt').read_text(encoding='utf8')
        self.assertIn('原 4 题回答',report)
        self.assertNotIn('变化不等于退化',report)

    def test_corrected_rows_do_not_borrow_api_half_evidence(self):
        plan=p.read(p.OUT/'corrected-demo/typical-rows.json')
        api=next(r for r in plan['rows'] if r['row']==18)
        under=next(r for r in plan['rows'] if r['row']==30)
        self.assertEqual(api['mechanism'],'18.api_half')
        self.assertEqual(api['status'],'AWAIT_API_HALF_SCREENSHOT_DEMO')
        self.assertNotIn('measurement',api)
        self.assertEqual(under['mechanism'],'18.variance_under4')
        self.assertEqual(under['original_artifact_row'],18)
        self.assertEqual(plan['additional_variants'][0]['mechanism'],'18.variance_over4')
        manual=(p.OUT/'corrected-demo/manual/row18.md').read_text(encoding='utf8')
        for action in ('show','inject','query','clean'):self.assertIn(f'dcat "{action} 18.api_half"',manual)
        self.assertNotIn('18.variance_under4',manual)
        self.assertEqual(len(p.read(p.OUT/'corrected-demo/row-mapping.json')['ledgers']),3)

    def test_coverage_corrections_and_primary_row7(self):
        ds={d['mechanism']:d for d in p.read(p.OUT/'descriptions.json')['rows']}
        self.assertEqual([c['row'] for c in ds['28.fia.query_partition_proxy']['coverage']],[35])
        self.assertIn(28,[c['row'] for c in ds['28.fia.query_partition_proxy']['original']['coverage']])
        self.assertEqual(ds['39.matmul_range']['kind'],'现象代理')
        self.assertIn('不产生 NaN/Inf',ds['39.matmul_range']['display'])
        plan=p.read(p.OUT/'corrected-demo/typical-rows.json')
        self.assertEqual(next(r for r in plan['rows'] if r['row']==7)['mechanism'],'external.mlp_output_rows')
        row28=next(r for r in plan['rows'] if r['row']==28)
        self.assertFalse(row28['counted_as_covered']);self.assertIsNone(row28['mechanism'])
        self.assertEqual(p.read(p.OUT/'coverage-counts.json')['primary_mechanisms'],sum(bool(r.get('mechanism')) for r in plan['rows']))
        manual=(p.OUT/'corrected-demo/manual/row7.md').read_text(encoding='utf8')
        for action in ('show','inject','query','clean'):self.assertIn(f'dcat "{action} external.mlp_output_rows"',manual)
        self.assertNotIn('external.module_input_gain',manual)

    def test_no_write_impact_requires_both_proofs(self):
        v=dict(exit_code=4,error='PRODUCT_ATTACHMENT_CONTRACT_REJECTED')
        for extra in ({},{'state_unchanged':True},{'service_healthy':True}):
            text=p.render('inject',dict(v,**extra))
            self.assertIn('改动状态未知',text);self.assertIn('暂停新流量',text)
            self.assertNotIn('服务可继续',text)
        self.assertIn('未改动，服务可继续',p.render('inject',dict(v,state_unchanged=True,service_healthy=True)))

    def test_show_only_warns_unverified_environment(self):
        self.assertIn('警告：未验证环境',p.render('show',dict(mechanism='18.api_half',applicability='AVAILABLE')))
        verified=p.read(p.OUT/'records/row7-mlp-show.json')
        self.assertNotIn('环境',p.render('show',verified))

    def test_script_output_preserves_json_file_contract(self):
        value=p.read(p.OUT/'records/row7-mlp-show.json')
        human=p.render('show',value,marker='/a/b.json')
        script=p.render('show',value,marker='/a/b.json',context=dict(output_mode='script'))
        self.assertEqual(human.splitlines()[:-1],script.splitlines()[:-1])
        self.assertEqual(human.splitlines()[-1],'详情：/a/b.json')
        self.assertEqual(script.splitlines()[-1],'JSON_FILE=/a/b.json')

    def test_calls_require_complete_business_join_and_time_requires_cycle(self):
        value=p.read(p.OUT/'fixtures/fixture-row7-mlp-query.json')
        joined=dict(complete=True,request_count=1,basis='ALL_BUSINESS_REQUESTS_ALL_RANKS',applied=128,failed=0)
        good=p.render('query',value,context=dict(business_counts=joined,enabled_elapsed_seconds=192,elapsed_basis='SAME_ENABLE_CYCLE_MONOTONIC'))
        self.assertIn('算子调用 128 次',good);self.assertIn('已开启 3 分 12 秒',good)
        for bad in (dict(joined,complete=False),dict(joined,request_count=2),dict(joined,basis='ALL_REQUESTS')):
            self.assertNotIn('算子调用',p.render('query',value,context=dict(business_counts=bad)))
        self.assertNotIn('已开启 3 分',p.render('query',value,context=dict(enabled_elapsed_seconds=192)))
        v=copy.deepcopy(value);v['result']['ranks'][1]['state']='UNKNOWN'
        v['result']['counts']['complete']=False
        text=p.render('query',v)
        self.assertNotIn('失败 0',text);self.assertIn('rank 1',text)

    def test_report_missing_or_inconsistent_values_not_invented(self):
        self.assertEqual(p.report_values({},{}),(None,None,None,None,None))
        d=p.R3/'evidence/window1/row-14-external_row14_int8_token_post/measurement-report.json'
        value=p.read(d)['result'];summary=dict(value['summary'],delta_nll_mean=123)
        self.assertEqual(p.report_values(value['record'],summary)[:4],(None,None,None,None))


if __name__=='__main__':unittest.main()
