"""Run the service CPU regression against a clean wheel in an isolated interpreter."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

TESTS=('test_squeeze_v1_19','test_squeeze_v2_19','test_qsa_input21','test_service_projection20','test_service20',
       'test_service_native20','test_service_identity21','test_projection_contract22')


ROLE_TESTS=('test_service_position_ops','test_service_text24','test_v41_text24',
            'test_service_swa24','test_swa_reader24')


def suites_for(wheel):
    with ZipFile(wheel) as archive:
        added = 'fault_injection/b3/service_text.py' in archive.namelist()
        joint = all('fault_injection/b3/'+module+'.py' in archive.namelist() for module in
                    ('service_v41_cache','service_v41_alias','service_swa_write'))
        has_cache = all('fault_injection/b3/service_qsa_'+stem+'.py' in archive.namelist()
                        for stem in ('cache','pages','state'))
        has_alias = 'fault_injection/b3/service_gdn.py' in archive.namelist()
        if any(x in wheel.name for x in ('dev2026121603','dev2026121604','dev2026121605','dev2026121606','dev2026121607','dev2026121608','dev2026121609','dev2026121610','dev2026121611','dev2026121612','dev2026121613')) and 'fault_injection/b3/service_key_reference.py' not in archive.namelist():
            raise ValueError('KEY_REFERENCE_MISSING')
        if any(x in wheel.name for x in ('dev2026121602','dev2026121603','dev2026121604','dev2026121605','dev2026121606','dev2026121607','dev2026121608','dev2026121609','dev2026121610','dev2026121611','dev2026121612','dev2026121613')) and not (joint and has_cache and has_alias and added):
            raise ValueError('JOINT_ADAPTER_MISSING')
        if 'dev2026121601' in wheel.name and not (has_cache and has_alias and added):
            raise ValueError('CACHE_ADAPTER_MISSING')
        if any(v in wheel.name for v in ('dev2026121510','dev2026121511')) and not (has_alias and added and
                'fault_injection/b3/service_alias.py' in archive.namelist()):
            raise ValueError('ALIAS_ADAPTER_MISSING')
        if any(v in wheel.name for v in ('dev2026121508','dev2026121509')) and not added:
            raise ValueError('ROLE_ADAPTER_MISSING')
        if any(v in wheel.name for v in ('dev2026121605','dev2026121606','dev2026121607','dev2026121608','dev2026121609','dev2026121610','dev2026121611','dev2026121612','dev2026121613')):
            check(all('fault_injection/b3/service_'+name+'.py' in archive.namelist()
                      for name in ('mlp','expert_ops')), 'MLP_ADAPTER_MISSING')
        has_output='fault_injection/b3/service_nonfinite_head.py' in archive.namelist()
        has_survey='fault_injection/b3/service_projection_survey.py' in archive.namelist()
        has_range='fault_injection/b3/service_matmul_head.py' in archive.namelist()
        has_reduce='fault_injection/b3/service_matmul_v41.py' in archive.namelist()
        has_discovery='dcatpfi_tools/service_discovery.py' in archive.namelist()
        has_visual='fault_injection/b3/service_visual.py' in archive.namelist()
        has_attention_trace='fault_injection/b3/service_attention_survey.py' in archive.namelist()
        if has_attention_trace or 'dev2026121710' in wheel.name:
            check(has_attention_trace and 'fault_injection/b3/service_attention_snapshot.py'
                  in archive.namelist(), 'ATTENTION_TRACE_DEPENDENCIES')
        has_mass='fault_injection/b3/service_replay.py' in archive.namelist()
        if has_mass or 'dev2026121709' in wheel.name:
            check(has_mass and 'fault_injection/engines/attention.py' in archive.namelist() and
                  all('fault_injection/b3/service_replay_'+p+'.py' in archive.namelist()
                      for p in ('ops','pages','step','site')), 'MASS_COMPONENT')
        has_destination='fault_injection/b3/service_destination.py' in archive.namelist()
        if has_destination or 'dev2026121708' in wheel.name:
            check(has_destination and all('fault_injection/b3/service_destination_'+p+'.py' in archive.namelist()
                                          for p in ('ops','site','read','group')), 'RESIDUAL_ADAPTER_MISSING')
        has_restore_index='fault_injection/b3/service_restore_index.py' in archive.namelist()
        has_measure='fault_injection/b3/service_matmul_measure.py' in archive.namelist()
        has_result='fault_injection/b3/service_matmul_result.py' in archive.namelist()
        if has_survey or 'dev2026121704' in wheel.name:
            check(has_survey and all('fault_injection/b3/service_matmul_'+part+'.py' in archive.namelist()
                                      for part in ('ops','private','trace','layout')), 'SURVEY_MISSING')
        has_sampler='fault_injection/b3/service_sampling.py' in archive.namelist()
        if has_sampler or 'dev2026121701' in wheel.name:
            check(has_sampler and all('fault_injection/b3/service_sampling_'+part+'.py' in archive.namelist()
                                     for part in ('ops','cdf','noise','site')), 'SAMPLING_ADAPTER_MISSING')
        if has_sampler or has_output or 'dev2026121618' in wheel.name:
            check(has_output and all('fault_injection/b3/service_nonfinite_'+part+'.py' in archive.namelist()
                                     for part in ('ops','rows','group','call','shared')), 'OUTPUT_ADAPTER_MISSING')
        has_reduction='fault_injection/b3/service_reduction.py' in archive.namelist()
        if has_output or has_reduction or 'dev2026121617' in wheel.name:
            check(has_reduction and all('fault_injection/b3/service_reduction_'+k+'.py' in archive.namelist()
                                       for k in ('ops','site','read')), 'ORDER_ADAPTER_MISSING')
        has_vocab='fault_injection/b3/service_vocabulary.py' in archive.namelist()
        if has_reduction or has_vocab or any(x in wheel.name for x in ('dev2026121615','dev2026121616')):
            check(has_vocab and all('fault_injection/b3/service_vocabulary_'+k+'.py' in archive.namelist()
                                    for k in ('ops','site','group','read')),'VOCAB_ADAPTER_MISSING')
        has_gate='fault_injection/b3/service_gate.py' in archive.namelist()
        if has_gate or 'dev2026121614' in wheel.name:
            check(has_gate and has_alias and has_cache and joint and added and all(
                'fault_injection/b3/service_'+k+'.py' in archive.namelist()
                for k in ('gate_call','gate_ops','mlp','expert_ops','key_reference','moe','tail')),
                'GATE_ADAPTER_MISSING')
        tail='fault_injection/b3/service_tail.py' in archive.namelist()
        if any(v in wheel.name for v in ('dev2026121612','dev2026121613')):
            check(tail and joint and has_cache,'TAIL_ADAPTER_MISSING')
        has_moe='fault_injection/b3/service_moe.py' in archive.namelist()
        if any(k in wheel.name for k in ('dev2026121608','dev2026121609','dev2026121610','dev2026121611','dev2026121612','dev2026121613')) or has_moe:
            check(has_moe and all('fault_injection/b3/service_'+key+'.py' in archive.namelist()
                  for key in ('dispatch_ops','moe_call','moe_sources')), 'MOE_ADAPTER_MISSING')
    cache_tests=('test_qsa_pages32','test_qsa_state33','test_qsa_cache34') if has_cache else ()
    swa_tests=('test_v41_alias31','test_swa_write35','test_v41_cache35') if joint else ()
    if any(x in wheel.name for x in ('dev2026121603','dev2026121604','dev2026121605','dev2026121606','dev2026121607','dev2026121608','dev2026121609','dev2026121610','dev2026121611','dev2026121612','dev2026121613')):
        cache_tests += ("test_key_reference38",)
    if any(v in wheel.name for v in ('dev2026121605','dev2026121606','dev2026121607','dev2026121608','dev2026121609','dev2026121610','dev2026121611','dev2026121612','dev2026121613')):
        cache_tests += ('test_service_mlp44',)
    if tail:
        cache_tests += ('test_tail61',)
    if has_gate:
        cache_tests += ('test_gate_ops56','test_gate_call69')
        for suite in ('test_key_reference38','test_service_mlp44'):
            if suite not in cache_tests:
                cache_tests+=(suite,)
    if has_reduction:
        cache_tests+=('test_service_reduction_ops','test_service_reduction_binding')
    if has_sampler:
        cache_tests+=('test_service_sampling_ops','test_service_sampling_cdf','test_service_sampling_binding')
    if 'dev2026121703' in wheel.name:
        cache_tests+=('test_service_sampling_worker',)
    if has_output:
        cache_tests+=('test_service_nonfinite_ops','test_service_nonfinite_binding')
    if has_vocab:
        cache_tests += ('test_vocabulary_ops74','test_vocabulary_service75')
        if 'dev2026121615' not in wheel.name:
            cache_tests += ('test_service_show',)
    if has_moe:
        cache_tests += ('test_service_dispatch47','test_service_moe47')
    if has_survey:
        cache_tests+=('test_service_matmul_ops','test_service_matmul_private','test_service_matmul_trace',
                      'test_service_matmul_layout','test_projection_survey')
    if has_result:
        cache_tests+=('test_service_matmul_result','test_service_matmul_linear')
    if has_restore_index:
        cache_tests+=('test_service_restore_index',)
    if has_range:
        check(has_result and has_reduction, 'RANGE_READERS')
        cache_tests+=('test_service_range_head',)
    if has_discovery:
        cache_tests+=('test_service_discovery',)
    if has_visual:
        cache_tests+=('test_visual_operands','test_visual_reader','test_visual_binding',
                      'test_visual_cache','test_visual_admission')
    if has_attention_trace:
        cache_tests+=('test_attention_survey',)
    if has_mass:
        cache_tests+=('test_service_attention_mass','test_service_replay_ops','test_service_replay_pages',
                      'test_service_replay_read')
    if has_destination:
        cache_tests+=('test_service_destination_ops','test_service_destination_read')
    if has_reduce:
        check(has_range,'RANGE_SHARED_CALL')
        cache_tests+=('test_service_matmul_reduce',)
    if has_measure:
        check(has_result and has_survey, 'RANGE_MEASURE_DEPENDENCIES')
        cache_tests+=('test_service_matmul_measure',)
    return TESTS + cache_tests + (ROLE_TESTS if added else ()) + (('test_service_gdn29',) if has_alias else ()) + swa_tests


def check(value,reason):
    if not value:raise RuntimeError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def isolated(wheel):
    base=Path.cwd().resolve()
    dest=base/'installed'
    check(sys.flags.isolated and 'PYTHONPATH' not in os.environ,'ENV')
    if os.name=='nt' and os.environ.get('DCAT_CPU_DLL_DIR'):
        # The test machine provides the VC runtime outside of System32.
        dll=os.add_dll_directory(os.environ['DCAT_CPU_DLL_DIR'])
    deps=os.environ.get('DCAT_CPU_DEPENDENCIES')
    if deps:
        check(sys.flags.no_site and Path(deps).is_absolute() and Path(deps).is_dir(),'ISOLATED_DEPS')
        sys.path.insert(0,deps)
    sys.path.insert(0,str(dest))
    from importlib import metadata
    owners=list(metadata.distributions(name='demoncatpfi'))
    check(len(owners)==1 and Path(owners[0].locate_file('')).resolve()==dest,'INSTALL_OWNER')
    with ZipFile(wheel) as z:
        source={p:sha(z.read(p)) for p in z.namelist() if p.endswith('.py')}
    for p,expected in source.items():
        check(sha((dest/p).read_bytes())==expected,'FILE:'+p)
    suites=unittest.TestSuite()
    fixtures={}
    for name in suites_for(wheel):
        path=base/(name+'.py')
        fixtures[name]=sha(path.read_bytes())
        spec=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
        suites.addTests(unittest.defaultTestLoader.loadTestsFromModule(mod))
    names=sorted(t.id() for suite in suites for t in suite)
    results=unittest.TextTestRunner().run(suites)
    check(results.wasSuccessful() and len(names)==results.testsRun,'CPU')
    loaded={}
    for mod in list(sys.modules.values()):
        name=getattr(mod,'__name__','')
        if name.split('.')[0] in ('fault_injection','dcatpfi_tools','demoncat'):
            file=Path(mod.__file__).resolve()
            rel=file.relative_to(dest).as_posix()
            check(rel in source and sha(file.read_bytes())==source[rel],'WRONG_IMPORT:'+rel)
            loaded[rel]=source[rel]
    check('fault_injection/b3/service_worker.py' in loaded and
          'dcatpfi_tools/service_control.py' in loaded,'NOT_LOADED')
    skipped={t.id():s for t,s in results.skipped}
    result=dict(artifact=sha(wheel.read_bytes()),loaded=loaded,checked=len(source),
                isolated=True,single_owner=True,no_site=bool(sys.flags.no_site),devices_used=False,fixtures=fixtures,
                legacy_source_only={'test_service_transition19':'B.2 scheduler_control excluded. Test service_engine via test_service20.'},
                passed=[n for n in names if n not in skipped],skipped=skipped,qualification_granted=False)
    (base/'tested.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf8')


def main(root,report):
    build=json.loads((root/'build.json').read_bytes())
    wheel=(root/build['wheel']).resolve()
    check(sha(wheel.read_bytes())==build['sha256'],'BUILD')
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    env['OMP_NUM_THREADS']='2'
    py=[sys.executable,'-I','-B']
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        fixtures=Path(__file__).resolve().parents[2]/'tests'/'product_tools'
        shutil.copyfile(__file__,folder/Path(__file__).name)
        for name in suites_for(wheel):
            locations=[base/(name+'.py') for base in (fixtures,Path(__file__).resolve().parent)]
            candidates=[p for p in locations if p.is_file()]
            check(len(candidates)==1,'FIXTURE_MISSING_OR_AMBIGUOUS:'+name)
            shutil.copyfile(candidates[0],folder/candidates[0].name)
        subprocess.run(py+['-m','pip','install','--no-index','--no-deps','--no-compile','--quiet',
                           '--target','installed',str(wheel)],cwd=tmp,env=env,check=True)
        clean=py+(['-S'] if env.get('DCAT_CPU_DEPENDENCIES') else [])
        subprocess.run(clean+['service_cpu20.py','--isolated',str(wheel)],cwd=tmp,env=env,check=True)
        result=json.loads((folder/'tested.json').read_bytes())
        check(result['artifact']==build['sha256'],'ARTIFACT')
        report.write_bytes((json.dumps(result,sort_keys=True,indent=2)+'\n').encode())
        print(result['checked'],len(result['loaded']),len(result['passed']),result['skipped'])


if __name__=='__main__':
    if sys.argv[1]=='--isolated':isolated(Path(sys.argv[2]))
    else:main(Path(sys.argv[1]),Path(sys.argv[2]))
