"""Review an installed projection inventory using CPU stand-ins and real metadata.

Run in an empty temporary directory, with the wheel installed under installed/
and only this tester and its fixtures under checks/. The last two arguments
are directories containing metadata. Neither weight contents nor a model
process are used.
"""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest import defaultTestLoader, TextTestRunner
from unittest.mock import patch


def review(dependencies, q4, v41, dummy_folder=None):
    site = Path('installed').resolve(strict=True)
    assert __debug__ and sys.flags.isolated and 'PYTHONPATH' not in os.environ
    sys.path[:0] = [str(site), dependencies]
    from dcatpfi_tools import service_install, service_discovery as api
    from fault_injection.b3 import service_projection_plan as plan
    from fault_injection.b3 import service_projection_binding as bindings
    from fault_injection.b3 import service_worker as worker
    assert not any(n.split('.')[0] in ('tools','experiments') or n.split('.')[0].endswith('_lab') for n in sys.modules)
    first = service_install.installed_files()
    assert Path(first['root']) == site
    proof, doc = plan.installed()
    assert plan.installed.cache_info().misses == 1
    sys.path.append(str(Path('checks').resolve(strict=True)))
    import test_projection_manifest as fixture
    import torch
    suite = defaultTestLoader.loadTestsFromModule(fixture)
    result = TextTestRunner(verbosity=0).run(suite)
    assert result.wasSuccessful() and not result.skipped
    names = [r['name'] for r in doc['contracts']]
    def forbidden(*args, **kwargs):
        raise AssertionError('attempt to rediscover or transfer a weight')

    examples = []
    combos = [('q4', q4, False, 60, False), ('q4', q4, True, 50, False),
              ('v41', v41, False, 168, False)]
    if dummy_folder is not None:
        combos.append(('v41', dummy_folder, False, 18, True))
    for family, folder, fused, count, dummy in combos:
        if family=='v41' and dummy_folder is not None:
            from test_v41_links import fixture as attention
            runner, identity, _, _ = attention(dummy=dummy)
        else:
            runner, identity, _, _ = fixture.model_fixture(family, fused)
        if dummy:
            runner.vllm_config.load_config=NS(load_format='dummy')
            identity.pop('replica',None)
        cfg = runner.vllm_config.model_config
        model_type, arch = (('qwen4_moe', 'Qwen4MoeForConditionalGeneration') if family=='q4'
                            else ('deepseek_v41', 'DeepseekV41ForCausalLM'))
        if family=='q4' and not fused:
            model_type='qwen4_exp'
            text=cfg.hf_text_config
            text.layer_types=['indexed_attention' if k=='full_attention' else k for k in text.layer_types]
        cfg.model = folder
        cfg.hf_config = NS(model_type=model_type, architectures=[arch])
        cfg.hf_text_config.model_type = model_type+'_text'
        runner.vllm_config.parallel_config = NS(data_parallel_size=1 if dummy else 2)
        unit = api.ReadOnlyWorker()
        unit.model_runner = runner

        def receiver(instance, phase, data):
            if phase == 'identity':
                instance._dcat_service_identity = identity
                return dict(ok=True, identity=identity)
            assert phase == 'resolve' and data['names'] == []
            return dict(ok=True, sites=worker.resolve_sites(runner,None,data['names'],identity,data['boots']))

        # Only the environment and distributed transport are stand-ins.
        # Do not intercept the resource, identity match or the binding code.
        with patch('dcatpfi_tools.service_replicas.observe', receiver), patch.object(api,'unarmed'), \
             patch.object(worker.ServiceExtension,'dcat_service',receiver), \
             patch.dict(os.environ, DCAT_DISCOVERY_SCOPE='catalogue'), \
             patch.object(bindings,'artifacts',wraps=bindings.artifacts) as hash_metadata, \
             patch.object(torch.Tensor,'cpu',forbidden), patch.object(torch.Tensor,'to',forbidden), \
             patch.object(worker,'candidate',forbidden):
            start = perf_counter_ns()
            unit.dcat_service('identity',{})
            startup = perf_counter_ns()-start
            timings = []
            previous = None
            for _ in range(3):
                start = perf_counter_ns()
                reply = unit.dcat_service('resolve',dict(boots={str(identity['rank']):identity['boot']},names=names))
                timings.append(perf_counter_ns()-start)
                inventory = reply['projection_inventory']
                assert not inventory['executable'] and inventory['manifest'] == proof
                assert inventory['referenced'] == inventory['declared'] and inventory['modules'] == count
                assert set(reply['sites']) == set(names) and all('permit' not in p for p in reply['sites'].values())
                if family=='v41' and dummy_folder is not None:
                    graph=inventory['attention']
                    assert len(graph['layers'])==(4 if dummy else 40)
                    assert not graph['unresolved'] and not graph['upstream_unresolved']
                    assert not (graph['routing_observed'] or graph['consumption_proven'])
                    assert inventory['artifact_scope']==('development_dummy' if dummy else 'public_candidate_not_field')
                assert previous is None or previous == reply
                previous = reply
            assert hash_metadata.call_count==1
            examples.append(dict(model=family,fused=fused,declared=inventory['declared'],modules=count,
                                 artifact_scope=inventory['artifact_scope'],
                                 startup_ns=startup,view_ns=timings,logical_sha256=inventory['selection'],
                                 metadata_checks=hash_metadata.call_count,weight_transfers=0,model_traversals=0))
            identity['boot']='new'
            stale=unit.dcat_service('resolve',dict(boots={str(identity['rank']):'new'},names=names))
            assert 'projection_inventory' not in stale
            assert all('GENERATION_DRIFT' in p['reason'] for p in stale['sites'].values())
    assert plan.installed.cache_info().misses == 1
    after = service_install.installed_files()
    assert after['sha256']==first['sha256']
    return dict(version=after['version'],implementation=after['sha256'],manifest=proof,examples=examples,
                loaded_before_tests=first['loaded'],after=len(after['loaded']),tests=result.testsRun,
                mocks=['model','tensors','unarmed','distributed transport'], discovery_only=True)


if __name__ == '__main__':
    if os.name == 'nt':
        library = Path(sys.executable).resolve().parents[1]/'native/poppler/Library/bin'
        if library.is_dir():
            dlls = os.add_dll_directory(str(library))
    print(json.dumps(review(*sys.argv[1:])))
