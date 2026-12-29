"""No-device actual CLI, factory, slots and isolated kit checks; no model load."""
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import traceback
import types


def main():
    kit, argv_path, output = map(Path, sys.argv[1:4])
    sys.path.insert(0, str(kit))
    result = dict(status='FAILED', devices=False, model_loaded=False, injection=False,
                  actual_capture_tested=False)
    try:
        spec = importlib.util.spec_from_file_location('kit_serve', kit/'serve.py')
        serve = importlib.util.module_from_spec(spec); spec.loader.exec_module(serve)
        api, setup, parser_factory, parser_type, validate = serve.api_components()
        setup()
        parser = parser_factory(parser_type(description='kit-a6 no device'))
        argv = json.loads(argv_path.read_bytes())
        index = argv.index('--worker-extension-cls')
        argv[index + 1] = serve.EXTENSION
        args = parser.parse_args(argv); validate(args)
        import os
        os.environ['DCAT_CONTRACT_SURVEY_AUTHORITY'] = 'dedicated-readonly-only'
        serve.validate(args, [0, 1])
        original = api.build_app
        serve.install(api, [0, 1])
        assert api.build_and_serve.__globals__['build_app'] is api.build_app
        parameters = inspect.signature(original).parameters
        kwargs = {'supported_tasks': ('generate',)} if 'supported_tasks' in parameters else {}
        app = api.build_app(args, **kwargs)
        routes = [getattr(r, 'path', None) for r in app.router.routes]
        assert '/v11/contracts' in routes and '/v11/contracts/capture/{action}' in routes
        assert '/b3/control' not in routes
        api.build_app = original
        from dcatpfi_contract_survey.worker import V11SurveyExtension
        assert not hasattr(V11SurveyExtension, 'demoncat_b3')
        forbidden = {n: getattr(m, '__file__', None) for n, m in sys.modules.items()
                     if n == 'fault_injection' or n.startswith('fault_injection.')
                     or n == 'demoncat' or n.startswith('demoncat.')}
        result['product_imports'] = forbidden
        assert not forbidden, 'READONLY_KIT_PRODUCT_IMPORTS'
        # Actual slotted class, CPU values only. No framework constructors run.
        from vllm.v1.worker.gpu.input_batch import InputBatch
        from dcatpfi_contract_survey.readonly_v2_rows import request_rows
        import numpy as np
        batch = object.__new__(InputBatch)
        for name, value in dict(req_ids=['b', 'a'], num_reqs=2, idx_mapping_np=np.array([5, 2]),
                                num_scheduled_tokens=np.array([2, 1]), query_start_loc_np=np.array([0, 2, 3]),
                                num_tokens=3, num_draft_tokens=0).items():
            setattr(batch, name, value)
        runner = types.SimpleNamespace(req_states=types.SimpleNamespace(req_id_to_index={'a': 2, 'b': 5}))
        rows = request_rows(runner, batch)
        assert rows['token_row_ranges'] == {'b': [0, 2], 'a': [2, 3]}
        result.update(status='PASSED', selected_entry=api.__name__, parser_module=parser_factory.__module__,
                      setup_module=setup.__module__, actual_batch_class=InputBatch.__module__+'.'+InputBatch.__name__,
                      cpu_constructed_rows=rows, no_injection_interface=True)
    except Exception:
        result['error'] = traceback.format_exc()
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result))
    raise SystemExit(result['status'] != 'PASSED')


if __name__ == '__main__':
    main()
