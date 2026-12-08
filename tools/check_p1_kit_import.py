"""Probe the original readonly kit imports, without starting workers or inference."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import traceback

def main():
    kit,output=map(Path,sys.argv[1:3])
    sys.path.insert(0,str(kit))
    result=dict(device_access=False,model_loaded=False,injection=False,
                collection_tested=False,status='IMPORT_UNPROVEN')
    try:
        spec=importlib.util.spec_from_file_location('p1_original_readonly_serve',kit/'serve.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        api,setup,parser,parser_type,validate=module.api_components()
        from dcatpfi_contract_survey.worker import V11SurveyExtension
        result.update(status='IMPORT_PASSED_COLLECTION_UNPROVEN',
            api_module=api.__name__,api_file=inspect.getsourcefile(api),
            build_app_module=api.build_app.__module__,
            cli_setup_module=setup.__module__,parser_module=parser.__module__,
            extension=V11SurveyExtension.__module__+'.'+V11SurveyExtension.__qualname__,
            extension_methods=[n for n in vars(V11SurveyExtension) if n.startswith('dcat_')])
        actual=getattr(api,'build_and_serve',None)
        result['actual_build_and_serve_global_build_app_same']=bool(actual and actual.__globals__.get('build_app') is api.build_app)
    except Exception:
        result['error']=traceback.format_exc()
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    main()
