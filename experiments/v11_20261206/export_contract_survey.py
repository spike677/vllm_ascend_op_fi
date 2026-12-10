"""Export an isolated, readonly namespace; no rc1 installation is changed."""
import hashlib
import json
import pathlib
import pprint
import tarfile

ROOT=pathlib.Path(__file__).resolve().parents[2]
MODULES=('capability_inventory','model_profile','stack','environment','group',
         'deployment_bindings','entry_contract_catalog','contract_survey','contract_observer',
         'readonly_v2_rows','three_channel_observer','readonly_api_profile','source_contracts','reviewed_source_contracts','reviewed_source_contracts_030','reviewed_source_contracts_qwen4')

def sha(data):return hashlib.sha256(data).hexdigest()

def export(output, definitions):
    output=pathlib.Path(output);output.mkdir(parents=True,exist_ok=False)
    package=output/'dcatpfi_contract_survey';package.mkdir()
    provenance={}
    for name in MODULES:
        source=ROOT/'fault_injection/b3'/f'{name}.py'
        target=package/source.name
        raw=source.read_bytes();transform='byte_identical'
        if name=='contract_observer':
            # An isolated kit has no product Runtime/adapter registration.
            # Keep the dedicated readonly V1/V2 row observer, omit only this
            # optional product registry lookup, and record the transformation.
            lookup=('    from .runner_adapters import for_runner\n'
                    '    adapter = for_runner(runner)\n'
                    "    if adapter is not None and adapter.kind == 'prepared_batch':\n"
                    '        return adapter.rows()\n')
            text=raw.decode('utf8').replace('\r\n','\n')
            assert text.count(lookup)==1,'READONLY_ADAPTER_LOOKUP_SOURCE_CHANGED'
            raw=text.replace(lookup,'').encode('utf8')
            transform='omit optional product adapter registry; isolated kit never registers a Runtime'
        target.write_bytes(raw)
        provenance[str(target.relative_to(output))]=dict(source=str(source.relative_to(ROOT)).replace('\\','/'),
            source_sha256=sha(source.read_bytes()),transform=transform)
    (package/'__init__.py').write_text('"""Isolated readonly survey: no injection Runtime or handlers are shipped."""\n')
    # Definitions are literal metadata, not executable handlers. Keep the exact
    # reviewed dictionary identities without importing the full fault runtime.
    (package/'recipes.py').write_text('"""Literal recipe metadata for readonly reporting."""\nRECIPES = '+
                                   pprint.pformat(definitions,sort_dicts=True,width=100)+'\n',encoding='utf-8')
    source=ROOT/'src/demoncat/runtime/vllm_ascend/worker_extension/v11_survey_extension.py'
    raw=source.read_text(encoding='utf-8').replace('from fault_injection.b3.','from dcatpfi_contract_survey.')
    # The old Runtime-backed survey is intentionally absent from this kit.
    raw=raw.split('    def dcat_v11_survey(self):')[0]
    (package/'worker.py').write_text(raw,encoding='utf-8')
    provenance['dcatpfi_contract_survey/worker.py']=dict(source=str(source.relative_to(ROOT)).replace('\\','/'),
        source_sha256=sha(source.read_bytes()),transform='readonly namespace imports; omit legacy Runtime-backed method')
    source=ROOT/'dcatpfi_tools/b3_host_entry.py'
    (package/'host_entry.py').write_bytes(source.read_bytes())
    provenance['dcatpfi_contract_survey/host_entry.py']=dict(source=str(source.relative_to(ROOT)).replace('\\','/'),
        source_sha256=sha(source.read_bytes()),transform='byte_identical')
    source=ROOT/'experiments/v11_20261206/contract_survey_server.py'
    raw=source.read_text(encoding='utf-8').replace('from fault_injection.b3.','from dcatpfi_contract_survey.')
    raw=raw.replace('from dcatpfi_tools.b3_host_entry import', 'from dcatpfi_contract_survey.host_entry import')
    raw=raw.replace('demoncat.runtime.vllm_ascend.worker_extension.v11_survey_extension.V11SurveyExtension',
                    'dcatpfi_contract_survey.worker.V11SurveyExtension')
    (output/'serve.py').write_text(raw,encoding='utf-8')
    provenance['serve.py']=dict(source=str(source.relative_to(ROOT)).replace('\\','/'),
        source_sha256=sha(source.read_bytes()),transform='readonly namespace imports and extension path')
    source=ROOT/'experiments/v11_20261206/contract_survey_client.py'
    (output/'collect.py').write_bytes(source.read_bytes())
    source=ROOT/'experiments/v11_20261206/prepare_contract_launch.py'
    (output/'prepare-launch.py').write_bytes(source.read_bytes())
    source=ROOT/'experiments/v11_20261206/readonly_launch_identity.py'
    (output/source.name).write_bytes(source.read_bytes())
    source=ROOT/'docs/v1.1-20261206/entry-audit-20261207/kit-a6-launch-notes.md'
    (output/'README.md').write_bytes(source.read_bytes())
    (output/'check.py').write_text('''import hashlib, importlib, json, pathlib, sys
root=pathlib.Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_bytes())
for name,digest in manifest.items():
    path=(root/name).resolve()
    assert path.is_relative_to(root) and hashlib.sha256(path.read_bytes()).hexdigest()==digest, name
for name in ("capability_inventory","deployment_bindings","contract_survey","contract_observer","three_channel_observer","readonly_api_profile","worker","recipes"):
    loaded=importlib.import_module("dcatpfi_contract_survey."+name)
    assert pathlib.Path(loaded.__file__).resolve().is_relative_to(root)
assert not any(n=="fault_injection" or n.startswith("fault_injection.") or n=="demoncat" or n.startswith("demoncat.") for n in sys.modules)
from dcatpfi_contract_survey.stack import StackAdapter
probe=StackAdapter().check_source("readonly.unreviewed_fixture",__file__)
assert probe["status"]=="UNKNOWN" and not probe["admissible"]
from dcatpfi_contract_survey.worker import V11SurveyExtension
assert not hasattr(V11SurveyExtension,"demoncat_b3")
print(json.dumps({"status":"READONLY_KIT_IMPORTS_AND_SHA_PASSED","files":len(manifest),"injection_available":False}))
''',encoding='utf-8')
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    manifest={str(p.relative_to(output)).replace('\\','/'):sha(p.read_bytes())
              for p in output.rglob('*') if p.is_file()}
    (output/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    return dict(files=len(manifest),manifest_sha256=sha((output/'manifest.json').read_bytes()),
                read_only=True,qualification_granted=False,injection_available=False)

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    from fault_injection.b3.recipes import RECIPES
    print(json.dumps(export(sys.argv[1],RECIPES)))
