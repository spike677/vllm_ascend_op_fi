"""Build an immutable window, retaining its release provenance across later revisions."""
import hashlib,json
from pathlib import Path
from dcatpfi_tools.frozen_identity import implementation_manifest,tool_manifest,digest,verify_manifest
from dcatpfi_tools.records import canonical
from source_snapshot import source_files

NATIVE_FILES={'postwrite':'libdcat_postwrite.so','hccl_quant':'libblue_hccl_quant.so','hccl_observe':'libhccl_observe.so'}


def build(repo,implementation_path,native_directory):
    repo=Path(repo);native_directory=Path(native_directory)
    frozen=json.loads(Path(implementation_path).read_bytes())
    expected=frozen['implementation_sha256'];manifest=frozen['manifest']
    verify_manifest(manifest,expected,schema='dcat.frozen.implementation.v1')
    native={role:native_directory/name for role,name in NATIVE_FILES.items()}
    current=implementation_manifest(repo,native)
    actual=digest(current)
    # A release anchor is provenance, not permission to reuse prior evidence.
    # Current bytes always get their own identity; L3 checks any equivalence chain.
    window_record=dict(frozen, implementation_sha256=actual, manifest=current,
        release_implementation_sha256=expected, qualification_granted=False,
        evidence_reuse_requires_equivalence=(actual!=expected))
    tool=tool_manifest(repo);files=source_files(repo)
    for name in set(current['files'])|set(tool['files']):files[name]=(repo/name).read_bytes()
    for role,path in native.items():files['native/'+NATIVE_FILES[role]]=path.read_bytes()
    # Deployment build attestation is not an executable or a replacement ELF.
    # Its bytes enter source_manifest and the existing native deployment identity.
    sidecar=native_directory/'dcat-native-build.json'
    if sidecar.is_file():
        raw=sidecar.read_bytes();metadata=json.loads(raw)
        if (hashlib.sha256(raw).hexdigest()!='c61f1a27a78e27d65cb714f786a5f1015d64754550460027097ad0b04a973ea9'
                or metadata.get('library_sha256')!=current['native']['postwrite']['sha256']
                or metadata.get('cann')!='9.1.0'):
            raise ValueError('NATIVE_DEPLOYMENT_SIDECAR_MISMATCH')
        files['native/dcat-native-build.json']=raw
    files['implementation_manifest.json']=canonical(window_record)+b'\n'
    files['tool_manifest.json']=canonical(dict(tool_manifest_sha256=digest(tool),manifest=tool))+b'\n'
    return files,dict(implementation_sha256=actual,tool_manifest_sha256=digest(tool))


def verify_source(root):
    root=Path(root);identities={}
    for file,field,schema in [('implementation_manifest.json','implementation_sha256','dcat.frozen.implementation.v1'),
            ('tool_manifest.json','tool_manifest_sha256','dcat.window.tools.v1')]:
        record=json.loads((root/file).read_bytes());manifest=record['manifest']
        verify_manifest(manifest,record[field],schema=schema)
        for name,entry in manifest['files'].items():
            raw=(root/name).read_bytes()
            if len(raw)!=entry['bytes'] or hashlib.sha256(raw).hexdigest()!=entry['sha256']:
                raise ValueError('WINDOW_SOURCE_BYTES_CHANGED:'+name)
        for role,entry in manifest.get('native',{}).items():
            raw=(root/'native'/NATIVE_FILES[role]).read_bytes()
            if len(raw)!=entry['bytes'] or hashlib.sha256(raw).hexdigest()!=entry['sha256']:
                raise ValueError('WINDOW_NATIVE_BYTES_CHANGED:'+role)
        identities[field]=record[field]
    return identities


if __name__=='__main__':print(json.dumps(verify_source('/source'),sort_keys=True))
