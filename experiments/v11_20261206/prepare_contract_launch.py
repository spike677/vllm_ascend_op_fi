"""Prepare a dedicated readonly command while preserving inference arguments."""
import argparse
import hashlib
import json
import pathlib
import shlex
import sys
import os

EXTENSION = 'dcatpfi_contract_survey.worker.V11SurveyExtension'


def prepare(original, kit, members, port, *, image_inspect=None, model_manifest=None):
    if not isinstance(original, list) or not original or not all(type(x) is str for x in original):
        raise ValueError('ORIGINAL_ARGV_JSON_ARRAY_REQUIRED')
    if (not members or len(set(members)) != len(members) or
            any(type(r) is not int or r < 0 for r in members) or not 1024 <= port <= 65535):
        raise ValueError('ACTUAL_MEMBERS_AND_DEDICATED_PORT_REQUIRED')
    args = list(original)
    if '-m' in args:
        offset = args.index('-m')
        if args[offset+1] not in ('vllm.entrypoints.openai.api_server', 'vllm.entrypoints.launchers.api_server.entry'):
            raise ValueError('UNREVIEWED_ORIGINAL_PYTHON_ENTRY')
        args = args[offset+2:]
    elif len(args) >= 3 and pathlib.PurePosixPath(args[0]).name == 'vllm' and args[1] == 'serve':
        args = args[2:]
        if not args[0].startswith('-'):
            args = ['--model', args[0], *args[1:]]
    elif not args[0].startswith('--'):
        raise ValueError('ORIGINAL_EXEC_ARGV_REQUIRED_NOT_SHELL_TEXT')
    # Do not eval shell, source a startup script or guess its model directory.
    keep=[]; removed=[]; index=0
    replacement={'--host','--port','--worker-extension-cls'}
    while index < len(args):
        value=args[index];key=value.split('=',1)[0]
        if key in replacement:
            if '=' in value:
                removed.append([value]);index+=1
            else:
                if index+1 >= len(args) or args[index+1].startswith('--'):
                    raise ValueError('ORIGINAL_OPTION_VALUE_MISSING:'+key)
                removed.append(args[index:index+2]);index+=2
        else:
            keep.append(value);index+=1
    command=[sys.executable,'-P',str(pathlib.Path(kit).resolve()/'serve.py'),*keep,
             '--host','127.0.0.1','--port',str(port),'--worker-extension-cls',EXTENSION]
    model=None
    for i,value in enumerate(keep):
        if value=='--model' and i+1<len(keep):model=keep[i+1]
        elif value.startswith('--model='):model=value.split('=',1)[1]
    if not model or not image_inspect or not model_manifest:
        raise ValueError('IMAGE_INSPECT_AND_MODEL_MANIFEST_REQUIRED')
    from readonly_launch_identity import identity
    identities=identity(image_inspect,model_manifest,model)
    root=str(pathlib.Path(kit).resolve())
    env={'DCAT_CONTRACT_SURVEY_AUTHORITY':'dedicated-readonly-only',
         'DCAT_CONTRACT_SURVEY_MEMBERS':json.dumps(members),
         'DCAT_IMAGE_DIGEST':identities['image_digest'],
         'DCAT_MODEL_ARTIFACT_MANIFEST_SHA256':identities['model_artifact_manifest_sha256'],
         'PYTHONPATH':os.pathsep.join([root]+[p for p in os.environ.get('PYTHONPATH','').split(os.pathsep) if p and p!=root])}
    # Printing a command that only records env in JSON caused spawn Workers
    # to lose the kit path. The executable command now carries these values.
    command=['env',*[k+'='+v for k,v in env.items()],*command]
    return dict(schema='dcat.readonly-launch.v1',original_argv_sha256=hashlib.sha256(json.dumps(original).encode()).hexdigest(),
        command=command,preserved_inference_arguments=keep,replaced_listener_and_extension=removed,
        environment=env,identity=identities,
        command_shell=shlex.join(command),injection_allowed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original-argv',required=True);p.add_argument('--kit',required=True)
    p.add_argument('--members',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--output',required=True)
    p.add_argument('--image-inspect',required=True);p.add_argument('--model-manifest',required=True)
    a=p.parse_args();result=prepare(json.loads(pathlib.Path(a.original_argv).read_bytes()),a.kit,json.loads(a.members),a.port,
                                  image_inspect=a.image_inspect,model_manifest=a.model_manifest)
    pathlib.Path(a.output).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(result['command_shell'])
