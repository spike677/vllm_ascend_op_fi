"""Read archived installed CLI transcripts from a single held generation.

Never call a command, unpause, grant permission or perform a restart. A later
private cold check remains distinct from the original generation's stop.
"""
from hashlib import sha256
import json
from pathlib import Path

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_admission import _unique
from dcatpfi_tools.service_ep_resident import POLICY
from . import paired_resident,paired_cold_io
from .dedicated_review import require,check_members


def _json(raw):
    return json.loads(raw,object_pairs_hook=_unique)


def _source(root,name):
    path=root/name
    require(path.is_file() and not path.is_symlink() and path.resolve().parent==root.resolve(),
            'HELD_SOURCE')
    return path.read_bytes()


def _transcript(folder,*,row,program,run,installed):
    root=Path(folder)
    index=_source(root,'transcript.json')
    record=_json(index)
    require(row['recovery']==POLICY and program in ('dcat','dcatpfi-registry') and
            record['program']==program and record['run']==run and record['installed']==installed
            and record['task']==row['task'] and record['public']==row['public'],'HELD_DECLARATION')
    # The recorded command must contain the actual selector. The ELF alias
    # alone, an unexpanded placeholder or a command from another task fails.
    actions=row['registry' if program=='dcatpfi-registry' else 'dcat']
    expected=([program,'list'],[program,'show',actions['enable'][2]],
              actions['enable'],actions['status'],actions['disable'])
    require(type(record['calls']) is list and len(record['calls'])==len(expected),'HELD_SEQUENCE')
    files={}
    replies=[]
    for call,argv,code in zip(record['calls'],expected,(0,0,0,0,5),strict=True):
        name=call['file']
        require(type(name) is str and name.endswith('.json') and name not in files and
                Path(name).name==name and not any(c in name for c in ('/',chr(92),':')) and
                name not in ('transcript.json','permit-wire.json') and call['argv']==argv
                and type(call['exit']) is int
                and call['exit']==code,'HELD_COMMAND')
        raw=_source(root,name)
        require(sha256(raw).hexdigest()==call['sha256'],'HELD_DIGEST')
        reply=_json(raw)
        require(type(reply['exit_code']) is int and reply['exit_code']==code and
                reply['qualification_granted'] is False and not reply.get('status_unknown') and
                not reply.get('control_transport_error'),'HELD_REPLY')
        replies.append(reply)
        files[name]=call['sha256']
    return replies,files,sha256(index).hexdigest()


def review(folder,*,row,program,run,installed,expected,replacement=None):
    """Rebuild the byte reference only after verifying the complete held stop."""
    replies,files,index_sha=_transcript(folder,row=row,program=program,run=run,installed=installed)
    listing,shown,opened,query,stopped=replies
    root=Path(folder)
    startup=_source(root,'start-0')
    view=_json(startup)
    public=row['public']
    name=row['internal']
    check_members(listing['ranks'],view['members'],[x['boot'] for x in view['identity']])
    require(listing['command']['verb']=='list' and listing['public_name'] is None
            and listing['public_catalogue']=={public:shown['source_metadata']}
            and listing['service']==run and listing['identity']==view['identity']
            and listing['inflight']==0 and listing['active_key'] is None
            and listing['sites'][name]==shown['sites'][name],'HELD_CATALOGUE')
    require(stopped['code']==POLICY and stopped['restart_required'] is stopped['recovery_required'] is True
            and stopped['stop_proven'] is True and stopped['traffic_released'] is False
            and stopped['counts_as_online_clean'] is stopped['recovery_proven'] is False
            and stopped['release_allowed'] is False and stopped['service']==run
            and stopped['generation']==opened['active_key']['key'][2]
            and stopped['operation']==stopped['evidence']['operation']
            and stopped['operation']!=opened['evidence']['operation'],'HELD_STOP')
    require(query.get('resident_reads') and not query.get('resident_reads_unavailable'),
            'HELD_SAME_QUERY_READS')
    raw=_source(root,'permit-wire.json')
    cycle=dict(program=program,apis=[view],installed=installed,expected=expected,run=run,
               permit_bytes=raw,show=shown,opened=opened,query=query,stopped=stopped)
    anchor=paired_resident.recovery_reference(cycle,variant=name)
    sources={'start-0':sha256(startup).hexdigest(),'transcript.json':index_sha,
             'permit-wire.json':sha256(raw).hexdigest()}
    report=dict(command_files=files,sources=sources,reference=anchor,reference_sha256=fingerprint(anchor),
                original=run,generation=stopped['generation'],installed=installed,variant=name,
                operation=stopped['operation'],same_query_verified=True,public=public,
                task=row['task'],program=program,stop_proven=True,policy=POLICY,
                traffic_released=False,recovery_proven=False,counts_as_online_clean=False,
                field_elf_proven=False,qualification_granted=False,
                pending=['old_service_exit','model_source_and_image','cache_generation',
                         'new_generation_bytes','new_inference_both_engines','post_request_audit'])
    if replacement is not None:
        cold=paired_cold_io.replay(Path(replacement),cycle,variant=name)
        require(cold['originals_match'] and cold['reference']==report['reference_sha256']
                and cold['service']!=run and not cold['release_allowed']
                and not cold['recovery_proven'],'HELD_NEW_GENERATION')
        report.update(replacement=cold,pending=cold['pending'])
    return report
