"""Verify literal CFE, companion argv and saved JSON without executing any command."""
import hashlib
import json
from pathlib import Path
import shlex

from dcatpfi_tools import service_paired_commands as commands
from dcatpfi_tools.records import section
from .dedicated_review import require


def actions(data,records):
    """Parse only the three no-argument actions. No shell or substitution."""
    blocks=data.decode('utf8').strip().split('\n\n')
    require(len(blocks)==len(records) and bool(blocks),'FIELD_CFE_COUNT')
    seen=set()
    result={}
    for block,row in zip(blocks,records,strict=True):
        key=row['public']
        head,mechanism,*body=block.splitlines()
        require(head=='['+row['alias']+']' and row['alias']==commands.alias(key)
                and mechanism=='mechanism = '+key and len(body)==3 and key not in result
                and head.lower() not in seen,'FIELD_CFE_SECTION')
        seen.add(head.lower())
        actions={}
        for line,(sign,verb,cli) in zip(body,(('+','enable','inject'),('?','status','query'),
                                                ('-','disable','clean')),strict=True):
            left,sep,literal=line.partition(' = ')
            require(left==sign and sep and not any(t in literal for t in ('#','$','\r','\x00')),
                    'FIELD_CFE_TOKEN')
            args=shlex.split(literal)
            require(args==row['registry'][verb] and args[:3]==['dcatpfi-registry',verb,section(key)]
                    and shlex.join(args)==literal and row['dcat'][verb]==['dcat',cli,key,*args[3:]],
                    'FIELD_CFE_ARGV')
            expected=row['target_filter'] if verb=='enable' else {}
            require(args[3:]==[x for name in ('module_glob','layers') if name in expected
                               for x in ('--'+name.replace('_','-'),expected[name])],'FIELD_CFE_SCOPE')
            actions[verb]=args
        result[key]=actions
    return result


def read(directory,*,installed,records):
    """Compare the emitted files to the pinned task of this installed instance."""
    folder=Path(directory)
    doc=json.loads((folder/'commands.json').read_bytes())
    raw=(folder/'paired.cfe').read_bytes()
    from dcatpfi_tools.service_dedicated_worker import selected_service
    release=selected_service()
    require(doc.get('model_release')==(release.receipt if release else None)
            and doc['schema']=='paired-cfe.1' and doc['implementation']==installed
            and doc['profile']=='isolated-q4-2x2' and doc['task']==('model.1' if release else records[0]['task'])
            and doc['commands']==records and doc['cfe_sha256']==hashlib.sha256(raw).hexdigest()
            and not any(doc[k] for k in ('control_enabled','field_elf_proven','qualification_granted')),
            'FIELD_CFE_IDENTITY')
    return actions(raw,records)
