"""Run from a standalone dev44 fixture. Only the coordinator and workers are simulated."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
if not sys.flags.isolated or 'PYTHONPATH' in os.environ or not (BASE/'installed').is_dir():
    raise RuntimeError('CLEAN_INSTALL_REQUIRED')
sys.path.insert(0, str(BASE))
import installed_tp8_21 as fixture
sys.path.insert(0, str(HERE))
from dcatpfi_tools import service_transition_evidence
from fault_injection.b3 import (service_dispatch_ops, service_moe_call, service_prepared_text,
                                 service_catalogue)
import replica_cycle
import replica_routes
import test_replica_cycle as cases
from test_replica_cycle import sample, remote_case, Q, V


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def denied(args, reason):
    try:
        replica_cycle.cycle(*args, outcome='applied')
    except ValueError as e:
        require(str(e)==reason, 'UNEXPECTED_REJECTION')
        return reason
    raise RuntimeError('ACCEPTED_INCOMPLETE_TRACE')


def replay(row, tp):
    """Project observed counts onto a complete fixture. No device receipt is synthesized."""
    observed=row['waiting']['observed']
    require(len(observed)==2 and all(o['idle'] and o['paused'] for o in observed)
            and observed[1]['counts']==[0,1] and observed[1]['requests']==1,'WAITING_FIXTURE')
    args=sample(tp)
    for engine in args[3]['drained']:
        o=observed[engine['engine']]
        engine.update(waiting=o['counts'][1],running=o['counts'][0],requests=o['requests'],
                      has_work=not o['idle'],paused=o['paused'])
    count_check=denied(args,'DRAIN_INCOMPLETE')
    for engine in args[3]['drained']:
        engine['requests']=0
    only_waiting=denied(args,'DRAIN_INCOMPLETE')
    single=row['single_resume']
    require(single['observed']==[False,True] and single['reduction_not_completed'],'RESUME_FIXTURE')
    args=sample(tp)
    for engine in args[3]['resume']:
        engine.update(paused=single['observed'][engine['engine']],peer_completed=False)
    return dict(observed_counts=observed[1]['counts'],drain=count_check,
                waiting_alone=only_waiting,asymmetric_resume=denied(args,'PARTIAL_RESUME'),
                extra_resume_exchanges=row['extra_resume_without_pause']['exchanges'],
                consensus_at=row['asymmetric']['consensus_at'],
                finished_at=row['asymmetric']['finished_at'])


def main():
    wheel,=BASE.glob('*.whl')
    require(digest(wheel)==json.loads((BASE/'cpu-dp2-dev44.json').read_bytes())['wheel'],'WHEEL')
    sources={}
    with ZipFile(wheel) as dist:
        for module in (service_transition_evidence,service_dispatch_ops,service_moe_call,
                       service_prepared_text,service_catalogue):
            path=Path(module.__file__).resolve()
            member=path.relative_to(fixture.INSTALL.resolve()).as_posix()
            require(path.read_bytes()==dist.read(member),'INSTALLED_SOURCE')
            sources[member]=digest(path)
    for module in (replica_cycle,replica_routes,cases):
        require(Path(module.__file__).resolve().parent==HERE,'WRONG_FIXTURE')
    for path in (Path(__file__),HERE/'two-engines.json',HERE/'test_replica_cycle.py',
                 HERE/'replica_cycle.py',HERE/'replica_routes.py',BASE/'test_replica_routes.py',
                 BASE/'collective_routes.py',BASE/'installed_tp8_21.py'):
        sources[path.name]=digest(path)
    tests=unittest.defaultTestLoader.loadTestsFromModule(cases)
    result=unittest.TextTestRunner().run(tests)
    require(result.wasSuccessful() and not result.skipped,'REGRESSION')
    raw=json.loads((HERE/'two-engines.json').read_bytes())
    stacks={k:replay(raw[k],Q if k.startswith('q') else V) for k in ('q2','q3','v2','v3')}
    fixtures={}
    for name,tp in (('q4',Q),('v41',V)):
        actions=[replica_cycle.cycle(*sample(tp,action,state),outcome=state)
                 for action,state in (('enable','applied'),('enable','no_write'),
                                      ('enable','rolled_back'),('disable','applied'))]
        fixtures[name]=dict(tp=tp,traces=actions,valid_only=remote_case(tp),
                            including_dummy=remote_case(tp,True))
    out=dict(wheel=digest(wheel),sources=sources,tests=result.testsRun,stacks=stacks,
             fixtures=fixtures,actual_scheduler=False,real_model=False,devices_used=False,
             control_started=False,resume_allowed=False,qualification_granted=False)
    (HERE/'cycle.json').write_bytes((json.dumps(out,sort_keys=True,indent=2)+'\n').encode())
    print('Isolated review',result.testsRun,'tests;',len(stacks),'archived CPU scheduler fixtures')


if __name__=='__main__':
    main()
