"""Verify real installed registry parsing without RPC, model, or devices."""
import contextlib,io,json,pathlib,sys
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from m_inject_review import registry_arguments
from dcatpfi_tools import b3_registry

def run():
    rows=[]
    name='norm.output_gain'
    for verb in ('list','show','inject','query','clean'):
        selected=None if verb=='list' else name
        with patch.object(b3_registry,'cli_main',return_value=0) as routed:
            assert b3_registry.main(registry_arguments(verb,selected))==0
            assert routed.call_args.args==([verb]+([name] if selected else []),)
        rows.append(dict(verb=verb,registry=registry_arguments(verb,selected),status='PASSED'))
    for args in (['inject',name],['clean',name],['enable']):
        with contextlib.redirect_stderr(io.StringIO()),patch.object(b3_registry,'cli_main') as routed:
            try:b3_registry.main(args)
            except SystemExit as error:assert error.code==2
            else:raise AssertionError('Invalid CLI accepted')
            routed.assert_not_called()
        rows.append(dict(invalid_arguments=args,exit_code=2,status='PASSED'))
    with contextlib.redirect_stdout(io.StringIO()),patch.object(b3_registry,'cli_main') as routed:
        assert b3_registry.main(['enable','unknown.name'])==4;routed.assert_not_called()
    rows.append(dict(invalid_arguments=['enable','unknown.name'],exit_code=4,status='PASSED'))
    path=str(pathlib.Path(b3_registry.__file__).resolve())
    assert '/site-packages/' in path or '/dist-packages/' in path,path
    return dict(status='PASSED',cases=rows,installed_registry=path,worker_contacted=False,npu_verified=False,qualification_granted=False)

if __name__=='__main__':
    result=run();pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],cases=len(result['cases']))))
