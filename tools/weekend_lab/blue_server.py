"""Dedicated loopback lab only. Runs outside the installed wheel."""
import os,sys
from dcatpfi_tools import b3_serve

def main():
    import uvloop
    if len(sys.argv)<2 or sys.argv[1] not in ('--blue-state-trial','--blue-glm-sampling','--blue-force-trial','--blue-holdout'):raise SystemExit('explicit lab mode required')
    mode=sys.argv[1]
    del sys.argv[1]
    server,setup,parser,kind,validate,protocol=b3_serve.api_components()
    setup()
    args=parser(kind(description='Blue isolated experiment')).parse_args()
    assert args.host=='127.0.0.1' and not args.enable_prefix_caching and args.tensor_parallel_size==2
    os.environ['BLUE_LAB_MODE']=mode
    args.worker_extension_cls='blue_worker.BlueExtension'
    validate(args)
    b3_serve.install(server,error_protocol=protocol,prefix_caching=False)
    uvloop.run(server.run_server(args))
if __name__=='__main__':main()
