"""Time unchanged installed RPC calls; never alter arguments, results or errors."""
import json,sys,time
from pathlib import Path
from dcatpfi_tools import serving_start

record=Path(sys.argv[sys.argv.index('--evidence-root')+1]).parent/'public-rpc-timing.jsonl'
original=serving_start.HTTPExecutor.collective_rpc


def observed(self,method,*,args=(),kwargs=None,timeout=120):
    started=time.monotonic();row=dict(method=method,action=args[0] if args and isinstance(args[0],str) else None,timeout=timeout)
    try:
        result=original(self,method,args=args,kwargs=kwargs,timeout=timeout)
        row['status']='RETURNED';return result
    except BaseException as error:
        row.update(status='FAILED',error_type=type(error).__name__,reason=str(error));raise
    finally:
        row['elapsed_seconds']=time.monotonic()-started
        with record.open('a') as stream:stream.write(json.dumps(row)+'\n')


serving_start.HTTPExecutor.collective_rpc=observed
serving_start.main()
