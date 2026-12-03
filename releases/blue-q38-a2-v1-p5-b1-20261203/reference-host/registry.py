"""dcat reference front end: direct authenticated bounded query and clean."""
import json,os,sys
from dcatpfi_tools import registry
from dcatpfi_tools.product import invoke,SCHEMA
from dcatpfi_tools.records import resolve,load
from dcatpfi_reference_host.control import LIMIT

def main(argv=None):
    args=registry.parser().parse_args(argv)
    if args.action not in ('status','disable'):return registry.main(argv)
    path=args.socket or os.environ.get('DCAT_SOCKET')
    if not path:return registry.main(argv)
    try:
        # Metadata validates syntax only. The authenticated live host validates
        # the exact active mechanism without a preliminary capabilities/query.
        metadata=load(args.metadata)['mechanisms']
        name=resolve(args.mechanism,metadata)['mechanism'] if args.mechanism else None
        result=invoke(path,args.action,name)
        raw=json.dumps(result,ensure_ascii=False,separators=(',',':'))
        if len(raw.encode())+1>=LIMIT:raise RuntimeError('REFERENCE_CONTROL_BOUND_EXCEEDED')
        print(raw);return result['exit_code']
    except Exception as error:
        code=getattr(error,'code',5)
        print(json.dumps(dict(schema=SCHEMA,exit_code=code,error=str(error)[:2048])));return code

if __name__=='__main__':raise SystemExit(main())
