"""Blue simulated legacy entry: parser reuse and Yellow's fixed refusal text."""
import sys
from . import dcat_compat
from .records import Refusal


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    if len(args)!=2:
        print('DCAT_SINGLE_COMMAND_ARGUMENT_REQUIRED');return 2
    cfe,command=args
    try:return dcat_compat._run([command,'--cfe',cfe])
    except Refusal as error:
        message=str(error)
        if message.startswith('CFE_NAME_UNKNOWN:'):message='dcat: command template mismatch'
        elif message=='PARAMETERS_NOT_SUPPORTED_V1':message='dcat: unsupported parameter'
        from .presentation import frontend_failure
        return frontend_failure(command,message,error.code)
    except (OSError,ValueError,KeyError) as error:
        from .presentation import frontend_failure
        return frontend_failure(command,error,5)

if __name__=='__main__':raise SystemExit(main())
