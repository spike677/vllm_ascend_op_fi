"""Source-tree CLI. Use an independently installed, RECORD-verified product."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def output_path(path, inputs):
    if path is None:
        return
    if path.is_symlink() or path.exists() or not path.parent.is_dir():
        raise ValueError('OUTPUT_MUST_BE_NEW:'+str(path))
    if any(p and path.resolve().is_relative_to(p.resolve()) for p in inputs):
        raise ValueError('OUTPUT_OVERLAPS_INPUT:'+str(path))


def save(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)


def run(args):
    from dcatpfi_tools.service_install import installed_files
    from tools.model_manifest.draft import MODELS, draft, review, manifest
    from tools.model_manifest.metadata import file_bytes
    installed = installed_files()
    site = Path(installed['root'])
    if args.site and args.site.resolve()!=site:
        raise ValueError('INSTALL_ROOT_MISMATCH')
    out = getattr(args,'output',None)
    for path in (out,args.report):
        output_path(path,[args.metadata,site])
    if out and args.report and out.resolve()==args.report.resolve():
        raise ValueError('OUTPUT_COLLISION')
    modules = None
    if args.modules:
        modules = json.loads(file_bytes(args.modules),object_pairs_hook=manifest._unique)
        if not isinstance(modules,dict) or not modules or not all(
                p and isinstance(c,str) and c for p,c in modules.items()):
            raise ValueError('MODULE_TREE')
    if args.action=='draft':
        doc,report = draft(args.metadata,profile=args.profile,modules=modules,
                           references_dir=args.reference or MODELS)
        save(out,manifest.encode(doc))
    else:
        report = review(file_bytes(args.manifest,manifest.MAX_SIZE),expected=args.expected_sha256,
                        modules=modules,folder=args.metadata)
    report['implementation'] = installed['sha256']
    if args.report:
        save(args.report,manifest.encode(report))
    print(json.dumps(report,ensure_ascii=False,sort_keys=True))
    return 0 if report['valid'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--site',type=Path,help='Trusted pip --target installation directory')
    commands = parser.add_subparsers(dest='action',required=True)
    for verb in ('draft','check'):
        cmd = commands.add_parser(verb,allow_abbrev=False)
        cmd.add_argument('--modules',type=Path,help='Optional complete module path to class name JSON')
        cmd.add_argument('--report',type=Path,help='New report file outside the model directory')
        if verb=='draft':
            cmd.add_argument('metadata',type=Path)
            cmd.add_argument('--output',type=Path,required=True)
            cmd.add_argument('--reference',type=Path,help='Narrow ambiguous ABI candidates to one reviewed JSON')
            cmd.add_argument('--profile',help='Profile label, defaults to config.model_type')
        else:
            cmd.add_argument('manifest',type=Path)
            cmd.add_argument('--expected-sha256')
            cmd.add_argument('--metadata',type=Path)
    args = parser.parse_args()
    # Keep the checkout behind site-packages. Do not consult any live service config.
    repo = Path(__file__).resolve().parents[2]
    sys.path[:] = [p for p in sys.path if Path(p).resolve()!=repo] + [str(repo)]
    if args.site:
        if not args.site.is_dir():
            raise ValueError('INSTALL_DIRECTORY')
        sys.path.insert(0,str(args.site.resolve(strict=True)))
    for k in tuple(os.environ):
        if k.startswith('DCAT_'):
            del os.environ[k]
    with TemporaryDirectory() as home:
        os.environ.update(HOME=home,USERPROFILE=home,TORCH_DEVICE_BACKEND_AUTOLOAD='0')
        return run(args)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ImportError,ValueError,OSError,KeyError,TypeError,RuntimeError,RecursionError) as exc:
        print(json.dumps(dict(valid=False,errors=[str(exc)],qualification_granted=False),
                         ensure_ascii=False),file=sys.stderr)
        sys.exit(2)
