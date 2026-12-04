"""Python compatibility layer for the documented C++ front parser, not dcat itself."""
import re
from .records import section,unsection,Refusal
ACTIONS={'list','show','inject','query','clean'}

def selected_cfe(path, target, mechanism):
    """Read the invoked section strictly; preserve unrelated legacy duplicates."""
    import configparser
    import sys
    from pathlib import Path
    blocks=[];current=None
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines(keepends=True):
        header=configparser.ConfigParser.SECTCRE.match(line.strip())
        if header:
            current=dict(name=header.group('header').strip(), lines=[line])
            blocks.append(current)
        elif current is not None:
            current['lines'].append(line)
    selected=[b for b in blocks if b['name']==target]
    if not selected:raise Refusal('CFE_NAME_UNKNOWN: use list --all',4)
    if len(selected)!=1:raise Refusal('CFE_DUPLICATE_TARGET_SECTION:'+target,5)
    counts={}
    for block in blocks:
        counts[block['name']]=counts.get(block['name'],0)+1
        if block['name']!=target:
            for line in block['lines'][1:]:
                field=re.match(r'^\s*mechanism\s*=\s*(.*?)\s*$',line)
                if field and field[1]==mechanism:
                    raise Refusal('CFE_MECHANISM_CONFLICT:'+mechanism,5)
    duplicates={n:c for n,c in counts.items() if c>1}
    if duplicates:
        import hashlib,os
        cache=Path(os.environ.get('XDG_STATE_HOME',str(Path.home()/'.local/state')))/'dcatpfi/cfe-warnings'
        cache.mkdir(parents=True,exist_ok=True,mode=0o700)
        marker=cache/hashlib.sha256(Path(path).read_bytes()).hexdigest()
        try:
            with marker.open('x') as stream:stream.write(str(duplicates))
        except FileExistsError:pass
        else:print('CFE_LEGACY_DUPLICATE_SECTION_IGNORED: '+str(len(duplicates))+' section / '+str(sum(c-1 for c in duplicates.values()))+' duplicate entries; unrelated only (once per CFE SHA)',file=sys.stderr)
    cfg=configparser.ConfigParser(interpolation=None,strict=True);cfg.optionxform=str
    try:cfg.read_string(''.join(selected[0]['lines']))
    except configparser.Error as error:raise Refusal('CFE_TARGET_PARSE_ERROR:'+type(error).__name__,5) from error
    return cfg[cfg.sections()[0]]
def rewrite(text):
    match=re.match(r'^(\s*)(\S+)(\s+)([^\s(]+)',text)
    if not match or match[2].lower() not in ACTIONS:return text
    action=match[2].lower();name=match[4]
    if name.startswith(("'",'"')) or (action=='list' and name in ('fault','capabilities')) or (action=='query' and name=='fault'):return text
    if unsection(name)!=name:return text
    if not re.fullmatch(r'[A-Za-z0-9_.]+',name):return text
    return text[:match.start(4)]+section(name)+text[match.end(4):]

def map_exit(code):return code if code in (0,2,4) else 4 if code==101 else 5

def _run(argv=None):
    import argparse,subprocess,shlex
    p=argparse.ArgumentParser(prog='dcat-compat');p.add_argument('command');p.add_argument('--rewrite-only',action='store_true');p.add_argument('--cfe');p.add_argument('--registry-cli',default='dcatpfi-registry');a=p.parse_args(argv)
    if a.rewrite_only:print(rewrite(a.command));return 0
    text=a.command.strip();m=re.match(r'^(list|show|inject|query|clean)\s+([^\s(]+)(.*)$',text,re.I)
    if not m:raise Refusal('DCAT_SYNTAX_INVALID',2)
    action,name,tail=m[1].lower(),m[2],m[3]
    if action in ('show','inject','clean') and tail.strip():raise Refusal('PARAMETERS_NOT_SUPPORTED_V1',2)
    if action=='query' and tail.strip():raise Refusal('PARAMETERS_NOT_SUPPORTED_V1',2)
    if action=='list' and name in ('fault','capabilities'):
        args=['list']
        if tail.strip():
            opt=re.fullmatch(r'\s*\((all|class)\)\s+values\s+\(([^()]*)\)\s*',tail)
            if not opt:raise Refusal('DCAT_LIST_SYNTAX_INVALID',2)
            if opt[1]=='all' and opt[2] not in ('true','false'):raise Refusal('DCAT_LIST_BOOLEAN_REQUIRED',2)
            args+=['--all'] if opt[1]=='all' and opt[2]=='true' else ['--class',opt[2]] if opt[1]=='class' else []
    elif action=='query' and name=='fault' and not tail.strip():args=['status']
    elif action=='show' and not tail.strip():args=['show',unsection(name)]
    else:
        if action not in ('inject','query','clean') or not a.cfe:raise Refusal('CFE_REQUIRED',5)
        sec=section(unsection(name))
        row=selected_cfe(a.cfe,sec,unsection(sec))
        if row.get('mechanism')!=unsection(sec):raise Refusal('CFE_SECTION_MISMATCH',5)
        if tail.strip():raise Refusal('PARAMETERS_NOT_SUPPORTED_V1',2)
        key={'inject':'+','query':'?','clean':'-'}[action];template=row[key]
        template=re.sub(r'\$([\w]+)\$',lambda x:shlex.quote(row[x[1]]) if x[1] in row else (_ for _ in ()).throw(Refusal('TEMPLATE_REQUIRED_VALUE_MISSING',2)),template)
        template=re.sub(r'#([\w]+)#',lambda x:row.get(x[1],''),template)
        args=shlex.split(template)
        if not args or args.pop(0)!='dcatpfi-registry':raise Refusal('TEMPLATE_EXECUTABLE_REFUSED',5)
        return map_exit(subprocess.run([a.registry_cli,*args]).returncode)
    return map_exit(subprocess.run([a.registry_cli,*args]).returncode)
def main(argv=None):
    try:return _run(argv)
    except Refusal as e:print(str(e));return e.code
    except (OSError,ValueError,KeyError) as e:print(str(e));return 5

if __name__=='__main__':raise SystemExit(main())
