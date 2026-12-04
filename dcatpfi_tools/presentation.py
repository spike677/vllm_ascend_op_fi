"""Read-only presentation; raw operation results are reserved before execution."""
import hashlib,json,os,tempfile,time,threading
from pathlib import Path


def state_of(value):
    body=value.get('result') or value.get('recovery') or value
    return body if isinstance(body,dict) else {}


def summary(action,value,*,seconds=None,context=None,marker=None):
    from .display_renderer import render
    action={'enable':'inject','disable':'clean','status':'query'}.get(action,action)
    ctx=dict(context or {})
    display=value.get('presentation') or {}
    for key in ('enabled_elapsed_seconds','elapsed_basis'):
        if key in display:ctx[key]=display[key]
    return render(action,value,seconds=seconds,context=ctx,marker=marker).splitlines()


class Presentation:
    def __init__(self,action,*,as_json=False,directory=None):
        self.action=action;self.as_json=as_json;self.stop=threading.Event();self.thread=None;self.started=time.time();self.log_path=None
        root=Path(directory) if directory else Path(os.environ.get('XDG_STATE_HOME',str(Path.home()/'.local/state')))/'dcatpfi/operations'
        root.mkdir(parents=True,exist_ok=True,mode=0o700)
        if root.is_symlink():raise ValueError('OPERATION_EVIDENCE_SYMLINK_REFUSED')
        fd,name=tempfile.mkstemp(prefix=time.strftime('%Y%m%d-%H%M%S-')+action+'-',suffix='.json',dir=root)
        self.path=Path(name).resolve();self.stream=os.fdopen(fd,'w',encoding='utf8');self.finished=False;self.context={}
    def progress(self):
        if self.as_json:return
        import sys
        print({'enable':'开启中','disable':'清除中','list':'查询能力中'}.get(self.action,'查询中')+'，已等待 0 秒',file=sys.stderr,flush=True)
        def run():
            seen=set()
            while not self.stop.wait(5):
                label={'enable':'开启中','disable':'清除中','list':'查询能力中'}.get(self.action,'查询中')
                print(label+'，已等待 '+str(int(time.time()-self.started))+' 秒',file=sys.stderr,flush=True)
                if self.log_path and self.log_path.is_file():
                    # Bounded tail; phase display is evidence, never a new RPC.
                    with self.log_path.open('rb') as f:f.seek(max(0,self.log_path.stat().st_size-32768));tail=f.read()
                    for line in tail.splitlines():
                        try:r=json.loads(line)
                        except ValueError:continue
                        key=(r.get('time'),r.get('stage'),r.get('mechanism'))
                        if r.get('time',0)>=self.started and key not in seen and r.get('mechanism')==getattr(self,'mechanism',None):
                            seen.add(key)  # Detailed internal stages remain in the log.
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
    def emit(self,value):
        if self.finished:raise ValueError('ONE_OPERATION_ONE_RESULT_REQUIRED')
        self.stop.set()
        if self.thread:self.thread.join(6)
        raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n';self.stream.write(raw);self.stream.flush();os.fsync(self.stream.fileno());self.stream.close();self.finished=True
        if self.as_json:print(raw,end='')
        else:
            import sys
            context=dict(self.context,mechanism=getattr(self,'mechanism',None),output_mode='terminal' if sys.stdout.isatty() else 'script')
            for line in summary(self.action,value,seconds=time.time()-self.started,context=context,marker=str(self.path)):print(line)
        return self.path


def read_saved_output(text):
    """r3 kit contract: final stdout line, never scrape a human summary."""
    lines=text.strip().splitlines()
    if not lines or not lines[-1].startswith('JSON_FILE='):raise ValueError('R3_JSON_FILE_MARKER_REQUIRED')
    path=Path(lines[-1][10:])
    if not path.is_absolute() or path.is_symlink():raise ValueError('R3_JSON_PATH_INVALID')
    return json.loads(path.read_bytes())


def frontend_failure(command,error,code):
    action={'inject':'enable','query':'status','clean':'disable'}.get(command.split()[0] if command else '', 'show')
    try:
        p=Presentation(action);p.emit(dict(exit_code=code,error=str(error),command=command))
    except (OSError,ValueError) as save_error:
        print('操作未执行/拒绝：'+str(error)+'；原件保存失败：'+str(save_error));return 5
    return code
