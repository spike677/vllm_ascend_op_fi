"""Read-only presentation; raw operation results are reserved before execution."""
import hashlib,json,os,tempfile,time,threading
from pathlib import Path


def state_of(value):
    body=value.get('result') or value.get('recovery') or value
    return body if isinstance(body,dict) else {}


def _summary(action,value):
    s=state_of(value); code=value.get('exit_code',0); name=value.get('mechanism') or s.get('mechanism') or '当前部署'
    if 'sessions' in value:
        lines=['状态未知：'+r['mechanism']+' '+str(r.get('reason')) for r in value['sessions'] if r['state']=='UNKNOWN']
        lines += ['活动：'+r['mechanism']+' owner='+str(r.get('owner'))+' 代际='+str(r.get('generation','未知')) for r in value['sessions'] if r['state']=='ACTIVE']
        if not lines:lines=['无活动会话（所有会话均已确认未开启）']
        return lines
    if code:
        return ['拒绝/失败：'+str(value.get('error','UNKNOWN_ERROR'))[:180], '下一步：保留原件；恢复未证实时停止新流量，核对状态后按标准 clean。']
    if action=='list':
        session=value.get('session') or {}; rows=[r for g in value.get('groups',{}).values() for r in g]
        ok=sum(r.get('applicability')=='AVAILABLE' for r in rows)
        profiles=sorted({r.get('profile','未知') for r in session.get('candidates',[])})
        return ['部署：'+str(session.get('session_name','未连接'))+' profile='+','.join(profiles),f'可用 {ok} / 受限 {len(rows)-ok}']+[r['mechanism']+' '+r.get('applicability','UNKNOWN') for r in rows]
    if action=='show':
        record=value.get('registration') or {};session=value.get('session') or {}
        return ['机制：'+str(name),'本部署：'+str(record.get('implementation_status','无记录'))+' / '+str(value.get('applicability','UNKNOWN')),
                '模式：'+str(session.get('mode','未知'))+'；范围：'+json.dumps(record.get('range',record.get('validated_range',{})),ensure_ascii=False,separators=(',',':'))]
    if action=='enable':
        return ['已开启，等待符合条件的请求' if s.get('enabled') is True else '开启结果待核对', '机制：'+str(name), '调用计数：尚未观测；不按 0 次命中解释。']
    if action=='disable':
        proof=s.get('recovery') or {};audit=value.get('audit') or {};ranks=audit.get('ranks',[])
        zero=len(ranks)==2 and {r.get('rank') for r in ranks}=={0,1} and all(r.get(k)==0 for r in ranks for k in ('leases','owners','bindings','wrappers'))
        bytes_ok=proof.get('bytes_restored') is True; canary=proof.get('canary_exact') is True
        restored=proof.get('restored') is True and proof.get('resources_zero') is True and bytes_ok and canary and zero and not s.get('recovery_required')
        return ['字节已恢复；金丝雀一致；两 rank 资源为 0；可以继续服务' if restored else '恢复未证实；请核对原件，停止新流量', '机制：'+str(name),
                '证明：字节='+str(bytes_ok)+' 金丝雀='+str(canary)+' 资源='+str(zero)]
    lines=[]
    bad=s.get('anomalous_ranks') or [];failure=s.get('first_failure')
    if bad:lines.append('异常/未观测 rank：'+json.dumps(bad,ensure_ascii=False,separators=(',',':'))[:250])
    if failure:lines.append('首个拒绝/失败：'+str(failure)[:180])
    lines.append('机制：'+str(name)+'；'+('已开启' if s.get('enabled') else '未开启'))
    counts=(value.get('presentation') or {}).get('request_counts')
    lines.append('请求来源（本次开启周期，宿主已完成）：'+('业务='+str(counts['business'])+' 测量='+str(counts['measurement'])+' 金丝雀='+str(counts['canary']) if counts else '未知，历史原件无来源字段'))
    total=s.get('counts') or {}
    c=total.get('known_rank_total') or {}
    lines.append('调用次数（跨 rank 合计，非请求数）：'+('已施加='+str(c.get('applied'))+' 数值改变='+str(c.get('changed'))+' 失败='+str(c.get('failed')) if total.get('complete') else 'UNKNOWN，rank 尚未全部观测'))
    return lines


def summary(action,value):
    lines=_summary(action,value)
    candidates=(value.get('session') or {}).get('candidates',[]) if isinstance(value.get('session'),dict) else []
    environments=[r.get('environment_admission') for r in candidates]
    environments += [state_of(value).get('environment_admission')]
    warnings=[]
    for env in environments:
        if isinstance(env,dict) and env.get('environment_status')=='UNVERIFIED_ENVIRONMENT':
            msg='未验证环境：'+json.dumps(env.get('environment_differences',{}),ensure_ascii=False,separators=(',',':'))[:250]
            if msg not in warnings:warnings.append(msg)
    return warnings[:1]+lines


class Presentation:
    def __init__(self,action,*,as_json=False,directory=None):
        self.action=action;self.as_json=as_json;self.stop=threading.Event();self.thread=None;self.started=time.time();self.log_path=None
        root=Path(directory) if directory else Path(os.environ.get('XDG_STATE_HOME',str(Path.home()/'.local/state')))/'dcatpfi/operations'
        root.mkdir(parents=True,exist_ok=True,mode=0o700)
        if root.is_symlink():raise ValueError('OPERATION_EVIDENCE_SYMLINK_REFUSED')
        fd,name=tempfile.mkstemp(prefix=time.strftime('%Y%m%d-%H%M%S-')+action+'-',suffix='.json',dir=root)
        self.path=Path(name).resolve();self.stream=os.fdopen(fd,'w',encoding='utf8');self.finished=False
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
                            seen.add(key);print('阶段：'+str(r.get('stage')),file=sys.stderr,flush=True)
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
    def emit(self,value):
        if self.finished:raise ValueError('ONE_OPERATION_ONE_RESULT_REQUIRED')
        self.stop.set()
        if self.thread:self.thread.join(6)
        raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n';self.stream.write(raw);self.stream.flush();os.fsync(self.stream.fileno());self.stream.close();self.finished=True
        if self.as_json:print(raw,end='')
        else:
            for line in summary(self.action,value):print(line)
            print('JSON_FILE='+str(self.path))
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
