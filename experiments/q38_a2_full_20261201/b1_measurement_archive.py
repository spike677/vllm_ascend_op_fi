"""Archive bulky control traces without changing any measured numeric record."""
import hashlib,json
from pathlib import Path

class ArchivedMeasurement:
    def __init__(self,session,root):
        self.session=session;self.root=Path(root);self.sequence=0
    def save(self,value):
        directory=self.root/'measurement-control';directory.mkdir(exist_ok=True)
        self.sequence+=1
        path=directory/f'{self.sequence:04d}.json'
        raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
        with path.open('xb') as stream:stream.write(raw)
        return dict(kind='ARCHIVED_ORIGINAL_CONTROL_TRACE',path=path.relative_to(self.root).as_posix(),
                    bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    def command(self,*args,**kwargs):
        from dcatpfi_effect.host import MeasurementFailure
        try:result=self.session.command(*args,**kwargs)
        except MeasurementFailure as error:
            reference=self.save(error.report)
            view={k:v for k,v in error.report.items() if k not in ('calls','phases','workers','product_status','product_capabilities','replies')}
            view['control_evidence']=reference
            raise MeasurementFailure(view) from error
        if 'control_evidence' not in result:return result
        # The record and summary are the same objects, not recomputed/rounded.
        return dict(result,control_evidence=self.save(result['control_evidence']))
