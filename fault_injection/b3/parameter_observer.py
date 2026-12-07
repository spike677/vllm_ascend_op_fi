"""Observe existing parameter operands without altering handlers or tensors."""
import inspect
from .contract_dataflow import DataflowIndex, SchemaRule
from .contract_observer import ReadonlyObserver, _ABSENT
from .environment import fingerprint
from .foundation_binding import require
from .module_contracts import RULES
from .quant_contract_join import QMM

PARAMETER_RULES=(*RULES,
    SchemaRule(QMM,'numeric',('x1','x2','scale','pertoken_scale','bias')),
    SchemaRule('aten::t(Tensor(a) self) -> Tensor(a)','alias',('self',)),
    SchemaRule('aten::transpose.int(Tensor(a) self, int dim0, int dim1) -> Tensor(a)','alias',('self',)),
    SchemaRule('aten::addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor','numeric',('mat1','mat2')),
    SchemaRule('aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor','numeric',('input','weight','bias')))


class ParameterObserver(ReadonlyObserver):
    def observe_apply(self,site,module,scheme,fields,permanent_bindings):
        original=scheme.apply;old=vars(scheme).get('apply',_ABSENT)
        declared=inspect.getattr_static(type(scheme),'apply',None)
        owned=any(obj is scheme and name=='apply' and fn is original for obj,name,fn in permanent_bindings)
        plain=inspect.ismethod(original) and original.__self__ is scheme and original.__func__ is declared
        require(owned or plain,'PARAMETER_FOREIGN_APPLY_WRAPPER')
        require(inspect.isfunction(declared),'PARAMETER_APPLY_DECLARATION_REQUIRED')
        signature=inspect.signature(declared)

        def observed(layer,x,*args,**kwargs):
            if not getattr(self.local,'depth',0):return original(layer,x,*args,**kwargs)
            self.local.modules.append(site)
            try:
                try:
                    signature.bind(scheme,layer,x,*args,**kwargs)
                    if layer is not module:raise ValueError('PARAMETER_APPLY_LAYER_MISMATCH')
                    for field in fields:
                        self.append(dict(kind='parameter_source',frame=self.local.frame,site=site,parameter=field,
                            outputs=self.values(getattr(module,field)),request_rows=self.local.scheduled))
                except Exception as error:self.capture_error('PARAMETER_SOURCE:'+str(error))
                return original(layer,x,*args,**kwargs)
            finally:
                if not self.local.modules or self.local.modules.pop()!=site:self.capture_error('PARAMETER_SITE_STACK_CHANGED')
        setattr(scheme,'apply',observed);self.pins.append((scheme,'apply',old,observed))


def review_parameter_pages(pages,required):
    index=DataflowIndex(pages,PARAMETER_RULES);proofs={key:[] for key in required};frames=[]
    for event in index.events:
        if event['kind']=='frame_begin':
            notices=event.get('scheduler_notices',[])
            require(len(notices)==1 and notices[0],'PARAMETER_SCHEDULED_ROWS_REQUIRED')
            frames.append(dict(frame=event['frame'],scheduled=notices[0]))
        if event['kind']!='parameter_source':continue
        key=event['site']+':'+event['parameter'];require(key in proofs,'PARAMETER_UNEXPECTED_SOURCE')
        require(len(event['outputs'])==1 and len(event['outputs'][0]['shape']) in (1,2),'PARAMETER_LAYOUT_UNPROVEN')
        result=index.consumers(event['sequence'],stop_at_first_numeric=True)
        require(result['status']=='OBSERVED','PARAMETER_NUMERIC_READ_UNPROVEN:'+key+':'+str(result['blockers']))
        for read in result['consumers']:
            require(read['consumer']['schema'] in (QMM,
                'aten::mm(Tensor self, Tensor mat2) -> Tensor',
                'aten::addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor',
                'aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor'),
                'PARAMETER_NON_PROJECTION_CONSUMER')
            require(read['consumer']['argument'] in ('x2','scale','mat2','weight'),'PARAMETER_NUMERIC_ARGUMENT_ROLE')
        proofs[key].append(result)
    require(proofs and all(proofs.values()),'PARAMETER_TARGET_COVERAGE')
    return dict(status='OBSERVED',parameters=proofs,frames=frames,frame_sha256=fingerprint(frames),
                injection_allowed=False,qualification_granted=False)
