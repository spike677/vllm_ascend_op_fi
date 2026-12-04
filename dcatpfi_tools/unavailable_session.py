"""Read-only per-item refusal endpoint for a live unsupported deployment."""
from copy import deepcopy


class UnavailableSession:
    active=None
    def __init__(self,item,*,deployment_sha256,mode):
        self.item=deepcopy(item)
        self.candidate=dict(item,mode=mode,product_qualified=False,
            registration_sha256=deployment_sha256,range=None,named_variant=item['mechanism'].split('.',1)[-1])
    def dispatch(self,request,*,principal):
        result=dict(schema='demoncat.product.cli.v1',mechanism=self.item['mechanism'])
        if (principal!=0 or type(request)is not dict or request.get('schema')!=result['schema']
                or set(request)-{'schema','action','mechanism'}
                or request.get('mechanism',self.item['mechanism'])!=self.item['mechanism']):
            return dict(result,exit_code=4,error='PRODUCT_CLI_REQUEST_OR_OPERATOR_INVALID')
        if request.get('action')=='list':return dict(result,exit_code=0,candidates=[deepcopy(self.candidate)])
        return dict(result,exit_code=4,error='MECHANISM_NOT_APPLICABLE',
                    reasons=self.item['reasons'],message=self.item['message'],modified=False)
