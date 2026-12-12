"""Log actual operator evidence for a prospective trial. No changes to reads/writes."""
import json


def observe():
    from fault_injection.b3.row26 import ResidualMode
    original=ResidualMode.__torch_dispatch__
    def dispatch(self,func,types,args=(),kwargs=None):
        before=self.calls
        result=original(self,func,types,args,kwargs)
        if self.calls!=before:
            proof=self.source
            r=self.r
            event=dict(rank=r.rank,owner=r.owner,recipe=r.recipe['name'],site=self.site,
                frame=r.sequence,request=list(r.request_ids),source_frame=proof['sequence'],
                source_request=proof['request_ids'],source_site=proof['site'],
                writer=proof['operator'],actual_rows=proof['actual_tokens'],
                source_shape=list(proof['tensor'].shape),residual_shape=list(self.residual.shape),
                dtype=str(self.residual.dtype),reader=str(func._schema),leases=r.native.count())
            with open('/evidence/fia-reader-%d.jsonl'%r.rank,'a') as fp:
                fp.write(json.dumps(event)+'\n')
        return result
    ResidualMode.__torch_dispatch__=dispatch
