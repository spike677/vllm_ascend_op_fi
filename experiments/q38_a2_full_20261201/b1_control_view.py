"""Deployment CLI projection. Full responses remain in the original journal."""
import hashlib,json

DETAIL_ARRAYS=frozenset(('sites','events','region_events','readers','reader_observations'))
DETAIL_OBJECTS=frozenset(('norm_variance_effect',))

def cli_view(response,original):
    def visit(value,pointer):
        if isinstance(value,dict):
            result={}
            for key,item in value.items():
                child=pointer+'/'+key.replace('~','~0').replace('/','~1')
                if ((key in DETAIL_ARRAYS and isinstance(item,list)) or
                        (key in DETAIL_OBJECTS and isinstance(item,dict))) and item:
                    raw=json.dumps(item,ensure_ascii=False,separators=(',',':')).encode()
                    result[key]=dict(view='REFERENCED_ORIGINAL_DETAIL',kind=type(item).__name__,count=len(item),
                        json_pointer=child,sha256=hashlib.sha256(raw).hexdigest())
                else:result[key]=visit(item,child)
            return result
        if isinstance(value,list):return [visit(item,pointer+'/'+str(i)) for i,item in enumerate(value)]
        return value
    result=visit(response,'/response')
    result['evidence_view']=dict(kind='CLI_COUNTS_AND_STATE_WITH_ORIGINAL_REFERENCES',original=original)
    return result
