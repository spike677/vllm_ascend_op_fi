"""Pure actual Conv3d operand/geometry and numeric-consumer joins."""
from .contract_dataflow import DataflowIndex,SchemaRule,tensor_key
from .foundation_binding import require
from .module_contracts import RULES
from .quant_contract_join import one,same
from .vision_contract_observer import SCHEMAS,CONVOLUTION
from .environment import fingerprint

def rules():
    return (*RULES,
        SchemaRule('aten::reshape(Tensor(a) self, SymInt[] shape) -> Tensor(a)','alias',('self',)),
        SchemaRule('aten::transpose.int(Tensor(a) self, int dim0, int dim1) -> Tensor(a)','alias',('self',)),
        SchemaRule('aten::permute(Tensor(a) self, int[] dims) -> Tensor(a)','alias',('self',)))

def review_pages(pages,sites,*,handler=None):
    require(handler in (None,'padding','compute_precision','operand_cast','input_quant','operand_quant','output_gain'),
        'VISION_HANDLER_UNREVIEWED')
    index=DataflowIndex(pages,rules());opened={};proofs=[]
    for event in index.events:
        if event['kind']=='vision_begin':
            require(event['site'] not in opened,'VISION_NESTED_TARGET_UNREVIEWED');opened[event['site']]=event
        elif event['kind']=='module_output' and event.get('boundary')=='vision':
            begin=opened.pop(event['site'],None)
            require(begin is not None and begin['frame']==event['frame'],'VISION_BOUNDARY_JOIN')
            require(begin['rows']['status']=='OBSERVED' and begin['rows']==event['rows'],'VISION_REQUEST_ROWS')
            calls=[e for e in index.events[begin['sequence']+1:event['sequence']] if e['kind']=='operator'
                and e['schema'] in SCHEMAS and e.get('module_stack',[])[-1:]==[event['site']]]
            require(len(calls)==1,'VISION_ONE_REAL_CONV_REQUIRED');call=calls[0]
            options=dict(stride=[2,16,16],padding=[0,0,0],dilation=[1,1,1],groups=1)
            if call['schema']==CONVOLUTION:options.update(transposed=False,output_padding=[0,0,0])
            require(call.get('actual_options_complete') is True and call['actual_options']==options,'VISION_REAL_OPTIONS')
            x,w=one(begin['inputs'],'input'),one(begin['inputs'],'weight')
            require(len(x['shape'])==5 and x['shape'][0]>0 and x['shape'][1:]==[3,2,16,16] and
                len(w['shape'])==5 and w['shape'][1:]==[3,2,16,16],'VISION_PATCH_LAYOUT')
            for name in ('input','weight','bias'):
                original=begin['inputs'].get(name,[]);actual=call['inputs'].get(name,[])
                require(len(original)==len(actual)<=1,'VISION_OPERAND_STRUCTURE')
                if not original:continue
                a,b=original[0],actual[0]
                changed=handler in ('compute_precision','operand_cast') or name=='input' and handler in ('padding','input_quant','operand_quant') or name=='weight' and handler=='operand_quant'
                if not changed:same(a,b,'VISION_ORIGINAL_OPERAND:'+name);continue
                expected=list(a['shape'])
                if handler=='padding':expected[-2:]=[31,31]
                require(b['shape']==expected and b['dtype']==('torch.float16' if handler in ('compute_precision','operand_cast') else a['dtype'])
                    and b['storage_id']!=a['storage_id'],'VISION_PRIVATE_OPERAND:'+name)
            require(len(call['outputs'])==len(event['outputs'])==1,'VISION_RETURN_STRUCTURE')
            expected=[x['shape'][0],w['shape'][0],1,1,1]
            require(call['outputs'][0]['shape']==event['outputs'][0]['shape']==expected and
                event['outputs'][0]['dtype']==x['dtype'],'VISION_RETURN_GEOMETRY')
            if handler not in ('compute_precision','operand_cast','output_gain'):
                same(call['outputs'][0],event['outputs'][0],'VISION_RETURN_IDENTITY')
            read=index.consumers(event['sequence'],stop_at_first_numeric=True)
            require(read['status']=='OBSERVED','VISION_NUMERIC_READ_UNPROVEN:'+str(read['blockers']))
            proofs.append(dict(site=event['site'],frame=event['frame'],input=begin,conv=call,output=event,read=read))
    require(not opened and {x['site'] for x in proofs}==set(sites),'VISION_TARGET_COVERAGE')
    return dict(status='OBSERVED',calls=proofs,sha256=fingerprint(proofs),qualification_granted=False)
