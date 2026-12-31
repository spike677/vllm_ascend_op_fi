"""Pure actual convolution operand/geometry and numeric-consumer joins."""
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
            from .vision import spatial_geometry
            x,w=one(begin['inputs'],'input'),one(begin['inputs'],'weight')
            xs,ws=x['shape'],w['shape']
            rank=len(ws)-2
            require(rank in (2,3) and len(xs)==len(ws) and min(xs+ws)>0,'VISION_PATCH_LAYOUT')
            # Earlier non-overlapping patch records carried no module options.
            options=dict(begin.get('options',dict(stride=ws[2:],padding=[0]*rank,
                                                  dilation=[1]*rank,groups=1)))
            if call['schema']==CONVOLUTION:
                options.update(transposed=False,output_padding=[0]*rank)
            require(call.get('actual_options_complete') is True and call['actual_options']==options,
                    'VISION_REAL_OPTIONS')
            s,p,d,g=(options[k] for k in ('stride','padding','dilation','groups'))
            require(all(len(v)==rank for v in (s,p,d)) and min(s+d)>0 and min(p)>=0
                    and g>0 and xs[1]==ws[1]*g and ws[0]%g==0,'VISION_PATCH_GROUPS')
            grid=[(a+2*b-e*(k-1)-1)//c+1 for a,k,b,c,e in zip(xs[2:],ws[2:],p,s,d)]
            require(min(grid)>0,'VISION_PATCH_GRID')
            for name in ('input','weight','bias'):
                original=begin['inputs'].get(name,[]);actual=call['inputs'].get(name,[])
                require(len(original)==len(actual)<=1,'VISION_OPERAND_STRUCTURE')
                if not original:continue
                a,b=original[0],actual[0]
                changed=handler in ('compute_precision','operand_cast','operand_quant') or name=='input' and handler in ('padding','input_quant')
                if not changed:same(a,b,'VISION_ORIGINAL_OPERAND:'+name);continue
                expected=list(a['shape'])
                if handler=='padding':
                    axes=spatial_geometry(xs,ws[2:],s,p,d)
                    expected[-2:]=[a+min(shift,room) for a,(_,shift,room) in zip(xs[-2:],axes)]
                require(b['shape']==expected and b['dtype']==('torch.float16' if handler in ('compute_precision','operand_cast') else a['dtype'])
                    and b['storage_id']!=a['storage_id'],'VISION_PRIVATE_OPERAND:'+name)
            require(len(call['outputs'])==len(event['outputs'])==1,'VISION_RETURN_STRUCTURE')
            expected=[xs[0],ws[0],*grid]
            require(call['outputs'][0]['shape']==event['outputs'][0]['shape']==expected and
                event['outputs'][0]['dtype']==x['dtype'],'VISION_RETURN_GEOMETRY')
            if handler not in ('compute_precision','operand_cast','output_gain'):
                same(call['outputs'][0],event['outputs'][0],'VISION_RETURN_IDENTITY')
            read=index.consumers(event['sequence'],stop_at_first_numeric=True)
            require(read['status']=='OBSERVED','VISION_NUMERIC_READ_UNPROVEN:'+str(read['blockers']))
            proofs.append(dict(site=event['site'],frame=event['frame'],input=begin,conv=call,output=event,read=read))
    require(not opened and {x['site'] for x in proofs}==set(sites),'VISION_TARGET_COVERAGE')
    return dict(status='OBSERVED',calls=proofs,sha256=fingerprint(proofs),qualification_granted=False)
