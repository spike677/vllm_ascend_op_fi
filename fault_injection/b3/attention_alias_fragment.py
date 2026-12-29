"""C11 natural allocation/view fragment; no fault or binding authorization."""
from .attention_output_path import region
from .contract_dataflow import tensor_key
from .environment import fingerprint
from .foundation_binding import require

EMPTY='aten::empty.memory_format(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor'
VIEW='aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)'


def natural_base(events, writer, module_output):
    require(writer['boundary']=='writer' and writer['frame']==module_output['frame']
        and writer['site']==module_output['site'] and writer['sequence']<module_output['sequence'],
        'ALIAS_ACTUAL_WRITER_MODULE_JOIN')
    values=writer['inputs']['output']
    require(len(values)==1 and len(module_output['outputs'])==1,'ALIAS_OUTPUT_TENSOR_REQUIRED')
    view=values[0];returned=module_output['outputs'][0]
    require(view['dtype']=='torch.bfloat16' and len(view['shape'])==3 and view['offset']==0
        and returned['shape']==[view['shape'][0],view['shape'][1]*view['shape'][2]]
        and region(view)==region(returned),'ALIAS_NATURAL_FULL_REGION_REQUIRED')
    allocations=[e for e in events[:writer['sequence']] if e['kind']=='operator' and e['frame']==writer['frame']
        and e['schema']==EMPTY and len(e['outputs'])==1 and e['outputs'][0]['storage_id']==view['storage_id']
        and region(e['outputs'][0])==region(view)]
    require(len(allocations)==1,'ALIAS_NATURAL_ALLOCATION_REQUIRED');allocation=allocations[0];base=allocation['outputs'][0]
    require(base['shape']==returned['shape'],'ALIAS_BASE_LAYOUT')
    views=[e for e in events[allocation['sequence']+1:writer['sequence']] if e['kind']=='operator'
        and e['schema']==VIEW and len(e['inputs'].get('self',[]))==1 and len(e['outputs'])==1
        and tensor_key(e['inputs']['self'][0])==tensor_key(base) and tensor_key(e['outputs'][0])==tensor_key(view)]
    require(len(views)==1,'ALIAS_NATURAL_VIEW_REQUIRED')
    for e in events[allocation['sequence']+1:writer['sequence']]:
        if e['kind']!='operator' or e is views[0]:continue
        require(not any(t['storage_id']==base['storage_id'] for values in e['inputs'].values() for t in values),
            'ALIAS_BASE_TOUCHED_BEFORE_WRITER')
    proof=dict(site=writer['site'],frame=writer['frame'],allocation=allocation['sequence'],view=views[0]['sequence'],
        writer=writer['sequence'],module_return=module_output['sequence'],natural_base_view=True,
        fault_private_write_proven=False,base_unchanged_during_fault_proven=False,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
