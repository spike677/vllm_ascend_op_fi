"""Union model and framework graphs without inventing cross-boundary edges."""
import copy
from .composition_v3 import digest


def compose(primary, components):
    result=copy.deepcopy(primary)
    result['component_graphs']=[dict(root=primary['root'],sha256=digest(primary))]
    keyed={'classes':'symbol','calls':'id'}
    sets=('data_flow','unresolved','patch_candidates','unresolved_patches','factory_summaries',
          'cached_callables','mutation_sites')
    for graph in components:
        if graph['image_digest']!=primary['image_digest']:raise ValueError('GRAPH_COMPOSITION_IMAGE_CHANGED')
        result['component_graphs'].append(dict(root=graph['root'],sha256=digest(graph)))
        for path,sha in graph['source_files'].items():
            if result['source_files'].setdefault(path,sha)!=sha:raise ValueError('GRAPH_COMPOSITION_SOURCE_CHANGED:'+path)
        for field,key in keyed.items():
            rows={r[key]:r for r in result.get(field,[])}
            for row in graph.get(field,[]):
                if row[key] in rows and rows[row[key]]!=row:
                    raise ValueError('GRAPH_COMPOSITION_RECORD_CONFLICT:'+row[key])
                rows[row[key]]=row
            result[field]=list(rows.values())
        for field in sets:
            rows={digest(r):r for r in result.get(field,[])}
            rows.update({digest(r):r for r in graph.get(field,[])})
            result[field]=list(rows.values())
    result['cross_component_edges']='NONE_INFERRED_REQUIRE_EXPLICIT_SEMANTIC_JOIN'
    result['runtime_join_required']=True
    result['qualification_granted']=False
    return result
