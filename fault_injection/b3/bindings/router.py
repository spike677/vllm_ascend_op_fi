"""One segmented gate product shared by both reduction orders, before the real selector."""
import torch
from ..quant_squeeze import validate_spans
from ..service_projection import require


def reverse(x, weight, scores, spans, chunks, topk):
    require(x.ndim == weight.ndim == scores.ndim == 2 and x.shape[1] == weight.shape[1]
            and scores.shape == (len(x),len(weight)) and x.shape[1] % chunks == 0
            and 1 <= topk < len(weight) and x.device == weight.device == scores.device
            and all(t.dtype in (torch.bfloat16,torch.float32) for t in (x,weight,scores)),
            'ROUTER_PRODUCT_LAYOUT')
    validate_spans(spans,len(x))
    replacement = scores.clone()
    changed = valid = order_delta = native_delta = raw_topk = 0
    for span in spans:
        for start in range(span.start,span.stop,128):
            sl = slice(start,min(span.stop,start+128))
            original = scores[sl]
            parts = [(a.bfloat16() @ b.bfloat16().T).bfloat16()
                     for a,b in zip(x[sl].chunk(chunks,1),weight.chunk(chunks,1),strict=True)]
            asc = parts[0]
            desc = parts[-1]
            for i in range(1,chunks):
                asc = (asc+parts[i]).bfloat16()
                desc = (desc+parts[-1-i]).bfloat16()
            require(torch.isfinite(desc).all().item() and torch.isfinite(asc).all().item()
                    and torch.isfinite(original).all().item(), 'ROUTER_NONFINITE')
            replacement[sl].copy_(desc)
            order_delta += int((asc!=desc).any(1).sum().item())
            changed += int((original!=replacement[sl]).any(1).sum().item())
            native_delta += int((original!=asc).any(1).sum().item())
            def ids(rows):
                return rows.float().topk(topk,1).indices.sort(1).values
            raw_topk += int((ids(original)!=ids(replacement[sl])).any(1).sum().item())
            valid += len(original)
    return replacement, dict(changed=changed,changed_rows=changed,valid_rows=valid,
                             order_delta=order_delta,native_vs_forward=native_delta,
                             raw_topk_set_delta=raw_topk,k_segments=chunks)


def verify_group(sites,members,spec):
    require(spec.mode == 'reverse_bf16' and len(sites)==len(members)>0
            and all(s['branch']=='router_reduction' and s['role']==spec.role.key
                    and s['site']==sites[0]['site'] and s['replica']==sites[0]['replica']
                    and s['dispatch']==sites[0]['dispatch'] and s['dispatch']['width']%spec.gain==0
                    and s['dispatch']['consumer']=='router._compute_routing'
                    and s['dispatch']['candidates'] for s in sites), 'ROUTER_GROUP')


def linear_site(runner):
    from .adapters import linear_release,points
    from ..service_catalogue import ROUTING
    paths=points(linear_release().native_document,ROUTING)
    require(paths and paths[0].endswith('.experts.routed_experts'),'ROUTER_LAYER')
    site = paths[0].removesuffix('.experts.routed_experts')
    m = runner.model.get_submodule(site)
    require(not getattr(m,'is_sequence_parallel',False) and not getattr(m,'hash',False)
            and m.experts.routed_experts is runner.model.get_submodule(paths[0]), 'ROUTER_PATH')
    return site,m
