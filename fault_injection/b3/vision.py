"""Spatial grid arithmetic and compatibility observers for patch projections."""
import torch


def quant2(value,divisor=16):
    scale=value.float().abs().amax()/divisor
    safe=torch.where(scale==0,torch.ones_like(scale),scale)
    return (torch.round(value.float()/safe).clamp(-1,1)*scale).to(value.dtype)


def validate(module, handler=None):
    weight = getattr(module, 'weight', None)
    if not isinstance(weight, torch.Tensor) or weight.ndim not in (2,4,5) or module.training:
        raise ValueError('B3_REAL_PATCH_PROJECTION_REQUIRED')
    if handler == 'padding' and weight.ndim == 2:
        raise ValueError('PATCH_DENSE_CONV')


def spatial_geometry(value, kernel, stride=None, padding=0, dilation=1):
    """Return actual grid size, shift and trailing crop for H and W only."""
    def pair(n):
        return (n,n) if isinstance(n,int) else tuple(n)[-2:]
    k = pair(kernel)
    step = pair(stride if stride is not None else kernel)
    dil = pair(dilation)
    pads = (0,0) if isinstance(padding,str) else pair(padding)
    axes = []
    shape = value.shape if isinstance(value,torch.Tensor) else value
    for size,width,s,p,d in zip(shape[-2:],k,step,pads,dil,strict=True):
        effective = 1 + d*(width-1)
        total = effective-1 if padding == 'same' else 2*p
        cells,rem = divmod(size+total-effective,s)
        if cells < 0:
            raise ValueError('PATCH_EMPTY_GRID')
        # Only the unused stride remainder may extend the input. When an
        # edge is already full (e.g. stride 1), shift and trim on that axis.
        shift = min(size-1,max(1,min(effective-1,s-1)))
        axes.append((cells+1,shift,s-1-rem))
    return axes


def asymmetric_patch_padding(value, kernel=None, *, stride=None, padding=0, dilation=1, strength=0):
    if value.ndim not in (4,5):
        raise ValueError('PATCH_DENSE_CONV')
    axes = spatial_geometry(value, value.shape[-2:] if kernel is None else kernel,
                            stride,padding,dilation)
    if strength < 0 or (strength > 1 and strength > max(a[1] for a in axes)):
        raise ValueError('PATCH_PADDING_GEOMETRY')
    (top,left) = [shift if strength <= 1 else min(strength,shift) for _,shift,_ in axes]
    h,w = [size-max(0,n-room) for size,n,(_,_,room) in
           zip(value.shape[-2:],(top,left),axes,strict=True)]
    return torch.nn.functional.pad(value[..., :h, :w],(left,0,top,0))


def _project(runtime, site, module, x):
    """Historical observer, using the same private operands as the service."""
    from .quant_squeeze import Span
    from .service_visual_ops import patch_operands
    from .service_visual_read import PatchCall
    from .quant_trace import prepare, consumed

    handler = runtime.recipe['handler']
    modes = {'compute_precision':('patch_truncate_fp16',10),
             'operand_cast':('patch_truncate_fp16',10),
             'padding':('patch_asymmetric',1),
             'operand_quant':('operand_quant',runtime.recipe.get('bits',4)),
             'input_quant':('patch_input_e4m3fn',3)}
    if handler not in modes:
        raise ValueError('B3_VISUAL_HANDLER_UNKNOWN')
    mode, strength = modes[handler]
    conv = module.weight.ndim != 2
    spans = (Span('projection',0,len(x) if conv else x.shape[-2]),)
    events = []

    class ObservedCall(PatchCall):
        def project(self, base, inputs, weight, bias=None, **options):
            def invoke(*actual, **kwargs):
                if getattr(runtime,'acceptance_trace',None) is not None:
                    original = (inputs,weight,bias)
                    reference = patch_operands(*(v.detach().cpu() if v is not None else None for v in original),
                                               mode=mode,strength=strength,spans=spans,**kwargs)
                    regions = [(name,src,dst,oracle)
                               for name,src,dst,oracle in zip(('input','weight','bias'),original,actual,reference[:3])
                               if src is not dst]
                    events.extend(prepare(runtime,site,regions))
                return base(*actual,**kwargs)
            return super().project(invoke,inputs,weight,bias,**options)

    call = ObservedCall(module,spans,mode,strength,convolution=conv,measure=False)
    result = call.execute(x)
    if events:
        consumed(runtime,events,'aten::convolution' if conv else 'aten::linear')
    index = runtime.indices[site]
    runtime.counts[index,0].add_(1)
    runtime.pending[result.untyped_storage().data_ptr()] = (index,result)
    return result


def install(runtime):
    sites = {}
    for name,pairs in runtime.target_cache.items():
        if runtime.catalogue[name]['recipe']['kind']=='vision':
            sites.update(pairs)
    for site,module in sites.items():
        validate(module)
        original = module.forward

        def forward(*args,_site=site,_module=module,_original=original,**kwargs):
            if runtime.owner is None or runtime.recipe['kind']!='vision' or _site not in runtime.indices:
                return _original(*args,**kwargs)
            x = args[0] if args else kwargs.get('x',kwargs.get('input'))
            try:
                if len(args)+len(kwargs)!=1 or not isinstance(x,torch.Tensor):
                    raise ValueError('PATCH_ARGUMENT')
                return _project(runtime,_site,_module,x)
            except (TypeError,ValueError,AttributeError) as exc:
                runtime.failure = runtime.failure or str(exc)
                runtime.counts[runtime.indices[_site],2].add_(1)
                return _original(*args,**kwargs)
        runtime._pin(module,'forward',forward,permanent=True)
