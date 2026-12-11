"""Live role discovery through one binder; recipe mathematics stay separate."""

def native_projection_width(module,layer):
    norm=getattr(layer,'input_layernorm',None);weight=getattr(norm,'weight',None)
    width=getattr(module,'input_size_per_partition',None)
    if weight is None or weight.ndim!=1 or type(width) is not int or width<1:
        raise ValueError('B3_NATIVE_INPUT_LOCAL_WIDTH_UNPROVEN')
    source_width=weight.numel()
    return dict(legal=width==source_width,input_width=width,residual_width=source_width)


class SemanticTargets:
    """Resolve roles from live decoder objects; never encode layer numbers.

    Common decoder attributes cover ordinary dense and MLA model layouts.
    KV backend/layout support remains a separate provider admission check.
    Resolution alone never grants a new model's implementation qualification.
    """
    def __init__(self, model, modules=None, runner=None, *, candidates=None, facts=None, profiles=None, registry=None):
        self.model = model
        self.runner = runner
        self.modules = modules if modules is not None else dict(model.named_modules())
        self.names = {id(module): name for name, module in self.modules.items()}
        self.exclusions = {}
        language = getattr(model, 'language_model', model)
        decoder = getattr(language, 'model', language)
        self.layers = list(getattr(decoder, 'layers', []))
        if not self.layers:
            raise ValueError('B3_DECODER_ADAPTER_REQUIRED')
        from .role_binding import RoleBinder
        self.binding=RoleBinder(self,candidates=candidates,facts=facts,profiles=profiles,registry=registry)
        self.binding_reports=self.binding.reports

    def named(self, modules):
        result, seen = [], set()
        for module in modules:
            if module is None or id(module) not in self.names:
                raise ValueError('B3_SEMANTIC_ROLE_UNRESOLVED')
            if id(module) not in seen:
                result.append((self.names[id(module)], module))
                seen.add(id(module))
        return result

    def resolve(self, role):
        return self.binding.resolve(role)
