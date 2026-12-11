"""One live-object binder for structural, reviewed-family and JSON candidates."""
from collections import defaultdict
import inspect
from .model_profile import stored
from .role_profiles import PROFILE_ID, PROFILES, STRUCTURAL_TYPES


def path_value(obj, path):
    for part in path.split('.'):
        if not part:continue
        obj=stored(obj,part)
        if obj is None:break
    return obj


def lineage(obj):
    return {c.__name__ for c in type(obj).__mro__}


def user_candidates(value):
    if value is None:return []
    if type(value) is not dict or set(value)!={'schema','candidates'} or value['schema']!='dcat.role-candidates.v1':
        raise ValueError('B3_ROLE_CANDIDATE_SCHEMA')
    rows=value['candidates']
    if type(rows) is not list or len(rows)>4096:raise ValueError('B3_ROLE_CANDIDATE_BUDGET')
    for row in rows:
        if type(row) is not dict or set(row)!={'role','anchor','slot','path'}:
            raise ValueError('B3_ROLE_CANDIDATE_FIELDS')
        if row['role'] not in PROFILES or any(type(v) is not str for v in row.values()):
            raise ValueError('B3_ROLE_CANDIDATE_VALUE')
        if not row['path'] or not row['slot'] or any('..' in row[k] for k in ('anchor','path')):
            raise ValueError('B3_ROLE_CANDIDATE_PATH')
    return [dict(row) for row in rows]


class RoleBinder:
    def __init__(self, resolver, *, candidates=None, facts=None, profiles=None, registry=None):
        self.r=resolver;self.user=user_candidates(candidates);self.facts=facts or {}
        self.profiles=PROFILES if profiles is None else profiles
        self.registry=registry
        self.reports={}

    def _roots(self, kind):
        r=self.r
        if kind=='layers':return r.layers
        if kind=='last_four':return r.layers[-4:]
        if kind=='last':return r.layers[-1:]
        if kind=='language':return [stored(r.model,'language_model',r.model)]
        if kind=='model':return [r.model]
        if kind=='runner':return [r.runner]
        if kind=='attention':return [a for layer in r.layers if (a:=stored(layer,'self_attn')) is not None]
        if kind=='activation':
            roots=[]
            for layer in r.layers:
                mlp=stored(layer,'mlp')
                anchor=r.names.get(id(mlp))
                structural=anchor is not None and any(p.rpartition('.')[0]==anchor and lineage(m)&STRUCTURAL_TYPES['activation'] for p,m in r.modules.items())
                if stored(mlp,'act_fn') is not None or structural:roots.append(mlp);continue
                experts=stored(mlp,'experts',[])
                try:local=list(experts)
                except TypeError:local=[]
                shared=stored(mlp,'shared_experts')
                if shared is not None:local.append(shared)
                if not local:
                    self.root_diagnostics.append(dict(site=r.names[id(layer)],reason='B3_MOE_ACTIVATION_ADAPTER_REQUIRED',binding_progress='observed'))
                roots.extend(local)
            return roots
        return []

    def resolve(self, role):
        if self.registry is not None:
            rule=self.registry.role(role)
            self.profiles={**self.profiles,role:rule['selector']}
        if role not in self.profiles:raise ValueError('B3_UNKNOWN_SEMANTIC_ROLE')
        r=self.r;kind,slots=self.profiles[role];candidates=[];missing=[]
        def add(anchor,slot,path,obj,source,reason):
            if obj is None:
                missing.append(dict(site=path,reason='ATTRIBUTE_ABSENT',binding_progress='observed'));return
            if id(obj) not in r.names and not path.startswith('@runner.'):
                missing.append(dict(site=path,reason='OBJECT_NOT_IN_LIVE_MODULE_TREE',binding_progress='observed'));return
            canonical=(path if role=='attention.rope' or path.startswith('@runner.') else r.names[id(obj)])
            candidates.append(dict(anchor=anchor,slot=slot,path=canonical,obj=obj,source=source,reason=reason))
        select=getattr(self.registry,'selection_scope',None)
        selection=select(role) if callable(select) else None
        self.root_diagnostics=[]
        roots=self._roots(kind)
        missing.extend(self.root_diagnostics)
        for root in roots:
            anchor='@runner' if kind=='runner' else r.names.get(id(root),'')
            for slot in slots:
                for option in slot.split('|'):
                    obj=path_value(root,option)
                    if obj is not None or '|' not in slot:
                        add(anchor,slot,anchor+'.'+option if anchor else option,obj,
                            'reviewed_family_profile',PROFILE_ID)
            # Geometry plus reviewed operator class, restricted to this actual
            # parent. Renamed norm/activation attributes can be discovered.
            direct=[(p,m) for p,m in r.modules.items() if p and p.rpartition('.')[0]==anchor]
            if self.registry is None and kind in ('layers','last_four') and ('norm' in role or role=='decoder.generic_activation'):
                norm_slots=[s for s in slots if 'norm' in s]
                known=[path_value(root,s) for s in norm_slots]
                structural=[(p,m) for p,m in direct if lineage(m)&STRUCTURAL_TYPES['norm']
                            and getattr(stored(m,'weight'),'ndim',None)==1]
                unresolved=[s for s,obj in zip(norm_slots,known) if obj is None]
                extras=[(p,m) for p,m in structural if all(m is not obj for obj in known)]
                # Without dataflow ordering two renamed norms cannot be
                # assigned input/post roles merely by traversal order.
                if len(unresolved)==1:
                    for p,m in extras:add(anchor,unresolved[0],p,m,'structural_rule','one unresolved norm slot; rank-one weight and reviewed operator class')
                elif extras:
                    missing.append(dict(site=anchor,reason='NORM_ORDER_DATAFLOW_UNPROVEN',binding_progress='ambiguous'))
                for p,m in structural:
                    for slot,obj in zip(norm_slots,known):
                        if m is obj:add(anchor,slot,p,m,'structural_rule','rank-one weight and reviewed operator class')
            if self.registry is None and kind=='activation':
                for p,m in direct:
                    if lineage(m)&STRUCTURAL_TYPES['activation']:
                        add(anchor,'act_fn',p,m,'structural_rule','reviewed pointwise activation operator class')
        if kind in ('quant','quant_column','native_geometry'):
            component_sites=(self.registry.component_sites(role) if self.registry is not None else set())
            for path,module in r.modules.items():
                scheme=stored(stored(module,'quant_method'),'quant_method')
                reviewed=type(scheme).__name__ in STRUCTURAL_TYPES['quant_scheme']
                fact=self.facts.get(path,{})
                # Read-only dataflow facts nominate candidates; they cannot
                # grant consumption, support or a recovery verdict.
                observed=(self.registry is None and fact.get('quantized_dtype')=='torch.int8' and fact.get('scale_present') is True
                          and (fact.get('same_frame_exact_view_to_matmul') is True or fact.get('matrix_reader_candidate') is True))
                if not (reviewed or observed):continue
                if kind=='quant' and path.rsplit('.',1)[-1] not in slots and not observed and id(module) not in component_sites:continue
                if kind=='quant_column' and not (lineage(module)&STRUCTURAL_TYPES['column'] and stored(module,'gather_output') is False):continue
                parents=[l for l in r.layers if path.startswith(r.names[id(l)]+'.')]
                if kind=='quant_column' and len(parents)!=1:continue
                if kind=='native_geometry':
                    if len(parents)!=1:continue
                    from .model_roles import native_projection_width
                    geometry=native_projection_width(module,parents[0])
                    if not geometry['legal']:
                        missing.append(dict(site=path,reason='WHOLE_ROW_WIDTH_MISMATCH',**geometry));continue
                if reviewed:add(path,'projection',path,module,'reviewed_family_profile','reviewed INT8 quantization provider')
                if observed:add(path,'projection',path,module,'structural_rule','exact INT8/scale views enter matrix-shaped reader; candidate only')
        anchors={c['anchor'] for c in candidates}|{r.names.get(id(x),'') for x in roots}
        if kind in ('quant','quant_column','native_geometry'):
            anchors.update(p for p in r.modules if any(p.startswith(r.names[id(l)]+'.') for l in r.layers))
        for row in self.user:
            if row['role']!=role:continue
            if row['anchor'] not in anchors or not row['path'].startswith(row['anchor']+'.') and row['path']!=row['anchor']:
                raise ValueError('B3_ROLE_CANDIDATE_WRONG_PARENT')
            allowed=slots if kind not in ('quant','quant_column','native_geometry') else ('projection',)
            if row['slot'] not in allowed:raise ValueError('B3_ROLE_CANDIDATE_SLOT')
            if kind in ('quant','quant_column','native_geometry') and row['anchor']!=row['path']:
                raise ValueError('B3_ROLE_CANDIDATE_WRONG_PARENT')
            add(row['anchor'],row['slot'],row['path'],r.modules.get(row['path']),'user_json','explicit candidate; common live binder')
        groups=defaultdict(list)
        for c in candidates:groups[(c['anchor'],c['slot'])].append(c)
        result=[];reports=[];seen=set()
        for (anchor,slot),rows in groups.items():
            objects={id(c['obj']) for c in rows}
            if len(objects)!=1:
                reports.append(dict(anchor=anchor,slot=slot,binding_progress='ambiguous',reason='MULTIPLE_LIVE_OBJECTS',
                                    candidates=sorted({c['path'] for c in rows})))
                missing.append(dict(site=anchor,reason='MULTIPLE_LIVE_OBJECTS',slot=slot));continue
            first=rows[0];path,obj=first['path'],first['obj']
            actual=path_value(r.runner,path.removeprefix('@runner.')) if path.startswith('@runner.') else path_value(r.model,path)
            if actual is not obj:raise ValueError('B3_ROLE_LIVE_OBJECT_CHANGED')
            if selection is not None and id(obj) not in selection['allowed']:
                if id(obj) not in selection['excluded']:raise ValueError('M2_COMPONENT_SELECTION_UNREVIEWED:'+path)
                missing.append(dict(site=path,reason=selection.get('reason_by_id',{}).get(id(obj),selection['reason']),binding_progress='excluded',validated=False,qualification_granted=False))
                continue
            self._guard(kind,role,slot,path,obj)
            component=self.registry.bind(role,obj) if self.registry is not None else None
            identity=inspect.getattr_static(obj,'forward',None)
            record=dict(site=path,anchor=anchor,slot=slot,binding_progress='bound' if callable(identity) else 'candidate',
                sources=sorted({c['source'] for c in rows}),reasons=sorted({c['reason'] for c in rows}),
                type=type(obj).__module__+'.'+type(obj).__qualname__,source_review='unreviewed',
                validated=False,qualification_granted=False)
            reports.append(record)
            if component is not None:
                record['component_binding']=component
                record['source_review']=component['source_review']
            key=path if role=='attention.rope' else id(obj)
            if key not in seen:seen.add(key);result.append((path,obj))
        self.reports[role]=reports+[dict(x,binding_progress=x.get('binding_progress','observed')) for x in missing]
        native_exclusions=[x for x in missing if x['reason']=='WHOLE_ROW_WIDTH_MISMATCH']
        scoped_exclusions=[x for x in missing if x.get('binding_progress')=='excluded']
        if native_exclusions or scoped_exclusions:r.exclusions[role]=native_exclusions+scoped_exclusions
        if not result:
            if any(x.get('binding_progress')=='ambiguous' for x in reports):raise ValueError('B3_SEMANTIC_ROLE_AMBIGUOUS')
            if kind=='activation':raise ValueError('B3_MOE_ACTIVATION_ADAPTER_REQUIRED')
            if kind in ('quant','quant_column','native_geometry','attention'):return []
            if role=='sampler.exponential_noise':raise ValueError('B3_REAL_SAMPLER_REQUIRED')
            raise ValueError('B3_SEMANTIC_ROLE_UNRESOLVED')
        return result

    def _guard(self,kind,role,slot,path,obj):
        # All candidate sources cross the same live geometry checks. These
        # checks do not replace the handler's dtype/layout/lifetime contract.
        if kind=='quant_column' and sum(path.startswith(self.r.names[id(l)]+'.') for l in self.r.layers)!=1:
            raise ValueError('B3_COLUMN_TEXT_DECODER_PARENT_REQUIRED')
        weight=stored(obj,'weight')
        ndim=getattr(weight,'ndim',None)
        if 'norm' in slot and ndim is not None and ndim!=1:
            raise ValueError('B3_ROLE_NORM_GEOMETRY')
        if role=='vision.patch_conv3d' and not (lineage(obj)&STRUCTURAL_TYPES['vision'] and ndim==5):
            raise ValueError('B3_ROLE_CONV3D_GEOMETRY')
        if kind in ('quant','quant_column','native_geometry'):
            scheme=stored(stored(obj,'quant_method'),'quant_method')
            fact=self.facts.get(path,{})
            observed=(fact.get('quantized_dtype')=='torch.int8' and fact.get('scale_present') is True
                      and (fact.get('same_frame_exact_view_to_matmul') is True or fact.get('matrix_reader_candidate') is True))
            if type(scheme).__name__ not in STRUCTURAL_TYPES['quant_scheme'] and not observed:
                raise ValueError('B3_ROLE_QUANT_LAYOUT_UNPROVEN')
            dtype=getattr(weight,'dtype',None)
            if dtype is not None and str(dtype)!='torch.int8':raise ValueError('B3_ROLE_QUANT_DTYPE')
            if kind=='quant_column' and not (lineage(obj)&STRUCTURAL_TYPES['column'] and stored(obj,'gather_output') is False):
                raise ValueError('B3_ROLE_COLUMN_SHARD_UNPROVEN')
            if kind=='native_geometry':
                parents=[l for l in self.r.layers if path.startswith(self.r.names[id(l)]+'.')]
                from .model_roles import native_projection_width
                if len(parents)!=1 or not native_projection_width(obj,parents[0])['legal']:
                    raise ValueError('B3_NATIVE_INPUT_LOCAL_WIDTH_UNPROVEN')


def startup_candidates(environ):
    """Load explicit candidate hints once; a JSON file cannot grant PASS."""
    import hashlib,json
    from pathlib import Path
    path=environ.get('DCAT_B3_ROLE_CANDIDATES')
    digest=environ.get('DCAT_B3_ROLE_CANDIDATES_SHA256')
    if path is None and digest is None:return None
    if not path or not digest:raise ValueError('B3_ROLE_CANDIDATE_FILE_IDENTITY_REQUIRED')
    raw=Path(path).read_bytes()
    if len(raw)>1048576:raise ValueError('B3_ROLE_CANDIDATE_FILE_BUDGET')
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('B3_ROLE_CANDIDATE_FILE_SHA')
    value=json.loads(raw);user_candidates(value)
    return value
