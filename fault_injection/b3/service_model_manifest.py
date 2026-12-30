"""Single-model read-only binding declarations. No callbacks, grants or hot swaps."""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import os
import json
from pathlib import Path
import re

from . import service_projection_plan as plans
from .service_admission import IDENTITIES, identity_matches, identity_rules
from .service_reader_bindings import reader_catalogue

SCHEMA='dcat.model.1'
API=1
MAX_SIZE=1024*1024


def _check(ok, code):
    if not ok:
        raise ValueError('MODEL_MANIFEST_'+code)


def encode(doc):
    return (json.dumps(doc, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',',':'))+'\n').encode('utf-8')


def _unique(pairs):
    obj={}
    for k,v in pairs:
        _check(k not in obj,'DUPLICATE_KEY')
        obj[k]=v
    return obj


def _name(value):
    return type(value) is str and re.fullmatch('[A-Za-z][A-Za-z0-9_]*',value) is not None


def _module(value):
    return type(value) is str and all(_name(part) for part in value.split('.'))


def _digest(s):
    return type(s) is str and re.fullmatch('[0-9a-f]{64}',s) is not None


def _contracts(package):
    # Immutable references only. The command, strength, operation and restoration
    # strategy are resolved by the installed adapter, never supplied by this file.
    return [{k:r[k] for k in ('name','public','version','adapter','unit')}
            for r in package['contracts']]


def _baseline():
    # Avoid recursion into the process selection when checking its references.
    return plans.bundled() if requested() else plans.installed()


def builtin(profile, *, revision=1):
    if revision == 2:
        from .bindings.adapters import upgrade
        result=upgrade(builtin(profile))
        result['layer_roles']['pcp']=dict(scope='runner',path='pcp_manager',
                adapters=['pcp_restore'],reader='pcp.restore_hidden_states')
        return result
    _check(revision == 1, "REVISION")
    from .service_projection_binding import ROOTS, SUFFIX
    _,package=_baseline()
    _check(profile in package['models'] and profile in IDENTITIES,'PROFILE')
    _,axes=plans.checked_resource('layer_roles.json')
    _check(axes['schema']=='semantic-layers.1','LAYERS')
    plan=package['models'][profile]
    roles=[f['role'] for f in plan['families']]
    return deepcopy(dict(schema=SCHEMA,revision=1,profile=profile,access='read_only',
                         requires=dict(min_api=API,max_api=API),identity=identity_rules(profile),
                         projection=plan,layer_roles=axes['models'].get(profile),
                         readers=reader_catalogue(profile),contracts=_contracts(package),
                         recovery='deployment_policy',paths=dict(roots=list(ROOTS),
                         suffixes={k:SUFFIX[k] for k in roles},capabilities={k:k for k in roles})))


def _extension(doc,package):
    """Allow new identities to reuse registered linear roles, without inheriting execution."""
    from .service_projection_binding import FILES
    rules=doc['identity']
    _check(type(rules) is list and rules and all(type(r) is dict
           and set(r)=={'outer','text','architecture','config_class'}
           and all(_name(r[k]) for k in ('outer','text','architecture'))
           and r['config_class'] is None for r in rules),'IDENTITY')
    pairs={(r['outer'],r['text']) for r in rules}
    _check(len(pairs)==len(rules) and not pairs.intersection(
        (a,b) for known in IDENTITIES.values() for a,b,_,_ in known),'AMBIGUOUS_IDENTITY')
    readers={'quantized_product':'npu_quant_matmul'}
    cfg=doc['layer_roles']
    if cfg is not None:
        # A single already-supported operand, no arbitrary callable or execution grant.
        from .service_catalogue import NORM
        _check(type(cfg) is dict and set(cfg)=={'root','axis','layer_types','roles'}
               and cfg['root'] in doc['paths']['roots'] and type(cfg['roles']) is dict
               and set(cfg['roles'])=={NORM.key},
               'LAYER_CAPABILITY')
        rule=cfg['roles'][NORM.key]
        kinds=cfg['layer_types']
        axis=cfg['axis']
        _check(type(axis) is list and len(axis)==doc['projection']['geometry']['num_hidden_layers']
               and all(map(_name,axis)) and type(kinds) is dict and set(axis)==set(kinds)
               and all(map(_name,kinds.values())),'LAYER_AXIS')
        _check(type(rule) is dict and set(rule)=={'path','family','reader'}
               and rule['family'] in kinds.values() and _module(rule['path']) and '.' in rule['path']
               and rule['reader']=='rotary_emb.forward'
               and rule['path'].rsplit('.',1)[1]!='rotary_emb'
               and NORM.key not in doc['paths']['capabilities'],'LAYER_READER')
        readers[NORM.consumer]=rule['reader']
    _check(doc['readers']==readers,'READER')
    plan=doc['projection']
    _check(set(plan)=={'model','scope','metadata','geometry','sharing','families','binding_groups'}
           and plan['scope']=='reference','REFERENCE_FIELDS')
    geometry=plan['geometry']
    _check(set(geometry)==set(plans.COMMON) and all(type(n) is int and n>0
          for n in geometry.values()),'GEOMETRY')
    metadata=plan['metadata']
    _check({'config.json','quant_model_description.json'}<=metadata.keys()<=set(FILES)
           and all(_digest(s) for s in metadata.values()),'METADATA')
    # Derive legal interfaces from reviewed declarations. Only independently
    # bound linear adapters have a compatible reference reader in this slice.
    adapters={}
    for registered in package['models'].values():
        families={f['role']:f for f in registered['families']}
        for group in registered['binding_groups']:
            if len(group['roles'])==1 and group['roles'][0] in ('query','shared_gate_up','shared_down'):
                adapters[group['adapter']]=(group,families[group['roles'][0]])
    families={f['role']:f for f in plan['families']}
    shared=[]
    occupied=set()
    for item in plan['binding_groups']:
        _check(item['adapter'] in adapters,'ADAPTER')
        ref,cap=adapters[item['adapter']]
        roles=item['roles']
        _check(item==dict(ref,roles=roles),'ADAPTER_BINDING')
        group=set()
        for key in roles:
            family=families[key]
            _check(doc['paths']['capabilities'][key]==cap['role'],'ADAPTER_BINDING')
            _check(set(family)=={'role','layers','format','partition','readers'}
                   and all(family[k]==cap[k] for k in ('format','partition','readers')),'READER')
            slots={(i,doc['paths']['suffixes'][key]) for i in family['layers']}
            _check(not slots.intersection(occupied) and (not group or group==slots),'ALIAS')
            group=slots
        occupied.update(group)
        if len(roles)>1:
            shared.append(roles)
    _check(plan['sharing']==(dict(same_writer=shared) if shared else None),'SHARING')


def _validate(doc,profile):
    _check(type(doc) is dict and set(doc)=={'schema','revision','profile','access','requires',
           'identity','projection','layer_roles','readers','contracts','recovery','paths'}
           and doc['schema']==SCHEMA and doc['access']=='read_only'
           and doc['recovery']=='deployment_policy','SCHEMA')
    limits=doc['requires']
    _check(type(doc['revision']) is int and doc['revision']>0 and type(limits) is dict
           and set(limits)=={'min_api','max_api'} and all(type(x) is int for x in limits.values())
           and 0<limits['min_api']<=API<=limits['max_api'],'API')
    plan=doc['projection']
    complete = (doc['revision'] == 2 and doc.get('layer_roles') and
                any(r and ('scope' in r or 'adapters' in r) for r in doc['layer_roles']['roles'].values()))
    _check(_name(profile) and profile == doc['profile'],'PROFILE')
    if complete:
        from .bindings.adapters import probe, validate_roles
        probe(doc)
    else:
        _check(profile == plan['model'], 'PROFILE')
    _,package=_baseline()
    refs=_contracts(package)
    # Accept only complete earlier reference lists. Never patch the bytes
    # pinned by the operator, or silently accept a partial new reference set.
    legacy=[r for r in refs if r['unit']!='linear_compute']
    from .service_catalogue import CAST_BOUNDARY
    previous=[r for r in refs if r['name']!=CAST_BOUNDARY]
    from .service_catalogue import FP16_CAST
    accepted=[refs,previous,legacy]
    for items in (refs,previous):
        accepted.append([dict(r,version='1.0.0') if r['name']==FP16_CAST else r for r in items])
    _check(encode(doc['contracts']) in map(encode,accepted),'CONTRACTS')
    paths=doc['paths']
    _check(set(paths)=={'roots','suffixes','capabilities'} and type(paths['roots']) is list
           and paths['roots'] and all(map(_module,paths['roots']))
           and len(set(paths['roots']))==len(paths['roots']),'ROOTS')
    axes=plans.branch_axes(plan)
    roles={r for entries in axes.values() for r,_ in entries}
    _check(roles==paths['suffixes'].keys()==paths['capabilities'].keys()
           and all(map(_name,roles)) and all(map(_module,paths['suffixes'].values())),'PATHS')
    if complete:
        validate_roles(doc)
        return
    if profile in IDENTITIES:
        reference=builtin(profile)
        # Historical pre-18-role repackaging could select another declared root.
        if reference['layer_roles'] and doc['revision'] == 2:
            root = doc['layer_roles']['root']
            _check(root in reference['paths']['roots'],'ROOT')
            reference['layer_roles']['root'] = root
        for key in ('identity','paths','readers','layer_roles','projection'):
            _check(encode(doc[key])==encode(reference[key]),key.upper())
    else:
        _extension(doc,package)


@dataclass(frozen=True, slots=True)
class Selection:
    """A private in-memory release snapshot, never an executable capability."""
    profile: str
    source: str
    digest: str
    _raw: bytes

    def __post_init__(self):
        _check(self.source in ('wheel','external'),'SOURCE')
        if self.source=='wheel':
            _check(self._raw==encode(builtin(self.profile)),'WHEEL')
        _check(type(self._raw) is bytes and 0<len(self._raw)<=MAX_SIZE
               and sha256(self._raw).hexdigest()==self.digest,'DIGEST')
        try:
            _validate(self.document,self.profile)
        except (KeyError,AttributeError,TypeError,IndexError,RecursionError,UnicodeError,
                json.JSONDecodeError) as exc:
            raise ValueError('MODEL_MANIFEST_INVALID') from exc

    @property
    def document(self):
        # Return a fresh copy at startup. No shared mutable state or second file read.
        return json.loads(self._raw.decode('utf-8'),object_pairs_hook=_unique)

    @property
    @lru_cache(maxsize=16)
    def family(self):
        from .bindings.adapters import probe
        doc = self.document
        if doc['revision'] == 2 and 'projection' in (doc['layer_roles'] or {}).get('roles', {}):
            return probe(doc).key
        return self.profile

    @property
    def native_document(self):
        doc = self.document
        if doc['revision'] == 1:
            from .bindings.adapters import upgrade
            _check(doc['layer_roles'] and 'qkv' in doc['paths']['capabilities'], 'ROLE_SCOPE')
            return upgrade(doc)
        _check(doc['revision'] == 2 and 'projection' in doc['layer_roles']['roles'], 'REVISION')
        layers=doc['layer_roles']['layer_types']
        if 'indexed_attention' in layers:
            layers.setdefault('full_attention',layers['indexed_attention'])
        return doc

    def verify(self,runner):
        _check(identity_matches(runner,self.document['identity'])==1,'MODEL_IDENTITY')
        return self.profile

    def reader(self,consumer):
        table=self.document['readers']
        _check(consumer in table,'READER')
        return table[consumer]

    def reference(self):
        doc=self.document
        return dict(profile=self.profile,source=self.source,digest=self.digest,
                    revision=doc['revision'],api=API,effective=sha256(encode(doc)).hexdigest(),
                    executable=False)


def load_builtin(profile):
    raw=encode(builtin(profile))
    return Selection(profile,'wheel',sha256(raw).hexdigest(),raw)


def load_external(path, *, expected_sha256, profile):
    """The reviewer supplies the release digest independently of the requested file."""
    _check(_digest(expected_sha256),'RELEASE_DIGEST')
    file=Path(path).resolve()
    _check(file.is_file(),'FILE')
    with file.open('rb') as f:
        raw=f.read(MAX_SIZE+1)
    _check(0<len(raw)<=MAX_SIZE,'SIZE')
    return Selection(profile,'external',expected_sha256,raw)


def inventory(cache,runner,identity,selection):
    """Bind a preflight record to the same declared plan, Worker and service generation."""
    row=cache.view(runner,identity,identity['boot'],selection=selection)
    if cache.reference_points:
        row['norm_candidates']=[list(point) for point in cache.reference_points]
    return dict(run=identity['replica']['run'],rank=identity['rank'],boot=identity['boot'],
                tp=list(identity['tp']),ep=list(identity['ep']),engine=identity['replica']['engine'],
                release=selection.reference(),inventory=row,
                metadata_audit=cache.metadata_audit)


def review(selection,owners,records,*,identities):
    """Compare with the controller's release and actual ordered roster, never the first reply."""
    from dcatpfi_tools.service_install import installed_files
    from .environment import fingerprint
    from .service_composite import ServicePlan
    from .service_projection_binding import stamp
    _check(type(selection) is Selection,'SELECTION')
    owners.verify_identities(identities)
    declaration=selection.document
    plan=declaration['projection']
    paths=declaration['paths']
    axes=plans.branch_axes(plan)
    expected={key for keys in axes.values() for key in keys}
    points=()
    if selection.family not in IDENTITIES and declaration['layer_roles'] is not None:
        from .service_layer_roles import reference_norm
        from .service_catalogue import NORM
        points=reference_norm(selection)
        _check(points and NORM.key not in axes,'LAYER_CAPABILITY')
        axes=(*axes,NORM.key)
    ordered=tuple(zip(owners.members,owners.boots,strict=True))
    _check(ordered and len(records)==len(ordered) and len(set(owners.members))==len(ordered)
           and len(set(owners.boots))==len(ordered) and len(owners.ep)==len(ordered)
           and set(owners.ep)==set(owners.members)
           and sorted(r for team in owners.tp for r in team)==sorted(owners.members),'ROSTER')
    manifest=selection.reference()
    software=installed_files()['sha256']
    _check(_digest(software) and all(type(member.get('software')) is dict and
           member['software'].get('sha256')==software for member in identities),'SOFTWARE')
    expected_selection=fingerprint(dict(plan=selection.digest,profile=selection.family,
                                        scope=plan['scope'],roles=sorted(expected)))
    targets=[]
    for row,(rank,boot),identity in zip(records,ordered,identities,strict=True):
        team=next(i for i,ranks in enumerate(owners.tp) if rank in ranks)
        _check(row['run']==owners.service and row['boot']==boot
               and type(row['rank']) is int and row['rank']==rank and type(row['engine']) is int
               and row['engine']==team and encode(row['tp'])==encode(owners.tp[team])
               and encode(row['ep'])==encode(owners.ep),'MEMBER')
        _check(encode(row['release'])==encode(manifest),'RELEASE_MISMATCH')
        inv=row['inventory']
        _check(inv['manifest']==selection.digest and inv['profile']==selection.family
               and inv['executable'] is False and inv['qualification_granted'] is False
               and inv['calls_observed'] is False and _digest(inv['binding'])
               and all(type(inv.get(k)) is int and inv[k]==len(expected)
                       for k in ('referenced','selected','declared'))
               and type(inv['records']) is list and len(inv['records'])==len(expected)
               and all(type(r.get('layer')) is int and r.get('path') and r.get('module')
                       and r.get('method') and _digest(r.get('layout_sha256'))
                       and r.get('reason')=='RUNTIME_READER_AND_RESTORE_UNPROVEN'
                       for r in inv['records'])
               and {(r['role'],r['layer']) for r in inv['records']}==expected,'INCOMPLETE')
        roots=[root for root in paths['roots'] if all(
            r['logical']==f"{root}.{r['layer']}."+paths['suffixes'][r['role']]
            for r in inv['records'])]
        _check(len(roots)==1,'PATH')
        for r in inv['records']:
            if r.get('fused_widths') is None:
                _check(r['path']==r['logical'],'PATH')
            else:
                _check(paths['capabilities'][r['role']] in ('qkv','qsa_index')
                       and r['path']==f"{roots[0]}.{r['layer']}."+paths['suffixes']['qkv']
                       and len(r['fused_widths'])==2
                       and all(type(n) is int and n>0 for n in r['fused_widths']),'FUSED_PATH')
        _check(identity['profile'] in (selection.profile,selection.family) and inv['selection']==expected_selection
               and inv['artifact_scope']==plan['scope'] and inv['sharing']==plan['sharing']
               and inv['binding']==fingerprint(dict(epoch=boot,identity=stamp(identity),
                                        selection=expected_selection,records=inv['records'])),'BINDING')
        target=[manifest,rank,boot,inv['selection'],inv['binding']]
        if points:
            _check(roots==[declaration['layer_roles']['root']] and
                   encode(inv.get('norm_candidates'))==encode(points),'LAYER_POINT')
            target.append(points)
        else:
            _check('norm_candidates' not in inv,'LAYER_CAPABILITY')
        targets.append(fingerprint(target))
    return ServicePlan.bind('inventory',SCHEMA,'read_only',owners,tuple(axes),targets)


FILE='DCAT_MODEL_FILE'
DIGEST='DCAT_MODEL_SHA256'


def requested():
    from .bindings.config import settings
    return settings() is not None or FILE in os.environ or DIGEST in os.environ


@dataclass(frozen=True,slots=True)
class ServiceModel:
    """An immutable choice for one service process. No activation authority."""
    request: tuple
    release: Selection
    package: dict
    roles: dict
    readers: dict
    locations: dict
    receipt: dict


def _request():
    from .bindings.config import settings
    cfg = settings()
    if cfg:
        return str(cfg.manifest), cfg.digest, cfg.profile, 'native'
    return tuple(os.environ.get(k) for k in (FILE,DIGEST,'DCAT_SERVICE_PROFILE',
                                             'DCAT_DEDICATED_DP'))


@lru_cache(maxsize=1)
def _pin():
    args=_request()
    filename,digest,profile,topology=args
    _check(topology == 'native' or (profile in IDENTITIES and topology in ('isolated-q4-2x1','isolated-q4-2x2')),
           'DEPLOYMENT')
    _check(filename and Path(filename).is_absolute(),'FILE')
    release=load_external(filename,expected_sha256=digest,profile=profile)
    doc=release.document
    _,base=plans.bundled()
    # Numerical definitions and grants never come from the selected file.
    if topology == 'native':
        doc = release.native_document
    ref=dict(doc['projection'], model=release.family)
    # Scope is descriptive provenance. The validated role schema, model
    # identity and live interfaces determine whether a deployment binds.
    _check(doc['layer_roles'] and isinstance(ref['scope'],str) and ref['scope'].strip(),
           'BINDING_UNREGISTERED')
    package=dict(version=base['version'],purpose=base['purpose'],executable=False,
                 contracts=base['contracts'],models={release.family:ref})
    return ServiceModel(args,release,package,doc['layer_roles'],doc['readers'],
                        doc['paths'],release.reference())


def service(*,check_request=False):
    # Pin on the first explicit service selection. A changed request may not
    # replace live bindings. Cleanup must still use the original declaration.
    if not requested() and not _pin.cache_info().currsize:
        return None
    active=_pin()
    if check_request:
        _check(active.request==_request(),'REBIND_REQUIRED')
    return active


def check_members(identities):
    selected=service()
    expected=selected.receipt if selected else None
    _check(identities and all(encode(x.get('model_release'))==encode(expected)
                            for x in identities),'WORKER_RELEASE')
    return expected
