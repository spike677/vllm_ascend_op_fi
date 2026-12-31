"""Infer a reviewable revision 2 declaration without creating a service or permit."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from fault_injection.b3 import service_model_manifest as manifest
from fault_injection.b3 import service_projection_plan as plans
from fault_injection.b3.bindings import adapters, registry
from fault_injection.b3.service_catalogue import ROLES
from fault_injection.b3.service_projection_binding import metadata_audit
from . import metadata as source

MODELS = Path(__file__).resolve().parents[2] / 'models'
ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError)


def module_tree(model):
    """Optional in-image snapshot from an already constructed, trusted CPU model."""
    return {p:type(m).__name__ for p,m in model.named_modules(remove_duplicate=False) if p}


def selection(raw, expected=None):
    obj = json.loads(raw.decode('utf8'), object_pairs_hook=manifest._unique)
    return manifest.Selection(obj['profile'],'external',
                              expected if expected is not None else sha256(raw).hexdigest(),raw)


def references(cache, fmt, folder):
    # Reference paths and component layouts are reviewed data. Never dispatch on
    # a profile label. Identity aliases apply only to an exact architecture match.
    paths = [folder] if folder.is_file() else sorted(folder.glob('*.model.json'))
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        doc = selection(source.file_bytes(path,manifest.MAX_SIZE)).native_document
        layout = adapters.probe(doc)
        if layout.cache == cache and (fmt is None or doc['projection']['families'][0]['format']==fmt):
            yield path,doc,layout


def identities(cfg,text):
    names = cfg.get('architectures')
    source.require(type(names) is list and len(names)==1, 'TODO_SINGLE_ARCHITECTURE')
    item = dict(outer=cfg['model_type'], text=text['model_type'],architecture=names[0],config_class=None)
    source.require(adapters.valid_identity([item]), 'TODO_MODEL_IDENTITY')
    return item


def select_reference(cfg,text,quant,index,identity,folder,todo):
    cache,fmt = source.infer(text,cfg,quant,index,todo)
    possible = list(references(cache,fmt,folder))
    known = [r for r in possible if any(all(row[k]==identity[k] for k in ('architecture','outer','text'))
                                       for row in r[1]['identity'])]
    if not known:
        todo.append('新架构只按物理 ABI 推荐路径，逐角色复查生产者、首读者及镜像覆写链')
    options = known or possible
    source.require(len(options)==1,'TODO_REFERENCE_ABI:'+','.join(r[0].name for r in options))
    path,ref,layout = options[0]
    return path,ref,layout,fmt,bool(known)


def locate(doc, inventory, todo):
    """Narrow paths from a complete CPU module inventory, never bind a callable."""
    axes = doc['layer_roles']
    suffix = doc['paths']['suffixes'][axes['roles']['projection']['path']]
    roots = set()
    for path in inventory:
        root,sep,tail = path.rpartition('.'+suffix)
        prefix,_,index = root.rpartition('.')
        if sep and not tail and index.isdecimal() and manifest._module(prefix):
            roots.add(prefix)
    source.require(len(roots)==1,'TODO_DECODER_ROOT:'+','.join(sorted(roots)))
    axes['root'], = roots
    if axes['root'] not in doc['paths']['roots']:
        doc['paths']['roots'].append(axes['root'])
    for role in ROLES:
        rule = axes['roles'][role.key]
        if (rule or {}).get('scope') not in ('model','decoder'):
            continue
        paths = adapters.points(doc,role)
        if not paths or all(path in inventory for path in paths):
            continue
        leaf = rule['path'].split('.')[-1]
        prefixes = [p[:-len(rule['path'])] for p in paths]
        possible = {p[len(prefixes[0]):] for p in inventory if p.startswith(prefixes[0])
                    and p.split('.')[-1]==leaf and manifest._module(p[len(prefixes[0]):])}
        matches = [s for s in possible if all(prefix+s in inventory for prefix in prefixes)]
        if len(matches)==1:
            rule['path'] = matches[0]
            todo.append(role.key+' 新路径须确认首读者 '+matches[0])
        else:
            todo.append(role.key+' 模块树候选 '+str(sorted(matches)[:8]))


def plain_decoder(plan,axes,paths,cfg):
    """A packed QKV, direct O and a residual carried into the next RMSNorm."""
    families=plan['families']
    removed={f['role'] for f in families if f['partition']=='column'}
    for role in removed:
        paths['suffixes'].pop(role)
        paths['capabilities'].pop(role)
    plan['families']=[f for f in families if f['role'] not in removed]
    rules=axes['roles']
    def bind(role,branch,leaf,parent=''):
        edge,=[e for e in registry.REGISTRY if e.role==role and branch in e.names and e.leaf==leaf]
        rules[role]=dict(scope=edge.scope,path=parent+leaf,reader=edge.reader,adapters=[branch])
        if edge.family:
            rules[role]['family']=edge.family
    bind('attention_key_mass','direct_attention_denominator','self_attn')
    bind('norm','weighted_rms_norm','input_layernorm')
    bind('rotary','standard_rope','rotary_emb','self_attn.')
    bind('mlp_output','fused_residual_norm','mlp')
    bind('residual_destination','fused_residual_norm','post_attention_layernorm')
    if cfg.get('tie_word_embeddings'):
        for key in ('vocabulary','head_reduction','projection_output'):
            rules[key]=dict(status='blocked',reason='TIED_HEAD')


def patch_rule(cfg, inventory, headers, reference, todo):
    vision = cfg.get('vision_config')
    if not isinstance(vision,dict):
        todo.append('image_patches 缺少 vision_config，核实是否仅语言模型')
        return None
    choices = {}
    for name,kind in (inventory or {}).items():
        if name.endswith(('patch_embed.proj','conv1_linear')):
            for token,rank in (('Conv3d',5),('Conv2d',4),('Linear',2)):
                if token in kind:
                    choices[name]=rank
    if not choices:
        for key,rank in headers:
            name=key.removeprefix('model.')
            if name.endswith(('conv1_linear','patch_embed.proj')):
                choices[name]=rank
    if not choices:
        rank = vision.get('patch_weight_ndim') or len(vision.get('patch_weight_shape') or ())
        if not rank and reference and reference.get('adapters') and not vision.get('patch_size'):
            return reference
        path = vision.get('patch_path') or (reference or {}).get('path')
        if not rank and path and path.endswith('conv1_linear'):
            rank = 2
        if not rank and not vision.get('patch_size') and not vision.get('temporal_patch_size'):
            todo.append('image_patches 缺少视觉补丁权重维度，需复查入口')
            return None
        rank = rank or (5 if vision.get('temporal_patch_size') else 4)
        path = path or {2:'vision_encoder.conv1_linear',5:'visual.patch_embed.proj'}.get(rank,'patch_embed.proj')
        choices[path]=rank
    ordered = sorted(choices)
    if len(ordered)>1:
        todo.append('image_patches 多入口，逐一复查并选择一个目标 '+', '.join(ordered))
    path=ordered[0]
    rank=choices[path]
    source.require(rank in (2,4,5),'TODO_PATCH_RANK:'+str(rank))
    branch={2:'patch_linear',4:'conv2d_patch',5:'conv3d_patch'}[rank]
    if path.endswith('conv1_linear'):
        reader='ln_pre'
    else:
        prefix=path.removesuffix('patch_embed.proj')
        reader=next((r for r in ('ln_pre','norm1','blocks.0.norm1') if prefix+r in (inventory or {})),
                    'visual.position_add' if prefix=='visual.' else
                    'vision.blocks.0.norm1' if prefix=='vision.' else 'position_add')
    todo.append('image_patches 复查入口与首读者 '+path+' → '+reader)
    return dict(scope='model',path=path,reader=reader,adapters=[branch])


def roles_for(doc, cfg, inventory, todo, headers=()):
    axes = doc['layer_roles']
    rules = axes['roles']
    g = doc['projection']['geometry']
    if g.get('num_experts') or g.get('n_routed_experts'):
        for role in ('expert_routing','expert_capacity'):
            if rules[role] is None:
                edge, = [e for e in registry.REGISTRY if e.role==role and e.leaf=='routed_experts']
                rules[role] = dict(scope=edge.scope,family=edge.family,path='mlp.experts.'+edge.leaf,
                                   reader=edge.reader,adapters=[n for n in edge.names if not n.startswith('a5_')])
    rules['image_patches'] = patch_rule(cfg,inventory,headers,rules['image_patches'],todo)
    if 'linear' not in {axes['layer_types'][t] for t in g.get('layer_types',())} and (
            rules['alias'] or {}).get('family')=='linear':
        rules['alias'] = None
    doc['readers'] = {r.consumer:rules[r.key]['reader'] for r in ROLES
                      if (rules[r.key] or {}).get('reader')}
    if inventory is not None:
        locate(doc,inventory,todo)


def candidates(key):
    return [dict(scope=e.scope,leaf=e.leaf,family=e.family,reader=e.reader,adapters=list(e.names))
            for e in registry.REGISTRY if e.role==key]


def role_report(doc, inventory, report):
    axes = doc.get('layer_roles') or {}
    rules = axes.get('roles',{}) if isinstance(axes,dict) else {}
    for role in ROLES:
        key = role.key
        info = report['roles'][key] = dict(candidates=candidates(key))
        try:
            rule = rules[key]
            if rule is None:
                info.update(state='not_applicable',reason='ROLE_ABSENT')
                continue
            if 'status' in rule:
                info.update(state=rule['status'],reason=rule['reason'])
                if rule['status']=='blocked':
                    report['todo'].append(key+' 待解锁 '+rule['reason'])
                continue
            source.require(type(rule.get('adapters')) is list and rule['adapters'] and
                           len(set(rule['adapters']))==len(rule['adapters']), 'ROLE_ADAPTERS')
            registry.registered(key,rule)
            source.require(rule['reader']==doc['readers'][role.consumer],'FIRST_READER')
            paths = adapters.points(doc,role)
            source.require(paths, 'NO_LAYER_MATCH')
            info.update(state='candidate',proposal=rule,paths=len(paths),example=paths[0])
            if rule['scope']=='runner':
                report['todo'].append(key+' 需核实运行时 runner 对象与实际算法')
            elif inventory is not None:
                missing = [p for p in paths if p not in inventory]
                if missing:
                    info.update(missing=len(missing),examples=missing[:3])
                    raise ValueError('MODULE_PATH')
                info['module_types'] = sorted({inventory[p] for p in paths})
            if len(info['candidates'])>1 or len(rule['adapters'])>1:
                info['state']='review'
                report['todo'].append(key+' 候选需核实 '+rule['reader']+' / '+', '.join(rule['adapters']))
        except ERRORS as exc:
            info.update(state='unresolved',reason=str(exc))
            report['errors'].append(key+':'+str(exc))
            report['todo'].append(key+' 补齐路径和首读者，见 candidates')


def review(raw, *, expected=None, modules=None, folder=None):
    report = dict(sha256=sha256(raw).hexdigest(),validation={},errors=[],todo=[],roles={},
                  registry_edges=len(registry.REGISTRY),devices_used=False,qualification_granted=False)
    doc = {}
    try:
        obj = json.loads(raw.decode('utf8'),object_pairs_hook=manifest._unique)
        source.require(isinstance(obj,dict) and obj.get('revision')==2, 'REVISION_2_REQUIRED')
        manifest.encode(obj)  # rejects non-finite JSON
        doc = obj
    except ERRORS as exc:
        report['errors'].append(str(exc))
    for name,check in [('Selection',lambda:selection(raw,expected).native_document),
                       ('validate_roles',lambda:adapters.validate_roles(doc))]:
        try:
            check()
            report['validation'][name]='ok'
        except ERRORS as exc:
            report['validation'][name]='failed'
            report['errors'].append(name+':'+str(exc))
    role_report(doc,modules,report)
    if folder is not None:
        try:
            cfg,text,quant,index,hashes = source.metadata(Path(folder))
            layout = adapters.probe(doc)
            plan = doc['projection']
            report['metadata_audit'] = metadata_audit(plan['metadata'],hashes)
            identity = identities(cfg,text)
            source.require(any(all(x[k]==identity[k] for k in ('outer','text','architecture'))
                               for x in doc['identity']),'MODEL_IDENTITY')
            g = source.geometry(doc,layout,text)
            source.require(manifest.encode(plan['geometry'])==manifest.encode(g),'GEOMETRY_DRIFT')
            if layout.cache=='independent' and quant is None and index is None:
                cache,fmt = layout.cache,plan['families'][0]['format']
                report['todo'].append('缺少量化描述和索引，暂不核实制品格式')
            else:
                cache,fmt = source.infer(text,cfg,quant,index,report['todo'])
            source.require(cache==layout.cache,'ABI_DRIFT')
            copy = deepcopy(plan)
            if fmt:
                source.require(fmt==plan['families'][0]['format'],'FORMAT_DRIFT')
            if layout.cache=='independent':
                source.linear(copy,fmt,g,quant,index)
            else:
                source.indexed(copy,layout,g,quant,index)
                for f,observed in zip(plan['families'],copy['families'],strict=True):
                    source.require(f['layers']==observed['layers'] and f['experts']==observed['experts'],
                                   'PROJECTION_MEMBERSHIP')
        except ERRORS as exc:
            report['errors'].append('metadata:'+str(exc))
    report['valid'] = not report['errors']
    return report


def draft(folder, *, profile=None, modules=None, references_dir=MODELS):
    cfg,text,quant,index,hashes = source.metadata(Path(folder))
    name = profile if profile is not None else cfg.get('model_type')
    todo,errors = [],[]
    # Keep incomplete drafts visibly unselectable, with diagnostics for all roles.
    doc = dict(schema=manifest.SCHEMA,revision=2,profile=name,access='read_only',
               recovery='deployment_policy',requires=dict(min_api=manifest.API,max_api=manifest.API),
               identity=[],contracts=manifest._contracts(plans.bundled()[1]),readers={},
               paths=dict(roots=[],suffixes={},capabilities={}),
               projection=dict(metadata=hashes,metadata_policy='audit_only',families=[],binding_groups=[]),
               layer_roles=dict(root='',layer_types={},roles={}))
    proof = dict(metadata=hashes)
    try:
        identity = identities(cfg,text)
        doc['identity'] = [identity]
        keys = {'layer_types','layer_rope_theta','intermediate_size','vocab_size',
                'qk_scale_factor','output_multiplier','final_logit_softcapping',*plans.COMMON}
        for names in plans.FIELDS.values():
            keys.update(names)
        doc['projection']['geometry'] = {k:text[k] for k in sorted(keys & text.keys())}
        path,ref,layout,fmt,known = select_reference(cfg,text,quant,index,identity,Path(references_dir),todo)
        proof.update(reference=path.name,layout=layout.cache,known_identity=known)
        if known:
            doc['identity'] = ref['identity']
        g = source.geometry(ref,layout,text)
        plan = deepcopy(ref['projection'])
        plan.update(geometry=g,metadata=hashes,metadata_policy='audit_only')
        axes = deepcopy(ref['layer_roles'])
        if not known:
            # Similar model geometry does not establish the device or the
            # presence of the reference model's optional A5 implementations.
            for item in axes['roles'].values():
                if item and item.get('adapters'):
                    item['adapters'] = [a for a in item['adapters'] if not a.startswith('a5_')]
        paths = deepcopy(ref['paths'])
        if layout.cache=='independent':
            features = {**(quant or {}), **(index or {}), **(modules or {})}
            if not known and g.get('qk_scale_factor') is None and not any(
                    '.self_attn.gate_proj.' in key or key.endswith('.output_gate_proj') for key in features):
                plain_decoder(plan,axes,paths,cfg)
                plan['model']=name
            rule=axes['roles']['projection_output']
            if g.get('final_logit_softcapping') is None and 'status' not in rule:
                rule.update(adapters=['nonfinite_head'],reader='logits_processor._gather_logits')
            # Independent projections accept only the standard index name. Keep
            # other real digests in evidence without inventing a filename.
            if source.QUANT_INDEX in hashes:
                plan['metadata'] = {k:v for k,v in hashes.items() if k!=source.QUANT_INDEX}
                todo.append(source.QUANT_INDEX+' 仅保留在 evidence，当前独立线性布局不收录此索引名')
            kinds = {}
            for kind,theta in zip(g['layer_types'],g['layer_rope_theta'],strict=True):
                family = 'rotary' if theta else 'global_nope'
                source.require(kinds.setdefault(kind,family)==family,'LAYER_KIND_CONFLICT')
            axes['layer_types'] = kinds
            if 'rotary' not in kinds.values():
                axes['roles']['rotary'] = None
            plan['weight_target'] = dict(role='qkv',layer=0)
            checked = source.linear(plan,fmt,g,quant,index)
        else:
            checked = source.indexed(plan,layout,g,quant,index)
        if index is None:
            todo.append('缺少索引，未核实物理权重及配套字段')
        doc.update(projection=plan,layer_roles=axes,paths=paths)
        proof.update(index_fields=checked,physical=sum(len(f['layers']) for f in plan['families']),
                     logical=sum(len(f['layers'])*f.get('experts',1)*len(f['components']) for f in plan['families']))
        roles_for(doc,cfg,modules,todo,source.patch_headers(Path(folder),index))
    except ERRORS as exc:
        errors.append('draft:'+str(exc))
        todo.append('补齐身份、几何或受审物理 ABI 后重新生成')
    raw = manifest.encode(doc)
    report = review(raw,modules=modules)
    report.update(evidence=proof)
    report['errors'][:0] = errors
    report['todo'][:0] = todo
    report['valid'] = not report['errors']
    return doc,report
