"""Conservative constructor/call/data-flow graph; no model-name dispatch."""
import ast
from collections import Counter
from p3_static_registry import walk_statements
from .patches import PatchIndex
from .factories import returns


def outputs(target, path=()):
    if isinstance(target, (ast.Tuple, ast.List)):
        return [row for i, child in enumerate(target.elts) for row in outputs(child, path + (i,))]
    return [(ast.unparse(target), list(path))]


def graph(source, implementation, *, class_budget=96, patches=()):
    if type(class_budget) is not int or not 1 <= class_budget <= 256:raise ValueError('GRAPH_CLASS_BUDGET')
    patch_index = PatchIndex(source, patches)
    pending=[implementation]; seen=set(); classes=[]; calls=[]; flows=[]; gaps=[]
    replacements=[]; factory_summaries={}; cached_callables=[]; mutations=[]
    def include_replacements(symbol, resolved=None):
        found=patch_index.candidates(symbol)
        if resolved is not None:
            found+=patch_index.custom_candidates(resolved)
        for item in found:
            identity=(item['patch']['path'],item['patch']['line'],item['symbol'])
            if not any((r['patch']['path'],r['patch']['line'],r['symbol'])==identity for r in replacements):
                replacements.append(item)
            target=item['resolution']
            if target['status']=='RESOLVED_SOURCE' and target.get('kind')=='ClassDef':
                pending.append(target['symbol'])
        return found
    def factory(symbol):
        if symbol not in factory_summaries:
            # A bounded summary of explicit returns; dynamic expressions remain gaps.
            factory_summaries[symbol]=returns(source,symbol)
        return factory_summaries[symbol]
    include_replacements(implementation)
    while pending and len(classes)<class_budget:
        requested=pending.pop(0); resolved=source.resolve(requested)
        if resolved['status']!='RESOLVED_SOURCE' or resolved.get('kind')!='ClassDef':
            gaps.append(dict(reason='CLASS_RESOLUTION_INCOMPLETE', resolution=resolved));continue
        canonical=resolved['symbol']
        if canonical in seen:continue
        include_replacements(canonical,resolved)
        seen.add(canonical); node=source.node(resolved); module=resolved['module']
        parents=[]
        for base in node.bases:
            options=source.expand(module,ast.unparse(base));parents.extend(options)
            for option in options:
                if not option['conditions']:pending.append(option['symbol'])
                include_replacements(option['symbol'])
        class_record=dict(**resolved,bases=parents,inheritance=source.inheritance(canonical),attributes=[],methods=[])
        attributes={}; class_symbols={}; method_units=[]
        for statement in node.body:
            if isinstance(statement,ast.Assign) and isinstance(statement.value,(ast.Name,ast.Attribute)):
                for target in statement.targets:
                    if isinstance(target,ast.Name):
                        class_symbols['self.'+target.id]=source.expand(module,ast.unparse(statement.value))
            if isinstance(statement,(ast.FunctionDef,ast.AsyncFunctionDef)):
                method_units.append((statement,(),()))
                for inner, guards, scope in walk_statements(statement.body):
                    if isinstance(inner,(ast.FunctionDef,ast.AsyncFunctionDef)):
                        method_units.append((inner,(statement.name,)+scope,guards))
        for method, enclosing, enclosing_guards in method_units:
            # Inspect all methods of a reached class, including direct-apply helpers.
            # A method's presence is not proof the configured forward calls it.
            method_id=canonical+'.'+'.'.join((*enclosing,method.name))
            include_replacements(method_id)
            definitions={};method_calls=[]; local_aliases={}
            shadowed={n.id for n in ast.walk(method) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
            shadowed.update(a.arg for a in (*method.args.posonlyargs,*method.args.args,*method.args.kwonlyargs))
            shadowed.update(a.arg for a in (method.args.vararg,method.args.kwarg) if a is not None)
            def options_for(expression):
                if expression in class_symbols:return class_symbols[expression]
                head, dot, tail=expression.partition('.')
                if head in local_aliases:
                    return [dict(r,symbol=r['symbol']+(dot+tail if dot else '')) for r in local_aliases[head]]
                if head in shadowed:
                    return [dict(symbol=expression,conditions=[],status='LOCAL_VALUE_REQUIRES_BINDING')]
                return source.expand(module,expression)
            for stmt, guards, scope in walk_statements(method.body):
                if scope:continue
                guards=tuple(enclosing_guards)+guards
                value=getattr(stmt,'value',None)
                if not isinstance(value,ast.AST):continue
                targets=stmt.targets if isinstance(stmt,ast.Assign) else [stmt.target] if isinstance(stmt,ast.AnnAssign) else []
                target_names=[row for target in targets for row in outputs(target)]
                local_calls=sorted((x for x in ast.walk(value) if isinstance(x,ast.Call)),key=lambda x:(x.lineno,x.col_offset))
                starts=Counter((c.lineno,c.col_offset) for c in local_calls)
                def identity(call):
                    prefix=f'{method_id}:{call.lineno}:{call.col_offset}'
                    # super().__init__() and super() start at the same column.
                    # Their end positions distinguish actual nested call sites.
                    return prefix+(f':{call.end_lineno}:{call.end_col_offset}'
                        if starts[(call.lineno,call.col_offset)]>1 else '')
                ids=[]
                for call in local_calls:
                    call_id=identity(call)
                    callee=ast.unparse(call.func);ids.append(call_id)
                    options=options_for(callee)
                    resolutions=[dict(c, resolution=(dict(symbol=c['symbol'],status=c['status'])
                        if c['status']=='LOCAL_VALUE_REQUIRES_BINDING' else source.resolve(c['symbol']))) for c in options]
                    patch_candidates=[p for c in options for p in include_replacements(c['symbol'])]
                    # A patch may replace the caller module's imported global,
                    # while the defining module still holds the original class.
                    if isinstance(call.func,ast.Name) and callee not in shadowed:
                        patch_candidates+=include_replacements(module+'.'+callee)
                    record=dict(id=call_id,method=method_id,callee=callee,conditions=list(guards),
                        arguments=[ast.unparse(a) for a in call.args],
                        keywords={k.arg or '**':ast.unparse(k.value) for k in call.keywords},
                        source=dict(path=resolved['path'],sha256=resolved['sha256'],line=call.lineno),
                        candidates=resolutions,patch_candidates=patch_candidates,execution='STATIC_CALL_SITE_ONLY',
                        enclosing_functions=list(enclosing),closure_bindings_required=bool(enclosing))
                    if callee.startswith('self.'):
                        record['attribute_candidates']=attributes.get(callee,[])
                        if not record['attribute_candidates']:
                            record['unresolved']='INHERITED_FACTORY_OR_DYNAMIC_SELF_CALL'
                    calls.append(record);method_calls.append(call_id)
                    for option in resolutions:
                        candidate=option['resolution']
                        if candidate.get('kind')=='ClassDef' and candidate['status']=='RESOLVED_SOURCE':
                            pending.append(candidate['symbol'])
                        elif candidate.get('kind') in ('FunctionDef','AsyncFunctionDef') and candidate['status']=='RESOLVED_SOURCE':
                            summary=factory(candidate['symbol'])
                            record.setdefault('return_candidates',[]).extend(summary['candidates'])
                            for returned in summary['candidates']:
                                if returned['resolution'].get('kind')=='ClassDef':
                                    pending.append(returned['resolution']['symbol'])
                    for arg in [*call.args,*(k.value for k in call.keywords)]:
                        # Model factories often receive a decoder class rather
                        # than constructing it at this call site. Traverse that
                        # explicit class argument too; retain its branch guards
                        # and never treat discovery as proof it was selected.
                        if isinstance(arg,(ast.Name,ast.Attribute)):
                            for option in options_for(ast.unparse(arg)):
                                if option.get('status')=='LOCAL_VALUE_REQUIRES_BINDING':continue
                                target=source.resolve(option['symbol'])
                                if target.get('status')=='RESOLVED_SOURCE' and target.get('kind')=='ClassDef':
                                    record.setdefault('class_arguments',[]).append(dict(
                                        expression=ast.unparse(arg),resolution=target,
                                        conditions=list(guards)+option.get('conditions',[]),
                                        activation='CONFIGURATION_AND_FACTORY_JOIN_REQUIRED'))
                                    pending.append(target['symbol'])
                        for use in (x for x in ast.walk(arg) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)):
                            for definition in definitions.get(use.id,[]):
                                flows.append(dict(producer=definition['producer'],consumer=call_id,variable=use.id,
                                    producer_output=definition['output_path'],
                                    producer_conditions=definition['conditions'],consumer_conditions=list(guards),
                                    relation='LEXICAL_VALUE_FLOW',runtime_join_required=True,
                                    representation='UNPROVEN',lifecycle='UNPROVEN'))
                if isinstance(value,ast.Call):
                    outer=identity(value)
                    for name, output_path in target_names:
                        if name.startswith('self.'):
                            options=options_for(ast.unparse(value.func))
                            entry=dict(attribute=name,constructor=options,line=stmt.lineno,
                                       conditions=list(guards),method=method_id)
                            class_record['attributes'].append(entry);attributes.setdefault(name,[]).append(entry)
                        elif name.isidentifier():
                            # Conditional reassignment cannot kill the alternative branch.
                            item=dict(producer=outer,output_path=output_path,conditions=list(guards))
                            definitions[name]=definitions.get(name,[])+[item] if guards else [item]
                elif targets:
                    for target in targets:
                        if isinstance(target,ast.Name):
                            if isinstance(value,ast.Name):definitions[target.id]=list(definitions.get(value.id,[]))
                            elif not guards:definitions.pop(target.id,None)
                    if isinstance(value,(ast.Name,ast.Attribute)):
                        for target in targets:
                            entry=dict(target=ast.unparse(target),value=ast.unparse(value),
                                method=method_id,line=stmt.lineno,conditions=list(guards),
                                candidates=source.expand(module,ast.unparse(value)),
                                status='ALIAS_OR_CACHED_CALLABLE_BINDING_TIME_REQUIRED')
                            cached_callables.append(entry)
                for target in targets:
                    if isinstance(target,ast.Name):
                        if isinstance(value,(ast.Name,ast.Attribute)):
                            choices=options_for(ast.unparse(value))
                            local_aliases[target.id]=[dict(c,conditions=list(guards)+c['conditions']) for c in choices]
                        else:local_aliases.pop(target.id,None)
                # Syntactic writes, not inferred tensor mutations or lifetimes.
                if isinstance(stmt,(ast.Assign,ast.AnnAssign,ast.AugAssign,ast.Delete)):
                    write_targets=(stmt.targets if isinstance(stmt,(ast.Assign,ast.Delete)) else [stmt.target])
                    for target in write_targets:
                        if isinstance(target,(ast.Subscript,ast.Attribute)):
                            mutations.append(dict(method=method_id,target=ast.unparse(target),line=stmt.lineno,
                                operation=type(stmt).__name__,conditions=list(guards),
                                storage_aliasing='UNPROVEN',lifecycle='UNPROVEN'))
            class_record['methods'].append(dict(name=method.name,enclosing_functions=list(enclosing),line=method.lineno,
                signature=ast.unparse(method.args),calls=method_calls))
        classes.append(class_record)
    if pending:gaps.append(dict(reason='GRAPH_CLASS_BUDGET',remaining_symbols=sorted(set(pending)-seen)))
    return dict(schema='dcat.component-graph.v2',root=implementation,classes=classes,calls=calls,
        data_flow=flows,unresolved=gaps,source_files=dict(source.used),
        patch_candidates=replacements,unresolved_patches=patch_index.unresolved,
        custom_op_registry=patch_index.custom_ops,
        framework_protocol=patch_index.protocol,
        factory_summaries=list(factory_summaries.values()),cached_callables=cached_callables,
        mutation_sites=mutations,
        status='PARTIAL_STATIC_GRAPH',runtime_join_required=True,qualification_granted=False,
        limits=['Calls and lexical producer/consumer edges are candidates; branch activation is not assumed.',
                'Factory returns are conditional candidates; arguments, patch activation/order and cached callable timing remain unbound.',
                'Representation, storage sharing and lifetime require explicit protocol review.',
                'No inference from model names or tensor shapes.'])
