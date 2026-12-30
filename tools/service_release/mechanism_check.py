"""Build-time provenance for the shipping wheel. No model imports or grants."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile


def require(ok,reason):
    if not ok:
        raise ValueError('MECHANISM_'+reason)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode()).hexdigest()


def original_rows(causal,source):
    """Keep the reviewed distinction between original, missing and conflicting facts."""
    require(sha256(source).hexdigest()==causal['source_sha256'],'SOURCE_DRIFT')
    def ordered(rows):
        require([r['row'] for r in rows]==list(range(1,42))
                and all(type(r['row']) is int for r in rows),'ROW_SET')
        return rows
    rows=ordered(causal['rows'])
    for ref,row in zip(ordered(json.loads(source)['contracts']),rows,strict=True):
        require(row['source']=={k:ref[k] for k in ('reference_fault','reference_status',
                'reference_excerpt','historical_related_rows')},'REFERENCE')
        for key,fields in (
            ('principle',('trigger','prior_normal','prior_rule','fault_edge','prior_invariants',
                          'named_parameters_and_limits','prior_limit')),
            ('semantic_site',('producer','first_and_later_consumers','natural_scope',
                              'admission_and_checks','historical_difference'))):
            require(all(isinstance(row[key].get(k),str) and row[key][k].strip()
                        for k in fields),'MISSING_'+key)
        require(set(row['prior_bindings'])=={'q4','v41'} and
                all(row['prior_bindings'][m]['limits'] for m in ('q4','v41')),'BINDING_SCOPE')
    return rows


def edge_map(model,rows,descriptors,plans,trace,quant):
    """Join by public variant, never by the best historical result for a row."""
    seen=set()
    if __package__:
        from tools.service_validation.implementation_map import analysis,reviewed_attributes
    else:
        from implementation_map import analysis,reviewed_attributes
    labels=reviewed_attributes()
    by_row={r['row']:[] for r in rows}
    for name,desc in descriptors.items():
        public=desc['public']
        row=desc['row']
        mode=desc['mode']
        require(public not in seen and name==desc['name'] and type(row) is int and
                row in by_row and mode in plans,'COMMAND_IDENTITY')
        seen.add(public)
        plan=plans[mode]
        funcs=trace.references(plan.compute)
        common=trace.references(plan.shared)
        local=trace.references(getattr(plan,model))
        require((funcs or local) and (common or local) and desc['consumer'] and
                desc['consumer_role'] and desc['semantic_version'],'UNRESOLVED_SITE')
        stage=dict(name=name,public=public,semantic_version=desc['semantic_version'],
                   mode=mode,descriptor=digest(desc),calculation=funcs,shared_adapter=common,
                   **analysis(model,desc),
                   model_adapter=local,consumer_role=desc['consumer_role'],
                   declared_reader=desc['consumer'],reuse=plan.reuse)
        if name in quant:
            entry,edge=quant[name]
            require(public==entry['public'] and entry['row']==row and mode==entry['mode'] and
                    stage['primitive_id']==edge['primitive'] and
                    entry['unit']==edge['unit'] and edge['version']==stage['semantic_version']
                    and edge['computation']==desc['relation'] and edge['invariant']==desc['invariant']
                    and edge['parameter']==dict(value=desc['gain'],type=type(desc['gain']).__name__),
                    'QUANT_RELATION')
            stage['edge']=digest(edge)
        by_row[row].append(stage)
    require(set(quant)<=descriptors.keys(),'QUANT_COMMANDS')
    from fault_injection.b3.catalogue import AUGUST_TITLES
    # Legacy reference digests identify the frozen B.3 inputs by their original
    # positions. The August title and the installed variants govern public rows.
    return [dict(row=r['row'],title=AUGUST_TITLES[r['row']],reference_table='legacy_b3',attributes=[labels[r['row']]],original=digest(r['source']),
                 binding_limits=r['prior_bindings'][model]['limits'],principle=digest(r['principle']),
                 semantic_site=digest(r['semantic_site']),historical_binding=digest(r['prior_bindings'][model]),
                 variants=by_row[r['row']],status='catalogue_only' if by_row[r['row']] else 'no_catalogue_variant')
            for r in rows]


def expert_links(trace,packed):
    # Separate the source calculation, packing, writer, observer and group review.
    # This is not a proof that the caller has obtained an operational permit.
    from dcatpfi_tools.b3_public_names import (
        RESIDENT_CODES, RESIDENT_SCALES, command_catalogue, resident_entry, service_public_names,
    )
    from fault_injection.b3.service_quant_roles import W4_CODE
    codes,packed_meta=resident_entry(RESIDENT_CODES)
    scales,scale_meta=resident_entry(RESIDENT_SCALES)
    require(packed_meta['internal_name']==W4_CODE and packed_meta['source_rows']==[2]
            and packed_meta['dedicated_only'] is True and codes not in service_public_names()
            and scale_meta['internal_name']=='b3.row21.weight_scale_corruption'
            and scale_meta['source_rows']==[21] and scales!=codes,'COLUMN_COMMANDS')
    for command,meta in ((codes,packed_meta),(scales,scale_meta)):
        require(command_catalogue({command})=={command:meta},'COLUMN_NAME_BINDING')
    held=trace.references('~entry:run ~dedicated_worker:scope ~dedicated_worker:dcat_service '
        '~dedicated_worker:dcat_visual_step ~control:site_recipe '
        '~dedicated:PairedControl.command ~ep_resident:description ~ep_resident:review_sites '
        '~ep_resident:Resident.guard ~ep_resident:Resident.enable ~ep_resident:Resident.step '
        '~ep_resident:commit_columns ~ep_commit:ColumnCommit.prepare ~ep_commit:ColumnCommit.wrote '
        '~ep_commit:ColumnCommit.attached ~ep_gather_step:ColumnReaders.activate '
        '~ep_column_call:ColumnSession.selector ~ep_column_call:ColumnSession.before '
        '~ep_column_call:ColumnSession.after ~ep_column_call:ColumnSession.finish '
        '~ep_column_call:reconcile_columns ~ep_commit:ColumnCommit.consumed ~ep_resident:summarize '
        '~ep_resident:capture_resident ~ep_wire:_resident_reports expert_layers:encode_frame '
        '~ep_resident:Resident.stop ~ep_commit:ColumnCommit.stopped ~dedicated:PairedControl.terminal_columns '
        '~resident_recheck:verify_origin ~resident_recheck:compare_start '
        '~dedicated_worker:dcat_resident_readback ~resident_recheck:read_worker '
        'expert_scale_write:read_originals ~resident_recheck:checked_fields')
    common=trace.references('expert_domain:proposal_spec expert_domain:inspect_owner '
        'expert_scale_write:OwnerWrites.install expert_scale_write:OwnerWrites.verify '
        'expert_scale_write:OwnerWrites.observe expert_ownership:operand_slots '
        'expert_exchange:step ~replica_target:ExpertWriteGroup.reconcile_step')
    gather=trace.references('~ep_gather_step:from_v2 ~ep_gather_step:schedule '
        '~ep_gather_step:GatherStep.selection ~ep_scale:GatherReads.dispatch '
        '~ep_gather_step:GatherStep.before_projection ~ep_scale:GatherReads.gmm '
        '~ep_scale:GatherReads.unpermute ~ep_scale:GatherReads.combine '
        '~ep_gather_return:GatherReturn.before_scatter ~ep_gather_return:GatherReturn.after_scatter '
        '~ep_gather_return:GatherReturn.before_tp_sum ~ep_gather_return:GatherReturn.after_tp_sum '
        '~ep_gather_step:GatherStep.returned ~ep_gather_step:_checked_columns '
        '~ep_gather_return:check_sum ~ep_gather_return:check_returns '
        '~replica_target:ExpertWriteGroup.reconcile_gather_calls ~ep_gather_step:review')
    columns=trace.references('expert_binding:Inventory.__init__ expert_replica:whole_expert '
        'expert_replica:describe ~replica_target:ExpertWriteGroup.column_placement '
        '~ep_gather_step:ColumnReaders.__init__ ~ep_gather_step:ColumnReaders.applied '
        '~ep_gather_step:ColumnReaders.begin ~ep_gather_step:ColumnReaders.complete '
        '~ep_gather_step:ColumnReaders.stop ~replica_target:ExpertWriteGroup.stopped')
    routed_first=trace.references('~ep_gather_return:GatherReturn.before_shared_gather '
        '~ep_gather_return:GatherReturn.after_shared_gather ~ep_gather_return:GatherReturn.before_routed_sum '
        '~ep_gather_return:GatherReturn.after_routed_sum ~ep_gather_return:GatherReturn.shared_join '
        '~ep_gather_return:check_shared_gather')
    return dict(common=common,non_sp_w4_observer=gather,whole_expert_columns=columns,
        replicated_shared_routed_first=routed_first,
        dedicated=dict(scope='all_routed_w4_only',recovery='RESTART_REQUIRED',online_clean=False,
                       authorization_required=True,qualification_granted=False,functions=held),
        packed_code=dict(public=None,semantic=packed,dedicated_command=codes,task=RESIDENT_CODES,
        descriptor=trace.references('~ep_resident:packed_recipe quant_roles:signed_offset'),
        computation=trace.references('!primitives:offset_signed_codes expert_encoding:packed_i4_offset '
            'persistent_write:Offset.target persistent_write:translate_codes'),
        writer=trace.references('expert_scale_write:CodeWrite._apply expert_code_write:install')),
        weight_scale=dict(dedicated_command=scales,task=RESIDENT_SCALES,
            calculation=trace.references('!primitives:expand_peak expert_encoding:peak_target'),
            placement=trace.references('expert_domain:Domain.scale_targets expert_domain:Domain.scale_parts '
                'expert_w8:targets expert_encoding:scale_floats expert_encoding:scale_words'),
            writer=trace.references('expert_scale_write:ScaleWrite._apply')),
        actual_dispatch=None,consumption=None,recovery=None,write_authorized=False)


def inspect(wheel,causal,source):
    # The parent passes a verified, reproducible archive in a fresh interpreter.
    # Neither the checkout nor its environment may supply a runtime dependency.
    from contract_trace import product
    from implementation_map import Index,locations,REVIEW,SECONDARY
    from fault_injection.b3 import service_catalogue,service_projection_plan as plan
    from fault_injection.b3.service_quant_roles import W4_CODE,EDGES,semantics
    from dcatpfi_tools.b3_public_names import service_public_names
    rows=original_rows(json.loads(causal),source)
    catalogue=product()
    commands=service_public_names()
    plans=locations()
    require(set(plans)=={x['mode'] for model in catalogue.values() for x in model.values()},'MODE_SET')
    with ZipFile(wheel) as archive:
        root=wheel.parent.parent
        index=Index(root,archive)
        manifest=plan.validate(json.loads(archive.read('fault_injection/b3/projection_targets.json')))
        quant={x['name']:(x,semantics(x['name'])) for x in manifest['contracts']}
        require(len(quant)==len(EDGES)==len(manifest['contracts']) and
                len({e['primitive'] for _,e in quant.values()})==len(quant),'QUANT_SET')
        require(W4_CODE not in service_catalogue.CONTRACTS and
                all(c['internal_name']!=W4_CODE for c in commands.values()),'PACKED_PUBLIC')
        report={}
        for model,descriptors in catalogue.items():
            require(all(d['row'] in commands[d['public']]['source_rows'] for d in descriptors.values()),
                    'PUBLIC_ROW')
            require(set(REVIEW)<={d['public'] for d in descriptors.values()} and
                    set(SECONDARY)<=plans.keys(),'ANALYSIS_STALE')
            report[model]=edge_map(model,rows,descriptors,plans,index,quant)
        expert=expert_links(index,semantics(W4_CODE))
        require(expert['packed_code']['semantic']['encoding_bits']==4 and
                [e['encoding_bits'] for _,e in quant.values() if e['unit']=='persistent_weight']==[8],
                'QUANT_CODE_WIDTH')
        for name,module in tuple(sys.modules.items()):
            if name.split('.')[0] in ('fault_injection','dcatpfi_tools'):
                require(Path(module.__file__).is_relative_to(wheel),'FOREIGN_MODULE')
        return dict(schema=1,scope='build_sources_only',qualification_granted=False,
                    wheel=sha256(wheel.read_bytes()).hexdigest(),inputs=sha256(causal).hexdigest(),
                    original=sha256(source).hexdigest(),functions=index.functions,
                    projection_edges={n:v for n,(_,v) in quant.items()},
                    expert_links=expert,models=report)


if __name__=='__main__':
    archive,inputs,contracts=map(lambda s:Path(s).resolve(strict=True),sys.argv[1:])
    require(sys.flags.isolated and sys.flags.no_site,'ISOLATION')
    sys.path[:0]=[str(archive),str(Path(__file__).resolve().parents[1]/'service_validation')]
    print(json.dumps(inspect(archive,inputs.read_bytes(),contracts.read_bytes()),sort_keys=True))
