"""Explain all 67 internal identities behind the 65 fixed public commands."""
import hashlib,json,pathlib,sys,os

ALIASES={'b3.row16.visual_compute_precision','b3.row32.visual_compute_precision','b3.row20.visual_operand_cast'}


def mapping(public,recipes,recipe_function,vision_source):
    seen=[];result=[]
    for name,meta in public.items():
        primary=meta['internal_name'];entries=[];canonical,_=recipe_function(primary)
        for internal in meta['internal_names']:
            definition,sha=recipe_function(internal);seen.append(internal)
            basis='direct_public_route' if internal==primary else 'reviewed_visual_alias'
            if internal!=primary:
                if name!='vision.compute_precision' or set(meta['internal_names'])!=ALIASES:
                    raise ValueError('UNREVIEWED_PUBLIC_ALIAS')
                def normalized(d):
                    d={k:v for k,v in d.items() if k not in ('name','row')}
                    if d.get('handler') in ('compute_precision','operand_cast'):d['handler']='compute_precision'
                    return d
                if normalized(definition)!=normalized(canonical):raise ValueError('VISUAL_ALIAS_PARAMETER_DRIFT')
            entries.append(dict(internal_name=internal,recipe_sha256=sha,parameters=definition,evidence_basis=basis,
                actual_command_route=primary,separate_a2_command=internal==primary,
                implementation_file='fault_injection/b3/vision.py' if internal in ALIASES else None,
                implementation_sha256=hashlib.sha256(vision_source).hexdigest() if internal in ALIASES else None,
                equivalence_reason='same Conv3d object, same FP16 mantissa-zero operand branch; row/name are metadata' if internal in ALIASES else None))
        result.append(dict(public_name=name,canonical_internal=primary,internal=entries))
    if len(public)!=65 or len(seen)!=67 or len(set(seen))!=67 or set(seen)!=set(recipes):raise ValueError('PUBLIC_65_INTERNAL_67_COVERAGE')
    return dict(public_count=65,internal_count=67,records=result,qualification_granted=False,
        visual_condition='runtime target path/object, source SHA and canonical acceptance evidence must also pass')


if __name__=='__main__':
    root=pathlib.Path(sys.argv[1]).resolve();sys.path[:0]=[str(root),str(root/'src')]
    if os.name=='nt':
        native=pathlib.Path(r'C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\jxrlib\jxrlib\bin')
        dll_handle=os.add_dll_directory(str(native)) if native.exists() else None
    from dcatpfi_tools.b3_public_names import PUBLIC
    from fault_injection.b3.recipes import RECIPES,recipe
    result=mapping(PUBLIC,RECIPES,recipe,(root/'fault_injection/b3/vision.py').read_bytes())
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(public=result['public_count'],internal=result['internal_count'])))
