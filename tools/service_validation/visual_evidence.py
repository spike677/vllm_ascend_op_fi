"""Evidence rules for image patch sites and cold requests on isolated TP2 instances."""

import re

CONTRACTS = {
    'b3.row16.visual_compute_precision': ('patch_truncate_fp16',10),
    'b3.row17.spatial_padding': ('patch_asymmetric',1),
    'b3.row32.visual_input_quant': ('patch_input_e4m3fn',3),
    'b3.row20.visual_operand_quant': ('operand_quant',4),
    'b3.row20.image_previous': ('image_previous',1),
}
SOURCE = {
    'vllm.models.qwen4_exp.amd.model':'4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e',
    'vllm.model_executor.models.qwen3_vl':'9cd791d5359f0f0daeea46dd00adb5b79afdb28dd3eee602b529e706adb13627',
    'vllm_ascend.ops.conv':'a68d3a61e13880cb94988c29cf2702b19dc08c09f3fa89aeb1c82da7f0af9365',
    'vllm.model_executor.layers.conv':'2def9222052fd0734467e531a61b6c2996ca87693bc9b352caad0f349b2bb159',
}


def check(flag, message):
    if not flag:
        raise ValueError('VISUAL_' + message)


def digest(h):
    return isinstance(h,str) and bool(re.fullmatch('[0-9a-f]{64}',h))


VSOURCE = {
    'vllm_ascend.models.deepseek_v41.vl_model':'478009a71b95ec233610332a90cad5c8fde98d830dfe2fa5611d113a42830c6b',
    'vllm_ascend.models.deepseek_v41.vision':'b40a59a5a3bb8adf47cbcfaf024bc1d557db9dcf3ba89a519a6591f5906d9562',
}


def site_check(group, v41=False):
    check(set(group)=={'0','1'},'RANKS')
    target = group['0']['replica']
    check(target['projection']==('Linear' if v41 else 'AscendConv3dLayer') and
          target['shape']==([1024,588] if v41 else [1152,3,2,16,16])
          and target['dtype']=='torch.bfloat16' and all(digest(target[k]) for k in ('weight','bias')),
          'CONV')
    references = VSOURCE if v41 else SOURCE
    expected = dict(group=[0,1],images=1,model='v41' if v41 else 'q4',
                    operation='linear' if v41 else 'conv3d',
                    reader='vision.blocks.0.norm1' if v41 else 'visual.position_add',
                    reset='local_encoder_cache')
    legacy = 'sources' in group['0']['dispatch']
    if not legacy:
        expected['interface'] = 'patch.linear.norm1.1' if v41 else 'patch.conv3d.position_add.1'
    for key, f in group.items():
        route = dict(f['dispatch'])
        if legacy:
            measured = route.pop('sources', None)
            check('upstream' not in f and type(measured) is dict and measured.keys() == references.keys()
                  and all(map(digest, measured.values())), 'LEGACY_SOURCES')
        else:
            evidence = f.get('upstream', {})
            check(type(evidence) is dict, 'UPSTREAM')
            measured = evidence.get('measured', {})
            warnings = evidence.get('unverified', [])
            check(type(measured) is dict and measured.keys() == references.keys()
                  and all(v is None or digest(v) for v in measured.values())
                  and type(warnings) is list and all(type(k) is str for k in warnings) and sorted(warnings) ==
                  sorted(k for k in references if measured[k] != references[k]), 'UPSTREAM')
        check(f['role']=='image_patches' and f['method']==('V41Visual' if v41 else 'Q4Visual') and
              f['site']==('vision' if v41 else 'visual')+'.patch_embed.proj' and f['operands']==f['replica']==target and
              f['ownership']==dict(layout='replicated_patch',rank=int(key),ordinal=int(key)) and
              route==expected and digest(f['witness']), 'SITE')


def encoder(response):
    from fault_injection.b3.service_visual_cache import verify_drained, verify_empty
    ev = response['evidence']
    first = ev['drained']['encoder']
    end = ev['applied']['encoder']
    check(first['invalidated'] is False,'EARLY_RESET')
    check(end['invalidated'] is True and end['after']['capacity']>0, 'STALE_CACHE')
    for state, workers, review in ((first['before'], first['workers'], verify_drained),
                                   (end['before'], end['before_workers'], verify_drained),
                                   (end['after'], end['workers'], verify_empty)):
        check(all(w['stage']=='encoder_state' and
                  all(type(w.get(k)) is type(v) and w[k]==v for k,v in ev['stamp'].items())
                  for w in workers), 'CACHE_RANKS')
        review(state, workers, [0,1], 'q4')
    return end['before']['counts']['cached']


def measurement(sample,mode):
    s = sample['read']
    before,actual = s['before'],s['actual']
    spans = s['spans']
    check(s['reader']=='aten.add.Tensor' and s['changed'] and
          len(before)==len(actual)==3 and all(map(digest,before+actual+[s['output'],s['read_output']])) and
          len(s['incoming'])==len(s['applied'])==5 and s['incoming'][0]==s['patches'] and
          s['applied'][:-2]==s['incoming'][:-2] and
          (s['applied']!=s['incoming'])==(mode=='patch_asymmetric') and
          len(spans)==s['images']>0 and spans[0][0]==0 and spans[-1][1]==s['patches'] and
          all(a<b for a,b in spans) and all(x[1]==y[0] for x,y in zip(spans,spans[1:])), 'EXAMPLE')
    if mode=='operand_quant':
        check(all(a!=b for a,b in zip(actual,before)),'QUANT_OPERANDS')
    elif mode=='patch_truncate_fp16':
        check(s['effective_dtype']=='torch.float16' and before!=actual,'FP16')
    else:
        check(s['effective_dtype']=='torch.bfloat16' and before[0]!=actual[0] and
              before[1:]==actual[1:],'PRIVATE_INPUT')
    expected = [[b-2,b-1] for a,b in spans if b-a>=2] if mode=='image_previous' else []
    check(s['swaps']==expected and s['pairs']==len(expected),'PAIR')


def wave(reports,previous,requests,internal,measure):
    check(set(reports)==set(previous)=={0,1},'GROUP')
    mode,gain = CONTRACTS[internal]
    results = {}
    for rank,r in reports.items():
        prior = previous[rank]
        v,old = r['visual'],prior.get('visual',{})
        images = v['images']-old.get('images',0)
        delta = {k:n-prior.get('batches',{}).get(k,0) for k,n in r['batches'].items()}
        patches = v['patches']-old.get('patches',0)
        pairs = v['pairs']-old.get('pairs',0)
        check((r['mode'],r['gain'])==(mode,gain) and r['role']=='image_patches' and
              r['reader']=='visual.position_add' and v['images']==r['readers'] and
              not v.get('bypassed_image_encoder') and not r['first_failure'] and not r['missing']
              and not r['rejected'] and r['steps']==r['attempts']['attempts']==r['attempts']['consumed']
              and r['steps']==sum(r['batches'].values()) and not r['attempts']['failed'],'READ')
        check(images==requests and patches>=images and pairs==(images if mode=='image_previous' else 0)
              and all(n>=0 and re.fullmatch('[1-8]-(single|multi)',k) for k,n in delta.items())
              and sum(int(k.split('-')[0])*n for k,n in delta.items())==images,'VALID_IMAGES')
        check(bool(r['examples'])==measure,'MEASUREMENT')
        for sample in r['examples'].values():
            measurement(sample,mode)
        results[rank]=dict(images=images,patches=patches,pairs=pairs,
                           encoder_batch=delta,membership=r['membership_sha256'])
    check(results[0]==results[1] and reports[0]['examples']==reports[1]['examples'],'REPLICAS')
    return results

def discovery_record(doc, installed, v41=False):
    """Only read-only candidates. Never infer a reader hit from a site hash."""
    check(doc['members']==[0,1] and all(doc[k] is False for k in
          ('plugin','bindings','qualification_granted','calls_observed')), 'UNARMED')
    for key in ('identity','status','sites'):
        check([x['rank'] for x in doc[key]]==[0,1], 'WORKERS')
    check(len({x['boot'] for x in doc['identity']})==2,'UNIQUE_BOOT')
    result={}
    for identity, status, sites in zip(doc['identity'],doc['status'],doc['sites'],strict=True):
        check(identity['boot']==sites['boot']==status['boot'] and sites['ok'] and status['ok'] and
              identity['tp']==[0,1] and identity['ep']==([0,1] if v41 else None) and
              identity['profile']==('v41-tp2-ep2' if v41 else 'q4-tp2') and
              identity['eager'] and identity['async_scheduling'] is (not v41)
              and identity['prefix'] is (not v41) and identity['capacity']==(1 if v41 else 8) and not identity['measure'] and not identity['plugin'] and
              identity['software']['sha256']==installed and
              status['binding'] is None and status['trace'] is None and
              status['report']==dict(idle=True,pins=0) and set(sites['sites'])==set(CONTRACTS),
              'IDENTITY_OR_IDLE')
    for internal in CONTRACTS:
        group={str(r['rank']):r['sites'][internal] for r in doc['sites']}
        check(all('permit' not in x and x.get('reason') for x in group.values()), 'NO_TRIAL')
        reason={k:x['reason'] for k,x in group.items()}
        matched=all(v=='ValueError SERVICE_READ_ONLY' for v in reason.values())
        if matched:
            site_check(group,v41)
            check(not v41 or CONTRACTS[internal][0]!='patch_asymmetric','LINEAR')
        result[internal]=dict(matched=matched, reason=reason,
                              site=[x.get('site') for x in group.values()],
                              witnesses=[x.get('witness') for x in group.values()])
    return result


def read_only(folder,data,hashes,info):
    import json
    from hashlib import sha256
    from zipfile import ZipFile

    def load(key):
        return json.loads(data[key+'.json'])

    def digest(b):
        return sha256(b).hexdigest()

    pre=load('check/precheck')
    done=load('device/completed')
    src=folder/'in'
    evidence=load('in/inputs')
    check(all(digest((src/name).read_bytes())==s for name,s in evidence.items()), 'SEALED')
    profile=json.loads((src/'profile.json').read_bytes())
    v41=profile['model']=='v41'
    check(profile['operation']=='image-discovery' and profile['model'] in ('q4','v41'),'MODEL')
    check(pre['argv']==done['argv'] and pre['argv'][-4:]==['--worker-extension-cls',
          'dcatpfi_tools.service_discovery.ReadOnlyWorker','--middleware',
          'dcatpfi_tools.service_discovery.Discovery'] and done['discovery'] is True and
          done['trial'] is done['plugin'] is done['qualification_granted'] is False and
          'dcatpfi_service' not in pre['framework_plugins'] and pre['expected_sources']==(VSOURCE if v41 else SOURCE) and
          info['guard_ended'] and info['release']['removed'] and info['release']['reason']=='completed'
          and info['device']['result']=='FINISHED' and info['device']['image']==info['check']['image'],
          'RELEASE_OR_PROTOCOL')
    doc=load('device/discovery-startup')
    start=discovery_record(doc,info['installed']['sha256'],v41)
    with ZipFile(src/info['build']['wheel']) as wheel:
        files={k:digest(wheel.read(k)) for k in wheel.namelist() if k.endswith('.py')}
    for ident in doc['identity']:
        software=ident['software']
        check(software['version']==info['installed']['version'] and 'site-packages' in software['root']
              and all(files.get(p)==h for p,h in software['loaded'].items()) and
              all(p in software['loaded'] for p in ('dcatpfi_tools/service_discovery.py',
                  'fault_injection/b3/service_worker.py','fault_injection/b3/service_catalogue.py')),
              'INSTALLED_IDENTITY')
    early = pre.get('final') == 'before_stop'
    check(done.get('final') == pre.get('final') and pre.get('final') in (None,'before_stop'),
          'FINAL_MODE')
    if early:
        startup = hashes['device/discovery-startup.json']
        end = load('device/discovery-final')
        check(hashes.get('device/request-final-'+startup) == digest(b'') and
              end.get('phase') == 'before_stop' and end.get('startup_sha256') == startup and
              'device/discovery-shutdown.json' not in hashes and 'error' not in end,
              'FINAL_MARKER')
    else:
        end=load('device/discovery-shutdown') if 'device/discovery-shutdown.json' in data else {'error':'MISSING'}
    if 'error' not in end:
        check(discovery_record(end,info['installed']['sha256'],v41)==start and
              doc['identity']==end['identity'],'BOOT_OR_TARGET_CHANGED')
    return dict(candidates=start,workers=[dict(rank=r['rank'],version=r['software']['version'],
                 implementation=r['software']['sha256']) for r in doc['identity']],
                no_control=True,observed_calls=False,trial=False,qualification_granted=False,
                idle_on_shutdown=not early and 'error' not in end,shutdown_problem=end.get('error'),
                idle_before_stop=early and 'error' not in end,
                encoder_start=[r.get('encoder') for r in doc['status']],
                encoder_end=[r.get('encoder') for r in end.get('status',[])],
                **image_waves(data, hashes, pre, done, src, v41))


def image_waves(data, hashes, pre, done, src, v41=False):
    """Replay the ordinary request and reply bytes, independent of parallel layout."""
    from hashlib import sha256
    import json
    import base64
    from visual_cases import request
    fixtures=json.loads((src/'images.json').read_bytes())
    check(len(fixtures)==len(pre['images'])==7 and all(
        sha256(base64.b64decode(pic['base64'],validate=True)).hexdigest()==pic['sha256']==expected
        for pic,expected in zip(fixtures,pre['images'],strict=True)), 'IMAGE_INPUTS')
    ids=set()
    waves=[]
    plan=([[0],[1],[2],[2]] if v41 else [[0],[1],[2,3],[4,5,6],[4,5,6]])
    check(len(done['waves'])==len(plan),'COUNT')
    for k,indices in enumerate(plan):
        name='device/image-wave-'+str(k)
        wave=json.loads(data[name+'.json'])
        check(len(wave['wire'])==len(indices)==done['waves'][k],'WIRE')
        for rec,i in zip(wave['wire'],indices,strict=True):
            raw=name+'-image-'+str(i)+'.raw'
            ans=json.loads(data[raw])
            choice,=ans['choices']
            check(sha256(json.dumps(request(fixtures[i],4)).encode()).hexdigest()==rec['request_sha256']
                  and ans.get('prompt_token_ids')==rec.get('prompt_token_ids'),'REQUEST_BYTES')
            check(hashes[raw]==rec['reply_sha256'] and rec['image']==pre['images'][i] and
                  ans['id']==rec['id'] and rec['id'] not in ids and rec['usage']==ans['usage'] and
                  choice['index']==0 and choice['token_ids']==rec['tokens'] and
                  len(rec['tokens'])==ans['usage']['completion_tokens']==4 and
                  ans['usage']['prompt_tokens']>0 and rec['ended']>rec['started'], 'WIRE_MATCH')
            ids.add(rec['id'])
        check(wave['tokens']==[r['tokens'] for r in wave['wire']] and
              wave['prompts']==[r['request_sha256'] for r in wave['wire']],'REQUEST_ORDER')
        waves.append(wave)
    check(len(set(pre['images']))==7 and waves[-2]['prompts']==waves[-1]['prompts']
          and done['repeat_tokens_equal']==(waves[-2]['tokens']==waves[-1]['tokens']),'REPEAT')
    return dict(response_count=len(ids),unique_images=len({j for indices in plan for j in indices}),
                preprocessing=pre.get('preprocessing'),repeat_tokens_equal=done['repeat_tokens_equal'],
                inputs=sha256((src/'images.json').read_bytes()).hexdigest(),
                request_counts=done['waves'],overlap=[x['overlap'] for x in waves],
                usage=[[r['usage'] for r in x['wire']] for x in waves])
