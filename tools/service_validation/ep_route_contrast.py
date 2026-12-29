"""Compare logical choices in two reviewed routes before any autoregressive feedback.

The overflow control does not modify scores, selected IDs, or dispatch. Its
intervention is downstream of this selector. It is not an OFF inference.
"""
import json
from pathlib import Path
from .dedicated_review import require
from .qsa_producer_review import _archive, review, sha


def prefill(sample, group):
    """Single in-flight request, full prompt at layer zero, one source per DP."""
    first=group[0]
    usage=sample['response']['usage']
    n=usage['prompt_tokens']
    require((usage.get('prompt_tokens_details') or {}).get('cached_tokens')==0,'PROMPT_CACHE')
    counts=first['valid_by_engine']
    require(n>1 and sorted(counts)==[0,n] and first['valid_rows']==n and
            first['layer']==0 and first['branch']=='AllGather','PROMPT_SPAN')
    start=counts.index(n)*first['extent']
    seen=[]
    for member in group:
        source=[x for x in member['source'] if x is not None]
        if not source:
            continue
        require(len(source)==n and len({x[0] for x in source})==1 and
                all(x[1:]==[0,i,member['score_rows'][start+i]] for i,x in enumerate(source)),
                'PROMPT_POSITIONS')
        seen.append(source[0][0])
    require(len(seen)==len(first['tp']) and len(set(seen))==1,'PROMPT_MEMBERS')
    return dict(prompt=sample['input_sha256'], index=sample['index'], n=n,
                engine=counts.index(n), extent=first['extent'], request=seen[0],
                members=[(x['run'],x['rank'],x['boot'],x['tp'],x['column'],x['ep']) for x in group],
                before=first['before_scores'], rows=first['score_rows'][start:start+n],
                operand=first['selector_input'], selected=first['ids'][start:start+n],
                weights=first['selected_weights'],step=first['step'])


def contrast(control, treatment):
    require(control['before']==control['operand'],'CONTROL_CHANGED')
    require(control['members']==treatment['members'] and control['request']!=treatment['request'],
            'INSTANCE_OR_REQUEST')
    for reason,keys in [('INPUT',('prompt','index','n')),('SCHEDULE',('engine','extent')),
                        ('GATE',('before','rows'))]:
        if any(control[k]!=treatment[k] for k in keys):
            return dict(comparable=False,reason=reason)
    if treatment['operand']==treatment['before']:
        return dict(comparable=False,reason='UNCHANGED_SCORES')
    change=[]
    reorder=[]
    for i,(a,b) in enumerate(zip(control['selected'],treatment['selected'],strict=True)):
        require(len(a)==len(set(a))==len(b)==len(set(b))>0,'LOGICAL_IDS')
        if set(a)!=set(b):
            change.append(dict(position=i,lost=sorted(set(a)-set(b)),gained=sorted(set(b)-set(a))))
        elif a!=b:
            reorder.append(i)
    return dict(comparable=True, membership=len(change), order_only=len(reorder),
                unchanged=control['n']-len(change)-len(reorder),
                examples=change[:3], order_examples=reorder[:3],
                weights_differ=control['weights']!=treatment['weights'],
                membership_observed=bool(change))


def _candidate(doc,label,cycle,i):
    sample,=doc(f'{label}-wave-{i}')
    replies=doc(f'{label}-query-{i}')['ranks']
    steps=[r['value']['report']['records'][cycle['waves'][i]['before_steps']:] for r in replies]
    current=next(group for group in zip(*steps,strict=True) if group[0]['valid_rows'])
    return prefill(sample,current)


def replay(folder):
    from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    audit=review(folder)
    require(set(audit['dual_pass'])=={OVERFLOW_NAME,ROUTING_NAME} and len(audit['cycles'])==4,
            'ROUTE_PAIR_NOT_REVIEWED')
    raw=(folder/'evidence.tar.gz').read_bytes()
    require(sha(raw)==audit['archive'],'CONTRAST_ARCHIVE')
    comparisons=[]
    with _archive(raw) as tg:
        def doc(k):
            return json.loads(tg.extractfile('device/'+k+'.json').read())
        for program in ('dcat','dcatpfi-registry'):
            cycles={c['variant']:c for c in audit['cycles'] if c['program']==program}
            control,treatment=(cycles[n] for n in (OVERFLOW_NAME,ROUTING_NAME))
            # The newer paired protocol submits B1 only in its first wave.
            # Never collapse multiple HTTP replies to one arbitrary choice.
            for i in ((0,) if 'route_waves' in audit else (0,1)):
                row=dict(program=program,wave=i,generations=[control['generation'],treatment['generation']])
                pair=[]
                for c in (control,treatment):
                    label=('dcat-' if program=='dcat' else 'cfe-')+c['public'].split('.')[-1]
                    try:
                        pair.append(_candidate(doc,label,c,i))
                    except ValueError as e:
                        if str(e) not in ('PROMPT_SPAN','PROMPT_POSITIONS','PROMPT_CACHE'):
                            raise
                        row.update(comparable=False,reason=str(e),excluded=label)
                        break
                else:
                    row.update(contrast(*pair),steps=[x['step'] for x in pair],
                               engines=[x['engine'] for x in pair],lengths=[x['n'] for x in pair],
                               prompts=[x['prompt'] for x in pair],gate=[x['before'] for x in pair],
                               operands=[x['operand'] for x in pair])
                comparisons.append(row)
    return dict(tool=sha(Path(__file__).read_bytes()),archive=audit['archive'],wheel=audit['wheel'],
                scope='first active step, single complete prefill, layer zero, same program',
                control='unmodified selector upstream of the overflow intervention',
                off_control=False, output_attribution=False, qualification_granted=False,
                comparisons=comparisons)


def first_layer_pair(doc, cycles, members):
    """After full route replay, contrast only the first single-request wave.

    Overflow leaves the selector untouched at layer 0. It is already a fault
    downstream, so later layers, decoded answers and OFF are not controls.
    """
    from .ep_route_review import layer_records
    from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    require([c['variant'] for c in cycles] == [OVERFLOW_NAME, ROUTING_NAME]
            and cycles[0]['paths'] == cycles[1]['paths'] and cycles[0]['paths']
            and cycles[0]['program'] == cycles[1]['program']
            and cycles[0]['generation'] < cycles[1]['generation'], 'SELECTOR_PAIR')
    program = cycles[0]['program']
    require(program in ('dcat', 'dcatpfi-registry'), 'SELECTOR_PROGRAM')
    row = dict(program=program, wave=0, layer=0,
               generations=[c['generation'] for c in cycles],
               off_control=False, output_attribution=False)
    pair = []
    for c in cycles:
        label = ('dcat-' if program == 'dcat' else 'cfe-') + c['public'].split('.')[-1]
        sample, = doc(label + '-wave-0')
        replies = doc(label + '-query-0')['ranks']
        require(tuple(r['rank'] for r in replies) == tuple(members), 'SELECTOR_MEMBERS')
        reports = {r['rank']: r['value']['report'] for r in replies}
        _, visits = next(layer_records(reports, c['paths']))
        steps = zip(*(visits[r]['records'] for r in members), strict=True)
        group = next((g for g in steps if g[0]['valid_rows']), None)
        require(group and all(rec['rank'] == rank and rec['name'] == c['variant']
                              and all(rec[key] == group[0][key] for key in (
                                  'step', 'layer', 'branch', 'valid_rows', 'valid_by_engine',
                                  'extent', 'score_rows', 'before_scores', 'selector_input',
                                  'ids', 'selected_weights'))
                              for rank, rec in zip(members, group, strict=True)), 'SELECTOR_PEERS')
        try:
            pair.append(prefill(sample, group))
        except ValueError as exc:
            if str(exc) not in ('PROMPT_SPAN', 'PROMPT_POSITIONS', 'PROMPT_CACHE'):
                raise
            return dict(row, comparable=False, reason=str(exc), excluded=label)
    return dict(row, **contrast(*pair), engines=[x['engine'] for x in pair],
                positions=[x['n'] for x in pair], prompts=[x['prompt'] for x in pair],
                original=[x['before'] for x in pair], operands=[x['operand'] for x in pair])
