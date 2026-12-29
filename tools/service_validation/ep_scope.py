"""Join installed Q4 recipe contracts and four read-only service views by boot."""
import json

from fault_injection.b3.service_catalogue import describe
from fault_injection.b3.service_worker import RECIPES
from ep_observation_review import boot_map
from replica_archive import check, digest


def snapshot(view, run, boots, engines, expected):
    check(all(view.get(k) is False for k in ('control_enabled','qualification_granted',
              'plugin','bindings')) and len(view['sites']) == len(boots), 'EP_SITE_MODE')
    out = {}
    for row in view['sites']:
        rank = row['rank']
        check(type(rank) is int and rank in boots and rank not in out and
              row['boot']==boots[rank] and row['run']==run and row['stage']=='resolve'
              and row['ok'] is True and type(row['engine']) is int and
              row['engine']==engines[rank] and set(row['sites'])==set(expected), 'EP_SITE_ID')
        entries = {}
        for name, entry in row['sites'].items():
            possible = entry.get('candidate_only', False)
            check(type(possible) is bool and 'permit' not in entry and entry.get('reason')
                  and (not possible or (entry.get('site') and entry.get('witness')
                  and entry['reason']=='DP2_READ_ONLY')), 'EP_SITE_RESULT')
            entries[name] = dict(candidate=possible, reason=entry['reason'], site=entry.get('site'),
                                 witness=entry.get('witness'))
        out[rank] = entries
    return out


def manifest(files, report, baseline):
    """Reuse only reviewed mappings with exact row, semantic, adapter and reader matches."""
    boots = boot_map(report['census'])
    apis = report['census']['apis']
    check(len(apis)==len(set(apis))==2 and report['census']['profile']=='q4' and
          report['census']['width']==1 and list(range(1,42))==[r['row'] for r in baseline],
          'EP_MATRIX_SCOPE')
    engines = {w['rank']:w['engine'] for w in report['workers']}
    phases = {}
    for phase in ('startup','final'):
        views = []
        for api in apis:
            name = f"device/{report['run']}-api-{api}/discovery-{phase}.json"
            check(digest(files[name])==report['receipt_sha256'][name], 'EP_SITE_RECEIPT')
            view = json.loads(files[name])
            check(view['frontend']['api_index']==api and view['phase']==
                  ('startup' if phase=='startup' else 'before_stop'), 'EP_SITE_PHASE')
            views.append(snapshot(view, report['run'], boots, engines, RECIPES))
        check(views[0]==views[1], 'EP_SITE_DIFFERENCE')
        phases[phase] = views[0]
    rows, seen = [], set()
    for group in baseline:
        results = []
        for old in group['variants']:
            name = old['recipe']
            spec = describe(name,'q4')
            check(name not in seen and (group['row'],old['version'],old['adapter'],old['reader'])
                  ==(spec['row'],spec['semantic_version'],spec['adapter_version'],spec['consumer']),
                  'EP_MATRIX_DRIFT')
            seen.add(name)
            history = {p:{str(i):entries[name] for i,entries in views.items()} for p,views in phases.items()}
            results.append(dict(name=old['name'],recipe=name,version=spec['semantic_version'],
                                adapter=spec['adapter_version'],reader=spec['consumer'],history=history,
                                bound=False, injected=False, qualification_granted=False))
        rows.append(dict(row=group['row'],variants=results))
    check(seen==set(RECIPES), 'EP_MATRIX_MISSING')
    return dict(run=report['run'],archive=report['archive'],wheel=report['wheel'],
                rows=rows, total_variants=len(seen), control=False, qualification_granted=False)
