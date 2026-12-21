"""Logical scope for persistent projections. Use only a pinned release inventory.

One count per checkpoint component, not per rank, activation or writer. The
installation report covers references, never the result of a trial.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass

from .environment import fingerprint
from .service_projection_plan import check


def check_ranges(regions):
    """Check local half-open backing ranges. Distinct bases can still overlap.

    Non-writers may share storage. Keep both high-water marks so a short
    protected view cannot hide an overlap with an earlier, longer view.
    """
    ends = {}
    for device, start, size, writer in sorted(regions):
        stop, written = ends.get(device, (0, 0))
        check(start >= (stop if writer else written), 'PERSISTENT_RANGE_ALIAS')
        ends[device] = max(stop, start+size), start+size if writer else written


def check_write_scope(pins, writers):
    """Compare selected fields to all pinned roles, including omitted layers.

    Per-module checks own exact aliases (e.g. verified MegaMoE slot views).
    Collapse identical ranges only within that owner, never across layers.
    """
    regions = {}
    for owner, pin in pins.items():
        for label, _, layout in pin.pointers:
            if layout[2]:
                key = owner, layout[:3]
                regions[key] = regions.get(key, False) or (owner,label) in writers
    check_ranges((*span, writable) for (_,span),writable in regions.items())


@dataclass(frozen=True)
class Position:
    role: str
    layer: int
    encoding: str
    experts: int
    components: tuple
    readers: tuple

    @property
    def size(self):
        return self.experts * len(self.components)


def positions(plan):
    """Expand the same approved families for full and explicit local selection."""
    out = {}
    for f in plan['families']:
        experts = f['experts']
        components = tuple(f['components'])
        readers = tuple(f['readers'])
        check(type(experts) is int and experts > 0 and components and readers
              and len(components) == len(set(components))
              and f['format'] in ('W4A8_DYNAMIC', 'W8A8_DYNAMIC'), 'PERSISTENT_FORMAT')
        count = 0
        for layer in f['layers']:
            key = (f['role'], layer)
            check(type(layer) is int and 0 <= layer < plan['geometry']['num_hidden_layers']
                  and key not in out, 'PERSISTENT_POSITION')
            out[key] = Position(*key, f['format'], experts, components, readers)
            count += out[key].size
        check(count == f['weights'], 'PERSISTENT_COMPONENTS')
    check(out and sum(p.size for p in out.values()) == plan['dynamic_weights'],
          'PERSISTENT_DENOMINATOR')
    return out


def _writers(rows, expected):
    """Only the reviewed QSA fourth slice may share a linear module path."""
    seen = set()
    paths = defaultdict(list)
    missing = []
    for row in rows:
        key = row['role'],row['layer']
        check(type(key[1]) is int and key in expected and key not in seen, 'PERSISTENT_ROLE')
        seen.add(key)
        if 'path' in row:
            check(type(row['path']) is str and row['path'], 'PERSISTENT_PATH')
            paths[row['path']].append(row)
        else:
            missing.append(dict(role=key[0],layer=key[1],reason=row['reason']))
    check(seen == set(expected), 'PERSISTENT_INCOMPLETE')
    fused = 0
    for items in paths.values():
        if len(items) == 1 and items[0].get('fused_widths') is None:
            continue
        widths = items[0].get('fused_widths')
        check(len(items) == 2 and {i['role'] for i in items} == {'qkv','qsa_index'}
              and items[0]['layer'] == items[1]['layer']
              and type(widths) in (list,tuple) and len(widths) == 2
              and all(type(n) is int and n > 0 for n in widths)
              and all(i.get('fused_widths') == widths for i in items), 'PERSISTENT_FUSION')
        fused += 1
    return dict(modules=len(paths),joint_projections=fused,missing=missing)


def coverage(model, members, inventory, manifest, doc):
    """Reconcile the ordered world supplied by the existing DP census."""
    check(members and all(type(r) is int and r >= 0 for r in members)
          and len(set(members)) == len(members) and set(members) == set(inventory),
          'PERSISTENT_MEMBERS')
    ordered = [inventory[r] for r in members]
    scope = ordered[0]['scope']
    candidates = list(doc['models'].values()) + list(doc.get('development',{}).values())
    matches = [p for p in candidates if p['model'] == model and p['scope'] == scope]
    check(len(matches) == 1, 'PERSISTENT_ARTIFACT')
    plan, = matches
    expected = positions(plan)
    selection = fingerprint(dict(plan=manifest,profile=model,scope=scope,roles=sorted(expected)))
    check(all(row['selection'] == selection and row['manifest'] == manifest and row['scope'] == scope
              for row in ordered) and len({r['binding'] for r in ordered}) == len(members),
          'PERSISTENT_IDENTITY')
    receipts = []
    for rank, item in zip(members, ordered, strict=True):
        record = _writers(item['records'], expected)
        check(record['modules'] == item['modules']
              and len(expected) == item['declared'] == item['referenced'] + len(record['missing']),
              'PERSISTENT_COUNTS')
        receipts.append(dict(rank=rank, binding=item['binding'], **record))
    totals = Counter()
    for position in expected.values():
        totals[position.encoding] += position.size
    families = [dict(role=f['role'], layers=f['layers'], components=f['components'],
                     experts=f['experts'], weights=f['weights'], encoding=f['format'],
                     required_readers=f['readers'], partition=f['partition']) for f in plan['families']]
    return dict(reference=scope,manifest=manifest,selection=selection,workers=receipts,
                logical_weights=sum(totals.values()),by_encoding=dict(totals),
                families=families,mtp_separate=plan['mtp_deferred'],
                references_complete=all(not r['missing'] for r in receipts),
                physical_writes=None,consumed=None,restored=None,control_enabled=False,
                qualification_granted=False)
