"""N-rank acknowledgement checks for the actual KV release boundary.

This pure checker is not a binding or a release authority. The Engine adapter
must call it on its own notify replies before delegating to the real allocator.
"""
from .foundation_binding import require
from .environment import fingerprint


def validate_acks(members, action, payload, replies):
    require(type(members) is tuple and members and all(type(x) is int and x >= 0 for x in members)
        and len(set(members)) == len(members), 'KV_RELEASE_ACTUAL_MEMBERS_REQUIRED')
    require(action in ('before_execute','before_free'), 'KV_RELEASE_ACTION')
    require(type(payload) is dict and type(payload.get('sequence')) is int and payload['sequence'] > 0
        and type(payload.get('request_id')) is str and payload['request_id']
        and type(payload.get('request_generation')) is str and payload['request_generation']
        and type(payload.get('world_size')) is int and payload['world_size'] == len(members), 'KV_RELEASE_TICKET')
    pages = payload.get('pages')
    require(type(pages) is list and pages and all(type(p) is list and len(p) == 2
        and all(type(n) is int and n >= 0 for n in p) for p in pages)
        and len({tuple(p) for p in pages}) == len(pages), 'KV_RELEASE_OWNED_PAGES')
    require(type(replies) is list and len(replies) == len(members)
        and all(type(r) is dict and type(r.get('rank')) is int for r in replies)
        and {r['rank'] for r in replies} == set(members), 'KV_RELEASE_ALL_MEMBERS_REQUIRED')
    require(all(r.get('sequence') == payload['sequence'] and type(r.get('sequence')) is int
        and r.get('request_id') == payload['request_id']
        and r.get('request_generation') == payload['request_generation']
        and r.get('acknowledged') is True for r in replies), 'KV_RELEASE_STALE_OR_REFUSED_ACK')
    if action == 'before_free':
        require(all(r.get('device_readers_complete') is True and r.get('bytes_restored') is True
            and type(r.get('request_leases')) is int and r['request_leases'] == 0 for r in replies),
            'KV_RELEASE_RECOVERY_UNPROVEN')
    return dict(members=list(members),action=action,ticket_sha256=fingerprint(payload),
        replies_sha256=fingerprint(sorted(replies,key=lambda x:x['rank'])),
        allocator_may_run=action == 'before_free',qualification_granted=False)
