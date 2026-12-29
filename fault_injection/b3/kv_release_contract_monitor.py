"""Worker-local observations of authenticated Engine page-boundary calls.

No packet grants a binding. A before-free acknowledgement is recorded locally
after the existing standard restoration, and the later allocator receipt must
include that exact acknowledgement and all current peers before it is accepted.
"""
import copy
import hmac

from .environment import fingerprint
from .foundation_binding import mac, require
from .kv_release_contract_protocol import validate_acks

SCHEMA = 'dcat.kv-engine-boundary.v1'


def envelope(engine_id, ordinal, action, payload, sources, members):
    body = dict(schema=SCHEMA,engine_id=engine_id,ordinal=ordinal,action=action,
        payload=copy.deepcopy(payload),sources=copy.deepcopy(sources),members=list(members))
    return dict(statement=body,mac=mac(body))


class KVReleaseMonitor:
    def __init__(self, rank, members, boot_id, source_check, *, limit=4096):
        self.rank, self.members, self.boot_id = rank, tuple(members), boot_id
        self.source_check = source_check
        self.limit = limit
        self.engine_id = None; self.ordinal = 0; self.sources = None
        self.tickets = {}; self.events = []; self.dropped = 0
        self.capturing = False

    def begin(self):
        require(not self.capturing and not self.tickets, 'KV_RELEASE_CAPTURE_REQUIRES_IDLE')
        self.events.clear(); self.dropped = 0; self.capturing = True

    def stop(self):
        require(self.capturing and not self.tickets, 'KV_RELEASE_CAPTURE_REQUEST_INFLIGHT')
        self.capturing = False
        return self.report()

    def receive(self, action, packet):
        require(type(packet) is dict and set(packet) == {'statement','mac'}, 'KV_ENGINE_ENVELOPE_REQUIRED')
        body = packet['statement']
        require(type(body) is dict and set(body) == {'schema','engine_id','ordinal','action','payload','sources','members'}
            and body['schema'] == SCHEMA and body['action'] == action and action in ('before_execute','before_free','after_free'),
            'KV_ENGINE_STATEMENT')
        require(type(packet['mac']) is str and hmac.compare_digest(packet['mac'],mac(body)), 'KV_ENGINE_MAC')
        require(body['members'] == list(self.members) and self.rank in self.members, 'KV_ENGINE_MEMBERS')
        require(type(body['engine_id']) is str and len(body['engine_id']) == 32
            and type(body['ordinal']) is int and body['ordinal'] > self.ordinal, 'KV_ENGINE_SEQUENCE')
        require(self.engine_id in (None,body['engine_id']), 'KV_ENGINE_INSTANCE_CHANGED')
        require(self.sources in (None,body['sources']), 'KV_ENGINE_SOURCE_CHANGED')
        self.source_check(body['sources'])
        payload = body['payload']
        require(type(payload) is dict and type(payload.get('request_id')) is str
            and type(payload.get('request_generation')) is str, 'KV_ENGINE_REQUEST_TICKET')
        rid = payload['request_id']; generation = payload['request_generation']
        ticket = self.tickets.get(rid)
        if action == 'before_execute':
            require(ticket is None or ticket['generation'] == generation and ticket['phase'] == 'executing', 'KV_ENGINE_REQUEST_REUSED')
            self.tickets[rid] = dict(generation=generation,phase='executing',payload=copy.deepcopy(payload))
        elif action == 'before_free':
            require(ticket is not None and ticket['generation'] == generation and ticket['phase'] == 'executing', 'KV_ENGINE_FREE_WITHOUT_EXECUTE')
            require(payload['pages'] == ticket['payload']['pages'], 'KV_ENGINE_FREE_PAGE_CHANGED')
            ticket.update(phase='restoring',free_payload=copy.deepcopy(payload))
        else:
            require(ticket is not None and ticket['generation'] == generation and ticket['phase'] == 'restored', 'KV_ENGINE_ALLOCATOR_BEFORE_RESTORE')
            require(payload.get('allocator_returned') is True and payload.get('free_payload') == ticket['free_payload'], 'KV_ENGINE_REAL_FREE_REQUIRED')
            rows = payload.get('acks'); validate_acks(self.members,'before_free',ticket['free_payload'],rows)
            own = [r for r in rows if r['rank'] == self.rank]
            require(len(own) == 1 and own[0] == ticket['ack'], 'KV_ENGINE_LOCAL_ACK_CHANGED')
            require(all(type(r.get('boot_id')) is str and r['boot_id'] for r in rows), 'KV_ENGINE_PEER_BOOT_REQUIRED')
            self.append(dict(kind='release_complete',request_id=rid,generation=generation,
                free_payload=ticket['free_payload'],local_ack=ticket['ack'],engine_receipt=copy.deepcopy(body)))
            del self.tickets[rid]
        self.engine_id, self.ordinal, self.sources = body['engine_id'], body['ordinal'], copy.deepcopy(body['sources'])
        return copy.deepcopy(payload)

    def acknowledged(self, action, payload, reply):
        rid = payload['request_id'];ticket = self.tickets[rid]
        require(reply.get('rank') == self.rank and reply.get('acknowledged') is True
            and reply.get('request_id') == rid and reply.get('request_generation') == ticket['generation']
            and reply.get('sequence') == payload['sequence'], 'KV_ENGINE_LOCAL_REFUSAL')
        row = dict(copy.deepcopy(reply),boot_id=self.boot_id)
        if action == 'before_free':
            require(ticket['phase'] == 'restoring' and row.get('device_readers_complete') is True
                and row.get('bytes_restored') is True and type(row.get('request_leases')) is int
                and row['request_leases'] == 0, 'KV_ENGINE_LOCAL_RECOVERY_UNPROVEN')
            ticket.update(phase='restored',ack=row)
        self.append(dict(kind=action,payload=copy.deepcopy(payload),ack=row))
        return row

    def append(self, row):
        if not self.capturing:
            return
        if len(self.events) >= self.limit:
            self.dropped += 1
        else:
            self.events.append(dict(index=len(self.events),**copy.deepcopy(row)))

    def report(self):
        result = dict(schema='dcat.kv-release-observation.v1',rank=self.rank,members=list(self.members),
            boot_id=self.boot_id,engine_id=self.engine_id,sources=self.sources,events=copy.deepcopy(self.events),
            outstanding=len(self.tickets),complete=bool(self.events) and self.dropped == 0,dropped=self.dropped,
            qualification_granted=False)
        result['sha256'] = fingerprint(result)
        return result
