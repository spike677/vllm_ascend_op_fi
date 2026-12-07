"""C21 evidence fragments; no binding or fault activation is granted here."""
from .environment import fingerprint
from .foundation_binding import require


def destination(mapping,held,relation,observed_source,observed_destination):
    require(mapping.get('sha256')==fingerprint({k:v for k,v in mapping.items()
        if k not in ('sha256','qualification_granted')}),'KV_MISDIRECT_MAPPING_SHA')
    require(relation in ('in_block','cross_block'),'KV_MISDIRECT_RELATION')
    require(type(held) is list and all(type(x) is int for x in held)
        and len(set(held))==len(held),'KV_MISDIRECT_HELD_SLOTS')
    allocation=mapping['allocation_block_size'];kernel=mapping['kernel_block_size']
    stop=mapping['token_start']+mapping['token_count']
    positions=[mapping['pages'][p//allocation]*allocation+p%allocation for p in range(stop)]
    require(set(held)<=set(positions),'KV_MISDIRECT_FOREIGN_HELD_SLOT')
    require(mapping['slots']==positions[mapping['token_start']:] and observed_source==positions[-1],
        'KV_MISDIRECT_SOURCE_NOT_LAST_VALID_TOKEN')
    eligible=[slot for slot in positions[:-1] if slot not in held and slot!=observed_source
        and ((slot//kernel==observed_source//kernel)==(relation=='in_block'))]
    expected=eligible[0] if eligible else None
    require(observed_destination==expected,'KV_MISDIRECT_DESTINATION_ORDER_OR_OWNERSHIP')
    proof=dict(mapping_sha256=mapping['sha256'],request_id=mapping['request_id'],generation=mapping['generation'],
        site=mapping['site'],source=observed_source,destination=expected,relation=relation,held=held,
        skipped=expected is None,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))


def postwrite(witness,old_source,intended_source,correct_destination,after_source,after_destination,lease_source,lease_destination):
    require(witness.get('sha256')==fingerprint({k:v for k,v in witness.items() if k!='sha256'})
        and not witness['skipped'],'KV_MISDIRECT_WRITE_WITNESS')
    for pair in (old_source,intended_source,correct_destination,after_source,after_destination,lease_source,lease_destination):
        require(type(pair) is list and len(pair)==2 and all(type(x) is str and len(x)==64
            and all(c in '0123456789abcdef' for c in x) for x in pair),'KV_MISDIRECT_KV_BYTE_HASHES')
    require(after_source==old_source and after_destination==intended_source,'KV_MISDIRECT_ACTUAL_BYTES')
    require(lease_source==intended_source and lease_destination==correct_destination,
        'KV_MISDIRECT_RESTORE_MUST_USE_POSTWRITE_VALUES')
    proof=dict(destination_sha256=witness['sha256'],old_source=old_source,intended_source=intended_source,
        correct_destination=correct_destination,actual_source=after_source,actual_destination=after_destination,
        recovery_snapshot_source=lease_source,recovery_snapshot_destination=lease_destination,
        reader_proven=False,recovery_proven=False,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
