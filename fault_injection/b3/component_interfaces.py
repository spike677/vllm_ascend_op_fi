"""Component obligations; declarations do not authorize a runtime binding."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ComponentInterface:
    dimension: str
    methods: tuple
    contracts: tuple
    revision: int = 1


INTERFACES = {
    'Runner': ComponentInterface('Runner', ('begin_step', 'prepared_rows', 'begin_sample', 'logits_rows', 'end_sample', 'drained'), ('C09', 'C22', 'C36')),
    'AttentionCache': ComponentInterface('AttentionCache', ('describe_cache', 'writer_rows', 'reader_regions', 'before_release'), tuple('C%02d' % i for i in range(11, 22)) + ('C29', 'C31')),
    'Storage': ComponentInterface('Storage', ('logical_view', 'read', 'encode', 'write_owned', 'restore_exact'), ('C32', 'C33', 'C34', 'C35')),
    'Quantization': ComponentInterface('Quantization', ('describe_quant', 'pair_operands', 'prepared_input'), ('C04', 'C05', 'C06', 'C07', 'C08')),
    'Topology': ComponentInterface('Topology', ('role_candidates', 'target_spec'), ('C01', 'C10')),
    'SpeculativeFrame': ComponentInterface('SpeculativeFrame', ('draft_rows', 'target_rows', 'commit_rows'), ('C17', 'C36')),
    'Determinism': ComponentInterface('Determinism', ('baseline_profile', 'compare_effect'), ()),
    'Operator': ComponentInterface('Operator', ('classify_reader', 'alias_edge'), ('C02', 'C03', 'C24')),
    'Native': ComponentInterface('Native', ('describe_binding', 'acquire', 'consumed', 'release'), ('C25', 'C26', 'C27', 'C28', 'C30', 'C31')),
    'SharedControl': ComponentInterface('SharedControl', ('members', 'owner', 'drain', 'fence', 'audit'), ('C23', 'C37', 'C38')),
}


@dataclass(frozen=True)
class ImplementationDeclaration:
    dimension: str
    implementation: str
    source_files: tuple
    required_facts: tuple
    revision: int = 1
    metadata_only: bool = True


# Descriptions of existing implementations, not a dispatch or admission table.
IMPLEMENTATIONS = (
    ImplementationDeclaration('AttentionCache', 'fia', ('kv_backend_contracts.py', 'kv_backend_observer.py', 'attention.py'), ('writer', 'reader', 'slot_owner', 'page_generation', 'release')),
    ImplementationDeclaration('Quantization', 'w8a8_dynamic', ('quant.py',), ('int8_operands', 'dynamic_quant', 'qmm_consumer', 'scale_roles')),
    ImplementationDeclaration('Quantization', 'w8a8_prepared', ('prepared_runtime.py',), ('producer', 'single_consumer', 'frame', 'dtype', 'scale_roles')),
    ImplementationDeclaration('Storage', 'nd', ('storage.py',), ('dtype', 'shape', 'stride', 'offset', 'physical_snapshot', 'restore')),
    ImplementationDeclaration('Storage', 'nz', ('storage.py',), ('physical_format', 'physical_extent', 'logical_map', 'snapshot', 'restore')),
)
