"""Reviewed joint W8 linear and W4 expert contracts for restart-only use.

This description selects no layer, binds no object and grants no write. The
local snapshot and routed-only commands retain their own admission paths.
"""
from dataclasses import asdict, dataclass, field

from .service_catalogue import PROJECTION
from .service_expert_domain import proposal_spec
from .service_expert_ownership import require
from .service_expert_scale_write import SCALE_NAME
from .service_quant_roles import EDGES, W4_CODE


RESTART_POLICY = 'RESTART_REQUIRED'
SNAPSHOT_POLICY = 'BOUNDED_SNAPSHOT'


WEIGHT_NAME = 'b3.row2.weight_requant'
# The reviewed deployment supplies both physical encodings and command names.
_BINDINGS = {
    WEIGHT_NAME: (2, 'weight', 'W8A8_DYNAMIC', W4_CODE, 'W4A8_DYNAMIC'),
    SCALE_NAME: (21, 'weight_scale', 'W8A8_DYNAMIC', SCALE_NAME, 'W4A8_DYNAMIC'),
}
PERSISTENT_NAMES = tuple(_BINDINGS)


@dataclass(frozen=True)
class _Branch:
    name: str
    encoding: str
    bits: int | None
    gain: int
    version: str


def _branch(name, encoding, mode):
    contract, bits = proposal_spec(name, encoding)
    widths = {'weight': {'W8A8_DYNAMIC': 8, 'W4A8_DYNAMIC': 4},
              'weight_scale': {'W8A8_DYNAMIC': None, 'W4A8_DYNAMIC': None}}
    require(mode in widths and encoding in widths[mode], 'PERSISTENT_SPEC_CONTRACT')
    expected = widths[mode][encoding]
    require(contract.role == PROJECTION and contract.mode == mode and bits == expected
            and type(contract.gain) is int and (0 < contract.gain < 1 << bits if bits else contract.gain > 1)
            and type(contract.version) is str and contract.version, 'PERSISTENT_SPEC_CONTRACT')
    return _Branch(name, encoding, bits, contract.gain, contract.version)


@dataclass(frozen=True)
class PersistentSpec:
    """The service key names the ordinary operation. Only the EP suffix can differ."""

    name: str
    row: int = field(init=False)
    public: str = field(init=False)
    mode: str = field(init=False)
    linear: _Branch = field(init=False)
    routed: _Branch = field(init=False)

    def __post_init__(self):
        from dcatpfi_tools.b3_public_names import INTERNAL_TO_PUBLIC, PUBLIC
        require(type(self.name) is str and self.name in PERSISTENT_NAMES, 'PERSISTENT_SPEC_NAME')
        row, mode, ordinary_format, routed, expert_format = _BINDINGS[self.name]
        public = INTERNAL_TO_PUBLIC.get(self.name)
        command = PUBLIC.get(public, {})
        require(command.get('source_rows') == [row] and command.get('internal_name') == self.name
                and command.get('internal_names') == [self.name], 'PERSISTENT_SPEC_COMMAND')
        object.__setattr__(self, 'row', row)
        object.__setattr__(self, 'public', public)
        object.__setattr__(self, 'mode', mode)
        object.__setattr__(self, 'linear', _branch(self.name, ordinary_format, mode))
        object.__setattr__(self, 'routed', _branch(routed, expert_format, mode))

    @property
    def linear_name(self):
        return self.linear.name

    @property
    def routed_name(self):
        return self.routed.name

    @property
    def unit(self):
        return EDGES[self.mode].unit

    @property
    def execution_scope(self):
        return {'weight': 'joint_codes', 'weight_scale': 'joint_scales'}[self.mode]

    def routed_key(self, key):
        """Translate a service activation key to its column ballot identity."""
        require(type(key) in (tuple, list) and len(key) == 4
                and all(type(v) is str and v for v in key[:2])
                and type(key[2]) is int and key[2] > 0
                and type(key[3]) is str and key[3] == self.name, 'PERSISTENT_SPEC_KEY')
        return (*key[:3], self.routed_name)

    def describe(self):
        return dict(asdict(self), primitive=EDGES[self.mode].operation, unit=self.unit,
                    recovery=RESTART_POLICY, counts_as_online_clean=False,
                    restart_authorized=False, qualification_granted=False)


def persistent_spec(name):
    """Resolve an internal service name, never a CLI alias or an EP-only request."""
    return PersistentSpec(name)

def command_recovery(name, *, resident, snapshot):
    """Only explicit, disjoint scopes may select a writable persistent policy."""
    require(not (resident and snapshot), 'PERSISTENT_RECOVERY_SCOPE')
    if resident:
        require(name in (W4_CODE, SCALE_NAME), 'PERSISTENT_RESIDENT_NAME')
        return RESTART_POLICY
    if snapshot:
        require(name in PERSISTENT_NAMES, 'PERSISTENT_SNAPSHOT_NAME')
        return SNAPSHOT_POLICY
    # Discovery of an additional joint target must never silently create
    # a writable command on the temporary/online path.
    require(name not in (*PERSISTENT_NAMES, W4_CODE), 'PERSISTENT_RECOVERY_REQUIRED')
    return 'ONLINE_CHECK_REQUIRED'
