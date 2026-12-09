"""Immutable, per-site component facts. No PASS or qualification constructor."""
from dataclasses import dataclass
from .component_interfaces import INTERFACES


@dataclass(frozen=True)
class ComponentCandidate:
    dimension: str
    implementation: str
    site: str
    rank: int
    matched_facts: tuple = ()
    missing_facts: tuple = ()
    reasons: tuple = ()
    confidence: float = 0.0
    proxy: bool = False
    semantic_difference: str = ''

    def __post_init__(self):
        if self.dimension not in INTERFACES or type(self.rank) is not int or self.rank < 0:
            raise ValueError('COMPONENT_IDENTITY_INVALID')
        if not 0 <= self.confidence <= 1 or (self.proxy and not self.semantic_difference):
            raise ValueError('COMPONENT_CANDIDATE_INVALID')


def select_candidate(candidates):
    """Confidence orders explanations; it cannot resolve ambiguous semantics."""
    candidates = tuple(candidates)
    if not candidates:
        return dict(status='UNKNOWN', reason='COMPONENT_CANDIDATE_MISSING')
    identities = {(x.dimension, x.site, x.rank) for x in candidates}
    if len(identities) != 1:
        raise ValueError('COMPONENT_SITE_SCOPE_MIXED')
    viable = [x for x in candidates if not x.missing_facts and not x.reasons]
    if len(viable) != 1:
        return dict(status='UNKNOWN', reason='COMPONENT_AMBIGUOUS' if len(viable) > 1 else 'COMPONENT_FACTS_INCOMPLETE')
    return dict(status='CANDIDATE', implementation=viable[0].implementation,
                live_confirmation_required=True, qualification_granted=False)


@dataclass(frozen=True)
class DeploymentProfile:
    members: tuple
    candidates: tuple
    source_kind: str

    def __post_init__(self):
        if not self.members or len(set(self.members)) != len(self.members):
            raise ValueError('COMPONENT_MEMBER_SET_INVALID')
        if self.source_kind not in ('source', 'config', 'live', 'review'):
            raise ValueError('COMPONENT_SOURCE_KIND_INVALID')
        if {c.rank for c in self.candidates} != set(self.members):
            raise ValueError('COMPONENT_MISSING_RANK')

    def describe(self):
        return dict(members=list(self.members), source_kind=self.source_kind,
                    sites=len({(c.dimension, c.site, c.rank) for c in self.candidates}),
                    status='FACTS_ONLY', qualification_granted=False,
                    live_confirmation_required=True)
