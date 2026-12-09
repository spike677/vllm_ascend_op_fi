"""Shared deployment binding store and dependency-derived public states.

Only a trusted in-process survey constructs records. There is no API to load
user-supplied 'PASS' bindings, addresses, source allowlists or validation claims.
"""
import copy
import re
from collections import Counter

from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .capability_inventory import prerequisite_checks, valid_group
from .group import Group

PROOFS = ('inputs', 'outputs', 'consumer', 'recovery_boundary', 'invalidation')
SHA = re.compile(r'[0-9a-f]{64}\Z')


def unknown(reason, **details):
    return dict(status='UNKNOWN', reason=reason, **details)


def evidence_digests(value):
    return (isinstance(value, list) and bool(value)
            and all(type(v) is str and SHA.fullmatch(v) for v in value))


class DeploymentBindings:
    def __init__(self, environment, inventory, boot_id):
        if not environment or not isinstance(boot_id, str) or not boot_id:
            raise ValueError('DEPLOYMENT_AND_BOOT_ID_REQUIRED')
        if inventory.get('sha256') != fingerprint({k: v for k, v in inventory.items() if k != 'sha256'}):
            raise ValueError('MODEL_CAPABILITY_INVENTORY_SHA_MISMATCH')
        if fingerprint(inventory.get('environment')) != fingerprint(environment):
            raise ValueError('MODEL_INVENTORY_ENVIRONMENT_CHANGED')
        self.environment = copy.deepcopy(environment)
        self.inventory = copy.deepcopy(inventory)
        self.boot_id = boot_id
        self.identity = fingerprint(dict(environment=environment, inventory_sha256=inventory['sha256']))
        self.bindings = {cid: unknown('CONTRACT_NOT_OBSERVED', contract_id=cid,
                         contract_version=c['version'], fixed_layer=c['fixed_layer'])
                         for cid, c in REGISTRY['contracts'].items()}
        self.branch_selections = {}
        self.roles = {}
        self.validation = {}
        self.discovery_failures = {}

    def record_discovery_failure(self, name, failure):
        if name not in REGISTRY['recipes']:raise ValueError('UNKNOWN_DISCOVERY_RECIPE')
        self.discovery_failures.setdefault(name,copy.deepcopy(failure))
        self.validation.pop(name,None)

    def record(self, contract_id, observation):
        """Replace the one binding for this contract; never append per recipe."""
        if contract_id not in self.bindings:
            raise ValueError('UNKNOWN_ENTRY_CONTRACT')
        c = REGISTRY['contracts'][contract_id]
        row = copy.deepcopy(observation)
        if row.get('layer') != c['fixed_layer']:
            raise ValueError('CROSS_LAYER_REQUIRES_NEW_APPROVED_RECIPE')
        if (row.get('deployment_sha256') != self.identity or row.get('boot_id') != self.boot_id
                or row.get('inventory_sha256') != self.inventory['sha256']):
            raise ValueError('STALE_DEPLOYMENT_BINDING')
        if row.get('status') not in ('PASS', 'FAIL', 'UNKNOWN'):
            raise ValueError('CONTRACT_BINDING_STATUS_INVALID')
        if row['status'] == 'PASS':
            proof = row.get('proofs', {})
            if (not row.get('sites') or not all(evidence_digests(proof.get(k)) for k in PROOFS)
                    or not row.get('source_identity_sha256') or not SHA.fullmatch(row['source_identity_sha256'])):
                raise ValueError('CONTRACT_BINDING_PROOF_INCOMPLETE')
            for site in row['sites']:
                if not isinstance(site, dict) or not site.get('site_id') or not evidence_digests(site.get('evidence_sha256')):
                    raise ValueError('CONTRACT_SITE_PROOF_INCOMPLETE')
        elif not row.get('reason'):
            raise ValueError('CONTRACT_FAILURE_REASON_REQUIRED')
        row.update(contract_id=contract_id, contract_version=c['version'], fixed_layer=c['fixed_layer'])
        row['binding_sha256'] = fingerprint(row)
        self.bindings[contract_id] = row
        # A new receipt can never inherit restoration validation of older bytes.
        self.validation.clear()
        return copy.deepcopy(row)

    def observe_failure(self, cid, reason, *, failed=False, evidence=None):
        return self.record(cid, dict(status='FAIL' if failed else 'UNKNOWN', reason=reason,
            layer=REGISTRY['contracts'][cid]['fixed_layer'], deployment_sha256=self.identity,
            boot_id=self.boot_id, inventory_sha256=self.inventory['sha256'], evidence=evidence or {}))

    def record_role(self, role, *, sites, proof_sha256):
        if role not in {role for r in REGISTRY['recipes'].values() for role in r['roles']}:
            raise ValueError('SEMANTIC_ROLE_NOT_DECLARED')
        if not sites or not evidence_digests(proof_sha256):
            raise ValueError('SEMANTIC_ROLE_PROOF_INCOMPLETE')
        self.roles[role] = dict(status='PASS', sites=copy.deepcopy(sites),
                               evidence_sha256=list(proof_sha256))
        self.validation.clear()

    def select_branch(self, internal_name, selection, selected_contract_ids, evidence_sha256):
        recipe = REGISTRY['recipes'][internal_name]
        branch = next((b for b in recipe['branch_contracts'] if b['selection'] == selection), None)
        if branch is None or not set(selected_contract_ids) <= set(branch['contract_ids']):
            raise ValueError('CONTRACT_BRANCH_NOT_DECLARED')
        if not evidence_digests(evidence_sha256):
            raise ValueError('CONTRACT_BRANCH_EVIDENCE_REQUIRED')
        if not selected_contract_ids and selection in ('model_family_approved_branch', 'all_observed_reader_routes'):
            raise ValueError('REQUIRED_CONTRACT_BRANCH_EMPTY')
        self.branch_selections[(internal_name, selection)] = dict(selected=list(selected_contract_ids),
                                                                evidence_sha256=evidence_sha256)
        self.validation.clear()

    def foundation(self):
        rows = [self.bindings[c] for c in REGISTRY['foundation']]
        failed = [r for r in rows if r['status'] == 'FAIL']
        missing = [r for r in rows if r['status'] != 'PASS']
        return dict(status='FAIL' if failed else 'UNKNOWN' if missing else 'PASS',
            blocking_contracts=[r['contract_id'] for r in missing],
            reasons=[r['reason'] for r in missing],
            injection_allowed=not missing)

    def recipe_state(self, name, definition):
        recipe = REGISTRY['recipes'][name]
        if fingerprint(definition) != recipe['definition_identity']:
            # The approved audit used default JSON separators for this identity.
            import hashlib, json
            expected = hashlib.sha256(json.dumps(definition, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if expected != recipe['definition_identity']:
                raise ValueError('RECIPE_MATHEMATICS_OR_PARAMETERS_CHANGED')
        fnd = self.foundation()
        if name in self.discovery_failures:
            from .discovery import unavailable
            return unavailable(self.discovery_failures[name],fnd)
        checks = prerequisite_checks(definition, self.inventory)
        deps = set(recipe['required_contract_ids']) | set(REGISTRY['foundation'])
        branches_missing = []
        for b in recipe['branch_contracts']:
            choice = self.branch_selections.get((name, b['selection']))
            if choice is None:
                branches_missing.append(b['selection'])
            else:
                deps.update(choice['selected'])
        bad = [self.bindings[c] for c in sorted(deps) if self.bindings[c]['status'] != 'PASS']
        failed = [c for c in checks if c['status'] == 'FAIL']
        missing = [c for c in checks if c['status'] == 'UNKNOWN']
        role_missing = [role for role in recipe['roles'] if self.roles.get(role, {}).get('status') != 'PASS']
        topology = self.inventory['topology']['tp']
        topology_check = dict(state='unknown', reason='ACTUAL_TP_TOPOLOGY_UNPROVEN')
        if topology['status'] == 'known':
            group = topology['value']
            capacity = self.inventory.get('environment', {}).get('launch', {}).get('max_num_seqs')
            topology_check = Group(tuple(group['members']), group['local_rank']).applicability(
                definition['sharding'], max_num_seqs=capacity)
        if fnd['status'] == 'FAIL':
            state, reason = 'unavailable', 'FOUNDATION_FAILED'
        elif failed:
            state, reason = 'unavailable', failed[0]['reason']
        elif topology_check['state'] == 'unavailable':
            state, reason = 'unavailable', topology_check['reason']
        elif any(c['status'] == 'FAIL' for c in bad):
            state, reason = 'unavailable', next(c['reason'] for c in bad if c['status'] == 'FAIL')
        elif self.inventory['features'].get('execution_mode',{}).get('value') != 'eager':
            state, reason = 'unknown', '需要 eager'
        elif fnd['status'] != 'PASS':
            # Missing foundation evidence still blocks every enable. It must
            # not erase a separately proven impossibility of this mechanism.
            state, reason = 'unknown', 'FOUNDATION_UNPROVEN'
        elif topology_check['state'] == 'unknown':
            state, reason = 'unknown', topology_check['reason']
        elif bad or missing or branches_missing or role_missing:
            state, reason = 'unknown', 'DEPENDENCY_OR_MODEL_PROOF_INCOMPLETE'
        else:
            state, reason = 'available_unvalidated', 'ENVIRONMENT_NOT_YET_VALIDATED'
            v = self.validation.get(name)
            if v and v['binding_set_sha256'] == self.binding_set_sha256():
                state, reason = 'validated', None
        return dict(state=state, allowed=state in ('available_unvalidated', 'validated'), reason=reason,
            foundation=fnd, prerequisite_checks=checks, topology=topology_check,
            blocking_contracts=[r['contract_id'] for r in bad],
            unresolved_branches=branches_missing, unresolved_roles=role_missing, qualification_granted=False)

    def binding_set_sha256(self):
        return fingerprint(dict(identity=self.identity, boot_id=self.boot_id, bindings=self.bindings,
            roles=self.roles, branches=[(list(k), v) for k, v in sorted(self.branch_selections.items())]))

    def record_validation(self, name, receipt):
        if name not in REGISTRY['recipes']:
            raise ValueError('VALIDATION_RECIPE_NOT_DECLARED')
        required = ('baseline', 'fault', 'consumer', 'clean', 'restored', 'audit_zero', 'negative_controls')
        if (receipt.get('binding_set_sha256') != self.binding_set_sha256()
            or receipt.get('deployment_sha256') != self.identity
            or receipt.get('device_type') != 'npu'
            or not all(evidence_digests(receipt.get(k)) for k in required)):
            raise ValueError('COMPLETE_DEPLOYMENT_VALIDATION_REQUIRED')
        self.validation[name] = copy.deepcopy(receipt)

    def report(self, definitions):
        recipe_rows = {}
        for name in REGISTRY['recipes']:
            try:
                recipe_rows[name] = self.recipe_state(name,definitions[name])
            except Exception as error:
                from .discovery import describe_error,unavailable
                self.record_discovery_failure(name,describe_error(error,'bootstrap_recipe_state'))
                recipe_rows[name]=unavailable(self.discovery_failures[name],self.foundation())
        public = {}
        severity = {'unavailable': 3, 'unknown': 2, 'available_unvalidated': 1, 'validated': 0}
        for name in sorted({r['public_name'] for r in REGISTRY['recipes'].values()}):
            chosen = {n: v for n, v in recipe_rows.items() if REGISTRY['recipes'][n]['public_name'] == name}
            worst = max(chosen.values(), key=lambda v: severity[v['state']])
            public[name] = dict(state=worst['state'], allowed=worst['allowed'], reason=worst['reason'], recipes=chosen,
                provider_reason=worst.get('provider_reason'),foundation_reason=worst.get('foundation_reason'))
        counts = Counter(row['state'] for row in public.values())
        return dict(schema='dcat.shared-contract-bindings.v1', deployment_sha256=self.identity,
            inventory_sha256=self.inventory['sha256'], boot_id=self.boot_id,
            foundation=self.foundation(), bindings=copy.deepcopy(self.bindings),
            bound_contracts=sum(r['status'] == 'PASS' for r in self.bindings.values()), total_contracts=38,
            public_names=public, name_states={k: counts[k] for k in severity},
            internal_recipe_count=67, public_name_count=65, qualification_granted=False)


def combine_reports(rows, expected_members, *, control_round=None):
    """Never infer group members from replies; never hide a missing rank."""
    if (not expected_members or len(set(expected_members)) != len(expected_members)
        or len(rows) != len(expected_members)
        or sorted(r.get('rank', -1) for r in rows) != sorted(expected_members)
        or any(r.get('members') != expected_members for r in rows)):
        return dict(status='UNKNOWN', reason='CONTRACT_SURVEY_RANK_SET_UNPROVEN', injection_allowed=False)
    if len({r.get('environment_sha256') for r in rows}) != 1 or rows[0].get('environment_sha256') is None:
        return dict(status='UNKNOWN', reason='CONTRACT_SURVEY_ENVIRONMENT_DIVERGED', injection_allowed=False)
    for r in rows:
        body = {k: v for k, v in r.items() if k != 'sha256'}
        if r.get('sha256') != fingerprint(body) or r.get('read_only') is not True:
            return dict(status='UNKNOWN', reason='CONTRACT_SURVEY_RECEIPT_INVALID', injection_allowed=False)
    if control_round is not None and (not re.fullmatch('[0-9a-f]{32}', control_round)
        or any(r.get('control_round') != control_round for r in rows)):
        return dict(status='UNKNOWN', reason='CONTRACT_SURVEY_CONTROL_ROUND_DIVERGED', injection_allowed=False)
    severity = {'unavailable': 3, 'unknown': 2, 'available_unvalidated': 1, 'validated': 0}
    names = sorted({r['public_name'] for r in REGISTRY['recipes'].values()})
    if any(set(r.get('deployment', {}).get('public_names', {})) != set(names) for r in rows):
        return dict(status='UNKNOWN', reason='CONTRACT_SURVEY_NAME_SET_INCOMPLETE', injection_allowed=False)
    public = {n: max((r['deployment']['public_names'][n]['state'] for r in rows), key=lambda s: severity[s]) for n in names}
    bound = sum(all(r['deployment']['bindings'][c]['status'] == 'PASS' for r in rows) for c in REGISTRY['contracts'])
    # This proves the one actual all-rank metadata round, not shard ownership,
    # model-step synchronization, page recovery or any fault qualification.
    tp_proofs = [r.get('model_capabilities', {}).get('topology', {}).get('tp', {}) for r in rows]
    c23 = dict(status='UNKNOWN', reason='ACTUAL_GROUP_SOURCE_OR_CONTROL_ROUND_UNPROVEN')
    if control_round is not None and all(p.get('status') == 'known'
        and isinstance(p.get('evidence'), dict) and p['evidence'].get('process_group_checked') is True
        and p['evidence'].get('source', {}).get('admissible') is True
        and valid_group(p.get('value')) and p['value']['rank'] == r['rank']
        and p['value']['members'] == expected_members for p, r in zip(tp_proofs, rows)):
        c23 = dict(status='UNKNOWN', observation_status='OBSERVED', contract_id='C23', fixed_layer='control',
            reason='ALL_RANK_ADMIT_REJECT_AND_COLLECTIVE_CONSUMER_UNPROVEN',
            scope='actual TP group and same-round all-rank metadata replies',
            members=expected_members, control_round=control_round,
            rank_receipts_sha256=[r['sha256'] for r in rows],
            invalidation=['new control round', 'source identity', 'runtime group', 'Worker restart'],
            qualification_granted=False)
        c23['binding_sha256'] = fingerprint(c23)
    return dict(status='READONLY_COMPLETE', members=expected_members, ranks=sorted(rows, key=lambda r: r['rank']),
        bound_contracts=bound, total_contracts=38, name_states={s: list(public.values()).count(s) for s in severity},
        public_names=public, group_contract_bindings={'C23': c23},
        injection_allowed=False, qualification_granted=False)
