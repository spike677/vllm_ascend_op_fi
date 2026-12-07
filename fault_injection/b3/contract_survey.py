"""Contract census independent of the old Runtime and attribute-based resolver."""
import importlib.metadata
import os
import uuid

from .capability_inventory import build_inventory, collect_topology, stored, function_record
from .deployment_bindings import DeploymentBindings
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint


def environment_identity(worker):
    software = {}
    for package in ('torch', 'torch-npu', 'vllm', 'vllm-ascend', 'transformers'):
        try:
            software[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            software[package] = None
    runner = worker.model_runner
    vcfg = stored(runner, 'vllm_config')
    parallel = stored(vcfg, 'parallel_config')
    # No model name is an applicability key. Identity only binds the actual bytes.
    from pathlib import Path
    import hashlib
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(Path(__file__).parent.glob('*.py'))}
    launch = {k: stored(parallel, k) for k in ('tensor_parallel_size', 'pipeline_parallel_size',
              'enable_expert_parallel', 'prefill_context_parallel_size', 'decode_context_parallel_size')}
    launch['max_num_seqs'] = stored(stored(vcfg, 'scheduler_config'), 'max_num_seqs')
    launch['enforce_eager'] = stored(stored(vcfg, 'model_config'), 'enforce_eager')
    return dict(software=software, implementation_sha256=fingerprint(source),
        image_digest=os.environ.get('DCAT_IMAGE_DIGEST'),
        model_artifact_manifest_sha256=os.environ.get('DCAT_MODEL_ARTIFACT_MANIFEST_SHA256'),
        launch=launch, mode='read_only_contract_survey')


def inspect_worker(worker, *, topology=None, environment=None, boot_id=None, control_round=None):
    """Metadata census only: no Runtime construction, monkey patch, permit or write.

    A later, explicit readonly request adds dataflow observations. Merely seeing
    methods or source hashes does not produce a passed input/consumer contract.
    """
    runner = worker.model_runner
    model = runner.model
    env = environment if environment is not None else environment_identity(worker)
    groups = topology if topology is not None else collect_topology(worker)
    runtime_config = stored(stored(stored(runner, 'vllm_config'), 'model_config'), 'hf_config')
    inventory = build_inventory(model, topology=groups, environment=env, runtime_config=runtime_config)
    deployment = DeploymentBindings(env, inventory, boot_id or uuid.uuid4().hex)
    # Actual method ownership is useful evidence even without executing it.
    bindings = dict(execute_model=function_record(runner, 'execute_model'),
                    sample_tokens=function_record(runner, 'sample_tokens'),
                    compute_logits=function_record(model, 'compute_logits'))
    if any(not b['admissible'] for b in bindings.values()):
        deployment.observe_failure('C37', 'ACTUAL_CONTROL_BINDING_UNPROVEN', evidence=bindings)
    else:
        deployment.observe_failure('C37', 'CONTROL_LIFECYCLE_NOT_YET_OBSERVED', evidence=bindings)
    tp = inventory['topology']['tp']
    if tp['status'] == 'known':
        members = tp['value']['members']
        deployment.observe_failure('C23', 'ALL_RANK_METADATA_PROTOCOL_NOT_YET_OBSERVED', evidence=tp)
        if len(members) != 2:
            deployment.observe_failure('C20', 'TOPOLOGY_VALIDATION_REQUIRED:kv_page_release', evidence=tp)
        else:
            deployment.observe_failure('C20', 'PAGE_RELEASE_PROTOCOL_NOT_YET_OBSERVED', evidence=tp)
    else:
        members = []
        deployment.observe_failure('C23', 'RUNTIME_TP_GROUP_UNPROVEN', evidence=tp)
    # Source or metadata evidence is reported independently of binding admission.
    for cid in ('C36', 'C38'):
        deployment.observe_failure(cid, 'CONTROL_PROTOCOL_EVIDENCE_REQUIRED',
            evidence=dict(control_bindings=bindings, read_only=True))
    from .recipes import RECIPES
    report = dict(schema='dcat.contract-survey.v1', rank=worker.rank, members=members, control_round=control_round,
        environment=env, environment_sha256=fingerprint(env), model_capabilities=inventory,
        deployment=deployment.report(RECIPES),
        read_only=True, permit_installed=False, fault_binding_installed=False,
        inference_executed=False, injection_allowed=False, qualification_granted=False)
    report['sha256'] = fingerprint(report)
    return report
