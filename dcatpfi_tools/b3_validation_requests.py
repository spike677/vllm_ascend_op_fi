"""Immutable validation requests; PLAN-v1 adds fixed-reference NLL recovery."""
import copy
import hashlib
import json
from pathlib import Path
import uuid
from .b3_inject_proof import by_rank, output_fingerprint, ProofRejected


class ValidationRequests:
    def __init__(self, path, expected_sha256, invoke):
        self.invoke = invoke
        self.plans = {}
        self.window_calibrations = {}
        self.window_calibration_errors = {}
        self.window_calibration_originals = {}
        self.error = None
        if not path:
            self.error = 'M2_STARTUP_VALIDATION_MANIFEST_REQUIRED'
            return
        raw = Path(path).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise ValueError('M2_VALIDATION_MANIFEST_SHA_MISMATCH')
        manifest = json.loads(raw)
        if set(manifest) != {'schema', 'profiles', 'recipes'} or manifest['schema'] != 'dcat.inject-validation.v1':
            raise ValueError('M2_VALIDATION_MANIFEST_SCHEMA')
        profiles = manifest['profiles']
        for name, profile in profiles.items():
            if name not in ('text', 'b8', '8k', 'vision', 'communication'):
                raise ValueError('M2_VALIDATION_PROFILE_UNKNOWN')
            if set(profile) not in ({'request', 'timeout_seconds', 'endpoint'}, {'request', 'timeout_seconds', 'endpoint', 'recovery_check'}):
                raise ValueError('M2_VALIDATION_PROFILE_FIELDS')
            if profile.get('recovery_check','bitwise') not in ('bitwise','finite_health','window_three_baselines'):
                raise ValueError('M2_RECOVERY_CHECK_INVALID')
            timeout = profile['timeout_seconds']
            body = profile['request']
            if type(timeout) not in (int, float) or not 0 < timeout <= 120:
                raise ValueError('M2_VALIDATION_TIMEOUT_BOUND')
            if profile['endpoint'] not in ('completion', 'chat') or not isinstance(body, dict):
                raise ValueError('M2_VALIDATION_ENDPOINT')
            allowed = {'model', 'prompt', 'messages', 'max_tokens', 'temperature', 'seed', 'logprobs',
                       'top_logprobs', 'stream', 'n', 'ignore_eos', 'chat_template_kwargs'}
            if 'chat_template_kwargs' in body and (profile['endpoint']!='chat' or
                    type(body['chat_template_kwargs']) is not dict or
                    set(body['chat_template_kwargs'])!={'enable_thinking'} or
                    body['chat_template_kwargs']['enable_thinking'] is not False):
                raise ValueError('M2_CHAT_TEMPLATE_OPTIONS_UNREVIEWED')
            if set(body) - allowed or body.get('stream', False) is not False or body.get('n', 1) != 1:
                raise ValueError('M2_VALIDATION_REQUEST_FIELDS')
            if (type(body.get('max_tokens')) is not int or body['max_tokens'] not in (1, 4, 8)
                or body.get('seed') != 42 or body.get('temperature') not in (0, 0.0, 1, 1.0)):
                raise ValueError('M2_VALIDATION_REQUEST_BOUNDS')
            encoded = json.dumps(body, sort_keys=True).encode()
            if len(encoded) > 4 * 1024 * 1024:
                raise ValueError('M2_VALIDATION_INPUT_TOO_LARGE')
            prompt = body.get('prompt')
            if name == 'b8' and (not isinstance(prompt, list) or len(prompt) != 8
                or not all(isinstance(p, (list, str)) and p for p in prompt)):
                raise ValueError('M2_B8_EIGHT_PROMPTS_REQUIRED')
            if name == 'vision' and (profile['endpoint'] != 'chat' or 'image_url' not in encoded.decode()):
                raise ValueError('M2_VISUAL_INPUT_REQUIRED')
            if name == '8k' and (not isinstance(prompt, list) or not 4096 < len(prompt) <= 8184
                or any(type(token) is not int or token < 0 for token in prompt)):
                raise ValueError('M2_LONG_TOKEN_INPUT_REQUIRED')
        for name, profile in manifest['recipes'].items():
            if profile not in profiles:
                raise ValueError('M2_VALIDATION_PROFILE_MISSING')
            self.plans[name] = dict(copy.deepcopy(profiles[profile]), profile=profile, manifest_sha256=actual)

    def plan(self, name):
        if self.error:
            raise ValueError(self.error)
        if name not in self.plans:
            raise ValueError('M2_RECIPE_VALIDATION_PROFILE_MISSING')
        return copy.deepcopy(self.plans[name])

    async def run(self, phase, plan, control):
        if plan.get('recovery_check') == 'window_three_baselines':
            from .b3_window_validation import run
            return await run(self,phase,plan,control)
        return await self._run(phase,plan,control)

    async def _run(self, phase, plan, control):
        data = copy.deepcopy(plan['request'])
        rid = 'm2-' + phase + '-' + uuid.uuid4().hex
        data['request_id'] = rid
        if plan.get('recovery_check') == 'window_three_baselines':data['return_token_ids'] = True
        body, evidence = await self.invoke(data, plan['endpoint'] == 'chat', control)
        prefix = ('chatcmpl-' if plan['endpoint'] == 'chat' else 'cmpl-') + rid
        values = by_rank(evidence, control.members)
        request_sets = [set(v.get('requests', {})) for v in values.values()]
        if not request_sets or not request_sets[0] or any(s != request_sets[0] for s in request_sets):
            raise ProofRejected('M2_VALIDATION_REQUEST_RANK_JOIN')
        prompt=data.get('prompt')
        count=len(prompt) if plan['endpoint']=='completion' and isinstance(prompt,list) and prompt and not isinstance(prompt[0],int) else 1
        output = output_fingerprint(body, evidence, control.members, request_id=prefix,expected_choices=count)
        result = dict(request_ids=sorted(request_sets[0]), output_sha256=output['sha256'],
            output=output['result'], nonfinite=body.get('status') == 'NONFINITE_RESULT',
            phase=phase, profile=plan['profile'])
        if plan.get('recovery_check') == 'window_three_baselines' and not result['nonfinite']:
            from .b3_window_validation import reference_from
            result['reference'] = reference_from(body,plan['endpoint'])
        return result
