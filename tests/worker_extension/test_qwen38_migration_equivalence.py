"""Relocation proof against the last pre-migration commit 03377819.

Expected digests are ASTs of original functions/classes with only relative
imports (and the two equivalent page-protocol bases) normalized.

The v1 failure-containment additions are removed ONLY for this relocation
comparison; their behavior is checked separately by failure-boundary tests.
This test does not claim byte identity or prove cross-release equivalence.
"""
import ast, hashlib, unittest
from pathlib import Path
from demoncat.runtime.vllm_ascend.worker_extension import qwen38

REFERENCES = [('weight_scale.py', 'WeightScaleProvider', 'b8736c45ec35fde7dc4b375e63cbaa4025537feab610fa1c4f2914f0a5f4b060'), ('kv_base.py', 'KVProvider', 'e011c99c9fbe2673d569f0f4a330577c042f23703c8d61f4ceb8ff8077fc8be7'), ('parameter_provider.py', 'Row21Provider', '20ba9a597c7b6958040c54a5a350a9a44027d2ac5121bb6c1c42ca6ba35fb946'), ('weight_body_provider.py', 'WeightBodyProvider', '9d5b601c263e40b6d60c2cd45348451f047f8eee5947087c9e78a3b1904607d0'), ('lm_head_provider.py', 'audit_sources', '306472717ae318478e29a66dd06fd4de188f3f86e1e78212d1c2692a2ed43826'), ('lm_head_provider.py', 'LMHeadProvider', '58e77c4f80c6c8c21e506ca1b4a7bd83c01bd95227f06542cd65b1ac292cbd73'), ('physical_storage_witness.py', 'PhysicalStorageWitness', '1af365891e13e6c6a38319db806505bbda5ed02e8ed4e83ec98dd9a3a013a7ea'), ('kv_rows_provider.py', 'outside_digest', '4b9768a98337084ec6810a7f5c3d226a032ec030778f40c1745709272ea083ed'), ('kv_rows_provider.py', 'Row14Provider', '623e70215044e1325c2c46914d5ae21732d3b3ddcc6216cd2ea3d8a2e96afa3b'), ('kv_misdirect_provider.py', 'choose_destination', '377aee61c1828fe86a7d07df286b4afbe392eb1de4c90ec8074c91813bc1b914'), ('kv_misdirect_provider.py', 'Row40Provider', '512d906f0ef9fd5266c78aeba97b5f12ac1839453a598a8b7102ea38edec68a5'), ('kv_byte_audit.py', 'KVByteAudit', '428a978a383517f618d0e48b7d7a48b7af1858746251901dadd4cba1354818d8'), ('kv_pre_rope.py', 'identity_cos_sin', '3c4a9bf42876d13f80eb58190541392a5101948d856b5895d8a5a60b07287528'), ('kv_pre_rope.py', 'PreRopeReference', '40c302ebeb90d5a9f73f9813f5f6864a97ec0beb2735bafbb7391cc340cd9756'), ('census.py', 'tensor_format', '85d20d066699f860703f304ddff3ef48b06e0b8cd913a6b5dbc0ee863919bb1a'), ('census.py', 'CensusExtension', '49fbcc1bd026aaea5d19b2e250b61a627f778d6356cde2b60d4250b74dbf660c'), ('kv_pages.py', 'KVPageExtension', 'e0a670ae8aff206435145cca3d18267775805b86b2f6ce42108f1adad1a7c949'), ('kv_pages.py', 'KVProductExtension', 'ae0d3b996d9ea8b1fbdaae1387d4b9d5580fbfdffacf74b06788c26297d5016f'), ('kv_engine.py', 'register', '5844b5ddde9cfde4e873f1dbcf2bb7826658210c80b4629d15b7a459b8c2ace4')]

class RelocationEquivalence(unittest.TestCase):
    def test_execution_guards_and_recovery_unchanged(self):
        root=Path(qwen38.__file__).parent
        for filename,symbol,expected in REFERENCES:
            with self.subTest(file=filename,symbol=symbol):
                tree=ast.parse((root/filename).read_text())
                node=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==symbol)
                class FailureAdditions(ast.NodeTransformer):
                    def visit_If(self,n):
                        expected=ast.parse("if getattr(getattr(self,'_model_failure_state',None),'first_failure',None) is not None:\n    return").body[0]
                        if symbol=='Row14Provider' and ast.dump(n)==ast.dump(expected):
                            # Explicit v1 failure-only no-new-write branch, not
                            # part of the earlier relocation equivalence claim.
                            return None
                        return self.generic_visit(n)
                    def visit_FunctionDef(self,n):
                        n.decorator_list=[d for d in n.decorator_list if not isinstance(d,ast.Name) or d.id not in ('provider_action','provider_query')]
                        return self.generic_visit(n)
                    def visit_With(self,n):
                        n=self.generic_visit(n)
                        n.items=[i for i in n.items if not (isinstance(i.context_expr,ast.Call)
                            and isinstance(i.context_expr.func,ast.Name) and i.context_expr.func.id in ('model_step','after_real_result'))]
                        return n if n.items else n.body
                node=FailureAdditions().visit(node)
                if symbol == 'LMHeadProvider':
                    changes=0
                    for item in ast.walk(node):
                        if isinstance(item,ast.Name) and item.id == 'LMHeadSamplerMode':
                            item.id='FullNormConsumerMode';changes+=1
                    self.assertEqual(changes,1, 'Only the separately tested LM-head sampler guard may differ')
                # R7 explicitly changes LM-head attribution policy, not its weight/recovery math.
                # Its new behavior is exercised by HeadWeight.test_formal_unknown_attribution.
                if symbol=='LMHeadProvider':
                    expected='0858f335edb5bb378eec22223b39321fdcabe9fbff7129678c3b51eab8b20fc6'
                if symbol=='KVProductExtension':
                    # B.2 intentionally adds a per-request notice index. Remove
                    # only those exact statements to retain the old-protocol
                    # comparison; live page ownership is separately exercised
                    # by test_persistent_worker_boundary.
                    additions=[ast.parse(s).body[0] for s in (
                        "if not hasattr(self,'_v2_page_notices'):self._v2_page_notices={}",
                        "self._v2_page_notices[payload['request_id']]=dict(self._v2_kv_notice)",
                        "if action=='before_free':self._v2_page_notices.pop(payload['request_id'],None)")]
                    method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='demoncat_kv_page_evidence')
                    for addition in additions:
                        matches=[n for n in method.body if ast.dump(n,include_attributes=False)==ast.dump(addition,include_attributes=False)]
                        self.assertEqual(len(matches),1,'Only the reviewed notice-index addition may differ')
                        method.body.remove(matches[0])
                self.assertEqual(hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest(),expected)
