import copy
import unittest
import test_framework_analysis as fixture
from framework_analysis.graph import graph
from framework_analysis.profile_review import evidence, validate


class Tests(unittest.TestCase):
    setUp=fixture.Tests.setUp
    put=fixture.Tests.put
    tree=fixture.Tests.tree
    def fixture(self):
        self.put('pkg','class Model:\n def forward(self,x):\n  q=produce(x)\n  return consume(q)\n')
        tree=self.tree();g=graph(tree,'pkg.Model');g.update(architecture='Model',image_digest='stack')
        c=dict(id='quant',role='quant',representation='unresolved',producer='produce',consumers=['consume'],
               conditions=['eager'],scope='one call',lifecycle='call-local',recovery='discard private value',
               adapter_status='REVIEW_REQUIRED',open_requirements=['dtype'],
               evidence=[evidence(tree,'pkg.Model.forward')],
               call_checks=[dict(symbol='pkg.Model.forward',callee='consume',positional_contains=['q'])])
        p=dict(schema='dcat.developer-model-profile.v1',implementation='pkg.Model',architecture='Model',
               image_digest='stack',executable=False,qualification_granted=False,components=[c])
        return tree,g,p

    def test_source_and_call_validation_is_not_semantic_approval(self):
        tree,g,p=self.fixture();r=validate(tree,g,p)
        self.assertEqual(r['status'],'SOURCE_CHECKS_PASSED')
        self.assertFalse(r['executable']);self.assertEqual(r['semantic_correctness'],'REQUIRES_ENGINEERING_REVIEW')

    def test_fabricated_call_line_sha_and_execution_claim_rejected(self):
        tree,g,p=self.fixture()
        edits=[lambda q:q.update(executable=True),
               lambda q:q['components'][0]['evidence'][0].update(start_line=999),
               lambda q:q['components'][0]['evidence'][0].update(sha256='0'*64),
               lambda q:q['components'][0]['call_checks'][0].update(callee='imagined'),
               lambda q:q['components'][0]['call_checks'][0].update(positional_contains=['different']),
               lambda q:q.update(architecture='Other')]
        for edit in edits:
            q=copy.deepcopy(p);edit(q)
            with self.assertRaises(ValueError):validate(tree,g,q)

    def test_source_mutation_after_ast_cache_is_rejected(self):
        tree,g,p=self.fixture()
        (self.root/'pkg.py').write_text('class Model: pass\n')
        with self.assertRaisesRegex(ValueError,'SOURCE_CHANGED_AFTER_PARSE'):
            validate(tree,g,p)


if __name__=='__main__':unittest.main()
