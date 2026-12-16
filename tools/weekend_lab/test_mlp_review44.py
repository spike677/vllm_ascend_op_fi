import unittest
from mlp_review44 import samples
from service_trial21 import MLP_WHEEL,MLP_NAME,reviewed_scope,load_targets,catalogue


class Proof(unittest.TestCase):
    def test_measurement_is_required_only_in_its_own_instance(self):
        from service_audit20 import reader_metrics
        for role in ('mlp_output','expert_capacity','expert_routing'):
            recipe=dict(role=role)
            self.assertEqual(reader_metrics(recipe,{},[],native_measure=False),{})
            for mode in (True,None):
                with self.assertRaisesRegex(ValueError,'MISSING_READER_SAMPLE'):
                    reader_metrics(recipe,{},[],native_measure=mode)
            for records in (None, {'s':{}}):
                with self.assertRaisesRegex(ValueError,'UNEXPECTED_PRODUCT_SAMPLE'):
                    reader_metrics(recipe,records,[],native_measure=False)

    def test_validity_and_reversal(self):
        recipe=dict(role='mlp_output',consumer='attn_hyper_connection',mode='mlp_rows',gain=2)
        part=dict(start=0,stop=3,first=1,last=3,selected=1,changed=1,kept_nonzero=2,source='a'*64,operand='b'*64)
        m=dict(stride=2,reader=recipe['consumer'],branch='combine',reference='c'*64,operand='d'*64,
               residual_shape=[3,8192],output_shape=[3,8192],residual='a'*64,width=2048,channels=4,
               selected_rows=1,valid_rows=3,kept_rows=2,changed_rows=1,changed=1,segments=[part])
        raw={'1-multi':dict(source=m['reference'],output='e'*64,per_request_output=['f'*64],
                             detail=dict(code='CHANGED',metrics=m))}
        self.assertEqual(samples(recipe,raw)['1-multi'],m)
        for obj,key,bad in ((part,'first',2),(part,'selected',2),(part,'operand',part['source']),
                            (m,'branch','hc_post'),(m,'reader','npu_hc_post'),(m,'kept_rows',1),
                            (m,'stride',4),(recipe,'gain',4),(m,'output_shape',[3,2048]),(part,'kept_nonzero',3)):
            old=obj[key]
            with self.subTest(key=key),self.assertRaises(ValueError):
                obj[key]=bad
                samples(recipe,raw)
            obj[key]=old

        # A changed single-row step alone, or a second sequence whose
        # unselected rows were already zero, cannot establish partial loss.
        part['kept_nonzero']=0
        with self.assertRaisesRegex(ValueError,'MISSING_RETAINED_CONTROL'):
            samples(recipe,raw)

    def test_deployment_scope(self):
        build={'sha256':MLP_WHEEL}
        self.assertEqual(len(catalogue(build)),18)
        for model in ('q4','v41'):
            self.assertEqual(load_targets(MLP_WHEEL,model),(MLP_NAME,))
            for operation in ('roles','roles-measure','roles-load'):
                self.assertEqual(reviewed_scope(build,dict(model=model,operation=operation)),{MLP_NAME})
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                reviewed_scope(build,dict(model=model,operation='roles-long'))
