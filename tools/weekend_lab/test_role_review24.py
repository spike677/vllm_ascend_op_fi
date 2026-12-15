"""Independent boundary proofs for text roles; output changes alone never pass."""
import unittest
from role_review24 import role_metrics


def example(reader,**metrics):
    m=dict(changed=2,changed_rows=1,reader=reader,operand='2'*64,**metrics)
    view=dict(source='1'*64,output='3'*64,per_request_output=['4'*64],
              detail=dict(code='CHANGED',metrics=m))
    return {'1-multi':view}


class Review(unittest.TestCase):
    def test_clip_needs_all_three_witnesses(self):
        recipe=dict(mode='position_clip',role='rotary',consumer='_forward_prepared')
        pairs=[[4095,4095],[4096,4095],[4097,4095]]
        data=example(recipe['consumer'],mapping=pairs)
        self.assertTrue(role_metrics(recipe,data))
        pairs.pop()
        self.assertFalse(role_metrics(recipe,data))
        pairs.append([4097,4096])
        with self.assertRaisesRegex(ValueError,'ROW_MAPPING'):
            role_metrics(recipe,data)
        recipe.update(mode='previous_position')
        with self.assertRaisesRegex(ValueError,'ROW_MAPPING'):
            role_metrics(recipe,data)
        pairs[:]=[[4097,4096]]
        self.assertTrue(role_metrics(recipe,data))

    def test_cache_consumer_proof(self):
        recipe=dict(mode='position_clip',role='rotary',consumer='npu_sparse_flash_mla')
        pairs=[[4095,4095,9,127],[4096,4095,7,0],[4097,4095,7,1]]
        data=example(recipe['consumer'],mapping=pairs)
        m=data['1-multi']['detail']['metrics']
        m.update(geometry=[300,128,1,512],cache_read='5'*64,reference=['3'*64,'4'*64],operand=['6'*64,'7'*64])
        self.assertTrue(role_metrics(recipe,data))
        pairs[1][-1]=1
        with self.assertRaisesRegex(ValueError,'SWA_COORD'):
            role_metrics(recipe,data)
        pairs[1][-1]=0
        m.update(cache_read='')
        with self.assertRaisesRegex(ValueError,'SWA_PUBLICATION'):
            role_metrics(recipe,data)

    def test_epsilon_and_projection(self):
        recipe=dict(mode='variance_under',role='norm',consumer='dsa_v41_forward')
        data=example(recipe['consumer'],epsilon=1e-6,weight_offset=0,reference='e'*64,
                     projected_q='f'*64,projected_qr='1'*64)
        self.assertTrue(role_metrics(recipe,data))
        m=data['1-multi']['detail']['metrics']
        m.update(epsilon=0)
        with self.assertRaisesRegex(ValueError,'MOMENT_INPUT'):
            role_metrics(recipe,data)
        m.update(epsilon=1e-6,projected_qr=None)
        with self.assertRaisesRegex(ValueError,'PROJECTION_READER'):
            role_metrics(recipe,data)
