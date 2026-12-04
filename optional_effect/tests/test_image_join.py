import hashlib
import unittest
from dcatpfi_effect.host import observed_logical_request
from dcatpfi_effect._vendor.effect_raw import canonical

class ImageJoin(unittest.TestCase):
    def rows(self, images):
        key=hashlib.sha256(canonical(dict(prompt=[1,2],images=images))).hexdigest()
        return key,[dict(rank=r,references={key:dict(prompt_token_ids=[1,2],image_identifiers=images)}) for r in (0,1)]
    def test_text_identity_unchanged(self):
        key,rows=self.rows([]);self.assertEqual(observed_logical_request(rows,[1,2]),key)
    def test_real_image_identity_is_used(self):
        key,rows=self.rows([{'content_sha256':'a'*64}]);self.assertEqual(observed_logical_request(rows,[1,2]),key)
        self.assertNotEqual(key,self.rows([])[0])
    def test_ambiguous_or_different_rank_images_refused(self):
        key,rows=self.rows([]);_,image=self.rows(['image'])
        with self.assertRaisesRegex(ValueError,'RANK_MISMATCH'):observed_logical_request([rows[0],image[1]],[1,2])
        rows[0]['references'].update(image[0]['references'])
        with self.assertRaisesRegex(ValueError,'AMBIGUOUS'):observed_logical_request(rows,[1,2])
