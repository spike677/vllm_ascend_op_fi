import copy,json,unittest
from pathlib import Path
from b1_service import frontend_entries
from dcatpfi_tools.records import digest

class B1Frontend(unittest.TestCase):
    def test_environment_range_is_not_a_field_of_l3(self):
        doc={'records':[{'l3':{'mechanism':'18.api_half','registration_sha256':'a'*64},
                         'environment':{'range':{'max_context':1024,'max_tokens':4}}}]}
        old=copy.deepcopy(doc)
        caps={'18.api_half':[{'registration_sha256':'b'*64,'admission_record_sha256':'c'*64,
                             'range':{'max_context':8192,'max_tokens':64}}]}
        row=frontend_entries(doc,caps,'normal')[0]
        self.assertEqual(row['validated_range'],doc['records'][0]['environment']['range'])
        self.assertEqual(row['range'],caps['18.api_half'][0]['range'])
        self.assertEqual(doc,old)
        signature=row.pop('registration_sha256');self.assertEqual(signature,digest(row))
        self.assertEqual(frontend_entries(doc,caps,'unverified'),[])

    def test_missing_historical_range_is_not_synthesized(self):
        doc={'records':[{'l3':{'mechanism':'18.api_half','registration_sha256':'a'*64},'environment':{}}]}
        caps={'18.api_half':[{'registration_sha256':'b'*64,'admission_record_sha256':'c'*64,'range':{}}]}
        with self.assertRaises(KeyError):frontend_entries(doc,caps,'normal')
