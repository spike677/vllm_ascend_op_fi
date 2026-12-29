"""The terminal pair must come from the same observed, uncached prompt."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

from tools.service_validation.ep_terminal_review import inputs,prefill
from tools.service_validation.visual_cases import previous_samples,previous_request,request


class PreviousRequest(unittest.TestCase):
    def setUp(self):
        self.images=[dict(base64=str(n)) for n in range(7)]
        self.results=[]
        for i,seq in enumerate(([9,8,7,6],[9,8])):
            raw=json.dumps(previous_request(self.images[i],i),sort_keys=True).encode()
            usage=dict(prompt_tokens=len(seq),completion_tokens=4,prompt_tokens_details={'cached_tokens':0})
            self.results.append(dict(input_sha256=sha256(raw).hexdigest(),index=i,
                                response=dict(prompt_token_ids=seq,usage=usage)))
        self.first=previous_samples()[0]

    def test_pair(self):
        for a,b in previous_samples():
            self.assertEqual(previous_request(self.images[a],a),request(self.images[a],4))
            row=previous_request(self.images[b],b)
            self.assertEqual(row,dict(request(self.images[b],4),
                                      truncate_prompt_tokens=93,truncation_side='right'))
            self.assertNotIn('continue_final_message',row)
        self.assertEqual(inputs(self.images,self.results,self.first)[2]['tail'],[9,8])

    def test_not_a_prefix(self):
        self.results[1]['response']['prompt_token_ids'][-1]=7
        with self.assertRaisesRegex(ValueError,'CONTINUATION_PREFIX'):
            inputs(self.images,self.results,self.first)

    def test_wire_and_cache(self):
        self.results[1]['response']['usage']['prompt_tokens_details']['cached_tokens']=1
        with self.assertRaisesRegex(ValueError,'PROMPT_DRIFT'):
            inputs(self.images,self.results,self.first)
        self.results[1]['response']['usage']['prompt_tokens_details']['cached_tokens']=0
        self.results[0]['input_sha256']=self.results[1]['input_sha256']
        with self.assertRaisesRegex(ValueError,'PROMPT_DRIFT'):
            inputs(self.images,self.results,self.first)

    def test_remote_owner_and_local_dummy(self):
        layout=SimpleNamespace(members=(8,3),slots=((1,),(9,)))
        group=(3,8)
        rows=[[9]]*6+[[1],[1],[1],[1],[9],[9]]
        pair=[dict(step=4,extent=6,ids=rows,adjacent=1,reads=[
                    dict(role=role,eligible=1,changed=1,restored=1,source_intact=True)
                    for role in ('w13','w2')]) for _ in group]
        pair[0]['frame']=dict(dummy=True,requests=['placeholder'],counts=[6])
        pair[1]['frame']=dict(dummy=False,requests=['short','full'],counts=[2,4])
        expected=inputs(self.images,self.results,self.first)
        results=prefill(pair,group,layout,expected)
        self.assertEqual([(x['index'],x['owners'])for x in results],[(1,[8]),(0,[3])])
        pair[0]['reads'][0]['restored']=0
        with self.assertRaisesRegex(ValueError,'TERMINAL_RESTORE'):
            prefill(pair,group,layout,expected)
        pair[0]['reads'][0]['restored']=1
        pair[0]['adjacent']=0
        with self.assertRaisesRegex(ValueError,'TERMINAL_OWNER'):
            prefill(pair,group,layout,expected)
        pair[0]['adjacent']=1
        pair[1]['frame']['counts']=[3,3]
        with self.assertRaisesRegex(ValueError,'TERMINAL_LENGTH'):
            prefill(pair,group,layout,expected)
