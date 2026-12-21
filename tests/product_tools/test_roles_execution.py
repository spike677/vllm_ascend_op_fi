"""Real paired control and CLI, synthetic Qwen4 CPU data plane."""
from unittest.mock import patch
import sys

import test_local_roles as local
import test_text_execution as common
from tools.service_validation import paired_text


class Entry(common.Entry):
    def configure(self,c):
        local.install(self,c)
        return local.roles.NAMES

    def replace_target(self):
        reader=self.case.runners[-1].third.mlp.shared_expert.down_proj
        reader.forward=lambda x:(x,None)

    def drive(self,i,key,data):
        sequences=[]
        for idx,r in enumerate(self.case.runners):
            with patch.dict(sys.modules,r.loaded):
                if idx//2!=self.answers%2:
                    r.execute_model(local.text.batch(positions=()),dummy_run=True)
                    continue
                ids=[]
                for positions in [[0,1,2],[3],[4],[5]]:
                    row=local.text.batch(key=key,positions=positions)
                    row.greedy=data['temperature']==0
                    out,counts=r.execute_model(row)
                    self.assertEqual(counts.tolist(),[1])
                    ids.append(int(out.sampled_token_ids[0,0]))
                sequences.append(ids)
        self.assertEqual(*sequences)
        self.tokens.append(sequences[0])
        return 3

    def infer(self,tag,endpoint,items):
        self.tokens=[]
        super().infer(tag,endpoint,items)
        for row,tokens in zip(self.files[tag],self.tokens,strict=True):
            row['tokens']=tokens
            row['response']['choices'][0]['token_ids']=tokens

    def test_entries(self):
        for name in self.names:
            for program in ('dcat','dcatpfi-registry'):
                result=paired_text.execute_entry(self,**self.variant(name),program=program)
                self.assertTrue(result['triggered'] and result['changed_all_workers'] and result['state_restored'])
                self.assertFalse(self.blocked or self.paused)
                if name!=local.roles.SAMPLING_NAME and len(self.case.runners[0].model.language_model.model.layers)>1:
                    self.assertTrue(result['all_sites_read'],result['missing_site_reads'][:1])
                if name==local.roles.SAMPLING_NAME:
                    self.assertEqual(sum(g['repeated_sequences'] for w in result['waves'] for g in w['groups']),4)
                    self.assertEqual(result['stats']['on_changed'],4)
                else:
                    self.assertEqual(result['stats']['on_changed'],0)
                self.assertEqual(result['stats']['effective'],0)
            review=common.paired_q4.review(self.doc,**self.variant(name))
            self.assertFalse(review['qualification_granted'])
        self.assertEqual(self.calls.count('applied'),4*len(self.names))

    def test_delivered_token_drift(self):
        name=local.roles.SAMPLING_NAME
        args=self.variant(name)
        paired_text.execute_entry(self,**args,program='dcat')
        label='dcat-'+args['public'].split('.')[-1]
        item=self.files[label+'-wave-1'][0]
        item['tokens'][0]=99
        item['response']['choices'][0]['token_ids'][0]=99
        with self.assertRaisesRegex(ValueError,'CDF_DELIVERY'):
            paired_text.cycle(self.doc,[self.view],self.files['permit-scope'],name,args['public'],
                              'dcat',self.case.owners)
