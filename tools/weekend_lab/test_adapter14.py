from test_position_groups import sample,unittest
from dcatpfi_tools.position_adapter import check_rules,candidates,predict


class TestStructural(unittest.TestCase):
    def setUp(self):
        self.rows=sample(4)
        self.r={'trial':[['methods','contains','read'],['dtype','eq','float32'],['calls','min',1]]}
        self.workers=[]
        for w in self.rows:
            w.update(pid=120+w['rank'],detached=True,modules={'odd':dict(cls='unfamiliar',features=dict(methods=['read']))},
                     events={'odd':dict(first=dict(dtype='float32'),calls=2)})
            item=dict(targets=[dict(name='odd')],recipe_sha256='f'*64,supported=True,environment=dict(allowed=True),
                      composition_gate=dict(eligible_for_role_trial=True))
            self.workers.append(dict(rank=w['rank'],ok=True,value=dict(recipes=dict(trial=item))))

    def test_weight_layout_join(self):
        key='b3.row2.weight_requant'
        for w,r in zip(self.workers,self.rows):
            rec=w['value']['recipes']
            rec[key]=rec.pop('trial')
            rec[key]['targets'][0]['weight_dtype']='torch.int8'
            r['params']={'odd.weight':dict(dtype='int8')}
        def state():return predict(self.rows,self.workers,{})['regression'][key]['state']
        self.assertEqual(state(),'MATCHED')
        self.rows[1]['params']['odd.weight']['dtype']='bfloat16'
        self.assertEqual(state(),'INCOMPATIBLE')
        self.rows[1]['params']['odd.weight']['dtype']='int8'
        self.workers[2]['value']['recipes'][key]['targets'][0]['weight_dtype']='torch.bfloat16'
        self.assertEqual(state(),'INCOMPATIBLE')

    def test_rank_and_live_gate(self):
        def check():return predict(self.rows,self.workers,self.r)['regression']['trial']
        self.assertEqual(check()['state'],'MATCHED')
        self.assertFalse(check()['qualification_granted'])
        self.rows[2]['events']['odd']['first']['dtype']='int8'
        self.assertEqual(check()['state'],'NO_MATCHER')
        self.workers[2]['value']['recipes']['trial']['environment']['allowed']=False
        self.assertEqual(check()['state'],'INCOMPATIBLE')
        self.workers.pop()
        self.assertRaisesRegex(ValueError,'RANK_SET',check)

    def test_unknown_and_refused_remain_developable(self):
        rules={**self.r,'new.target':self.r['trial']}
        for w in self.workers:
            w['value']['recipes']['trial'].update(supported=False,reason='PREVIOUS_REFUSAL')
        result=predict(self.rows,self.workers,rules)
        self.assertEqual(result['regression']['trial']['workers'][2]['reason'],'PREVIOUS_REFUSAL')
        self.assertNotIn('new.target',result['regression'])
        for entry in result['development'].values():
            self.assertFalse(entry['qualification_granted'])
            self.assertEqual(entry['shared'][0]['module'],'odd')
        del self.rows[1]['events']['odd']
        self.assertFalse(predict(self.rows,self.workers,rules)['development']['trial']['shared'])

    def test_no_identifier_rules(self):
        for k in ('cls','pattern','module','name','quant_impl','path'):
            self.assertRaisesRegex(ValueError,'STRUCTURAL',check_rules,{'trial':[[k,'eq','x']]})
        self.rows[2]['detached']=False
        self.assertRaisesRegex(ValueError,'INCOMPLETE',candidates,self.rows,self.r)


if __name__=='__main__':unittest.main()
