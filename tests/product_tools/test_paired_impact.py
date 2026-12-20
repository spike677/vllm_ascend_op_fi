"""Per-deployment symbols, archive identity, and byte-level export checks."""
from copy import deepcopy
from hashlib import sha256
import json
import os
import unittest
from unittest.mock import patch

from tools.service_validation.paired_binding import operator_path, starts
from tools.service_validation import paired_impact as impact
from dcatpfi_tools.service_paired_commands import render
from test_paired_commands import bound, environment


class _Locations:
    """Collect the requested symbols without importing arbitrary old code."""
    def __init__(self):
        self.functions={}

    def references(self,names):
        result=names.split()
        self.functions.update(dict.fromkeys(result))
        return result


class RoleMapping(unittest.TestCase):
    def row(self, task, mode):
        with patch.dict(os.environ,environment(task),clear=True):
            result,=[r for r in bound(task) if r['operation']['mode']==mode]
        return result

    def select(self,task,mode):
        return operator_path(_Locations(),{'functions':{}},self.row(task,mode))

    def test_reader_is_selected_at_the_consumer(self):
        regular=self.select('q4-dp-queries','previous')
        expert=self.select('q4-ep-stack','previous')
        self.assertEqual(regular['calculation'],['projection:transform_projection'])
        self.assertEqual(expert['calculation'],['expert_packets:previous_call'])
        self.assertNotIn('~ep_temporary:PacketSession.dispatch',expert['context'])
        self.assertIn('~ep_temporary:PacketSession.prepare_packet',expert['context'])
        self.assertNotIn('qsa_production:QsaProduction.qmm',expert['context'])
        self.assertIn('qsa_production:QsaProduction.qmm',regular['context'])
        self.assertIn('!quant_squeeze:_encode',self.select('q4-dp-queries','shared_int8')['calculation'])
        self.assertEqual(self.select('q4-ep-stack','shared_int8')['calculation'],['!quant_squeeze:shared_codes'])

    def test_snapshot_and_restart_are_separate(self):
        linear=self.select('q4-dp-scales','weight_scale')
        self.assertIn('persistent_write:linear_target',linear['calculation'])
        self.assertIn('projection_snapshots:SnapshotSet.restore',linear['context'])
        row=self.row('q4-ep-resident-scales','weight_scale')
        entry=dict(dedicated_command=row['public'],task=row['task'],writer=['write'],calculation=['peak'])
        m={'functions':{'peak':{}},'expert_links':dict(common=[],dedicated={'functions':[]},weight_scale=entry)}
        expert=operator_path(_Locations(),m,row)
        self.assertEqual(expert['calculation'],['peak'])
        self.assertIn('expert_encoding:scale_words',expert['context'])
        self.assertNotIn('expert_w8:targets',expert['context'])
        self.assertNotIn('projection_snapshots:SnapshotSet.restore',expert['context'])
        for wrong in (dict(row,recovery='BOUNDED_SNAPSHOT'),
                      dict(row,target_filter={'module_glob':'*.self_attn.*'}),
                      dict(row,operation=dict(row['operation'],gain=64.0))):
            with self.assertRaises(ValueError):
                operator_path(_Locations(),m,wrong)

    def test_reader_and_recovery_exclusions(self):
        row=self.row('q4-dp-cache','alias_lost_update')
        def path(item):
            v=dict(item['operation'],public=item['public'],name=item['internal'],calculation=[],
                   model_adapter=[],shared_adapter=[])
            m=dict(models={'q4':[{'variants':[v]}]},functions={})
            return operator_path(_Locations(),m,item)
        alias=path(row)
        self.assertEqual(alias['kind'],'state_transition')
        self.assertIn('cache_replica:_Readback.prove',alias['context'])
        self.assertNotIn('qsa_cache:QsaCache.packed',alias['context'])
        with self.assertRaises(ValueError):
            path(self.row('q4-dp-cache','tail_column'))

    def test_derived_docs_cannot_change_the_original_command(self):
        doc={'task':'q4-dp-persistent','profile':'isolated-q4-2x2'}
        with patch.dict(os.environ,environment(doc['task']),clear=True):
            doc['commands']=bound(doc['task'])
        raw=render(doc['commands'])
        doc['cfe_sha256']=sha256(raw).hexdigest()
        commands=(json.dumps(doc,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()
        doc.update(literal=raw.decode(),export={'cfe_sha256':doc['cfe_sha256']},
                   commands_sha256=sha256(commands).hexdigest())
        for row in doc['commands']:
            row['actual_84']={'elf':None}
        binding=dict(exports=[doc],profile=doc['profile'],planning=starts([doc]))
        self.assertEqual(len(impact.verify_exports(binding)),2)
        for k,v in (('task','q4-dp-scales'),('recovery','RESTART_REQUIRED'),
                    ('actual_84',{'elf':True}),('target_filter',{})):
            changed=deepcopy(binding)
            changed['exports'][0]['commands'][0][k]=v
            with self.assertRaises(ValueError):
                impact.verify_exports(changed)

    def test_no_cross_archive_completion(self):
        row=self.row('q4-dp-queries','previous')
        key=(row['task'],row['public'])
        row['historical_only']=[dict(archive='first',wheel='wheel',source='r',topology='tp',
                                       semantic_version=None,matching_version=None)]
        entry=dict(observed=row['operation'],internal=row['internal'],public=row['public'],
                   target_filter=row['target_filter'])
        run=dict(source='r',wheel='wheel',archive='first',task=row['task'],combinations=[entry],
                 actual_84=False,qualification_granted=False,field_elf_proven=False)
        prior=dict(runs={'r':run},with_prior=1,without_prior=[],combinations=1)
        refs,missing=impact.history({key:row},prior)
        self.assertFalse(missing)
        self.assertEqual(refs[key]['first','wheel']['version'],row['operation']['semantic_version'])
        for changed in (dict(run,archive='later'),dict(run,wheel='other'),
                        dict(run,combinations=[dict(entry,target_filter={})]),
                        dict(run,combinations=[entry,entry])):
            with self.assertRaises(ValueError):
                impact.history({key:row},dict(prior,runs={'r':changed}))

    def test_unchanged_operation_never_masks_a_changed_consumer(self):
        diff=impact.assessment({'calculation':['a'],'reader':['b'],'recovery':['c']},
                               {'b':{'status':'unresolved'},'c':{'status':'same_function_changed_module'}})
        self.assertEqual(diff['review'],['reader','recovery'])
        self.assertNotIn('qualification_granted',diff)

class JoinedCounts(unittest.TestCase):
    def test_latest_only_and_independent_groups(self):
        run=dict(members=[9,1,8,4],boots=['a','b','c','d'],tp=[[9,1],[8,4]],
                 ep=[[9,1,8,4] for _ in range(4)],software='installed',wheel='artifact',
                 service='a1',api_count=1,same_installation=True,review_sha256='old')
        def sample(h):
            return dict(attempts=h,hits=h,skips=0,consumed=h,failed=0,readers=h,reader=None)
        def wave(n):
            return [sample(x) for x in (n,n,0,0)]
        def proof(i,name):
            return dict(program=name,audit=True,bytes_verified=True,generation=i,
                        source_prefix=name,waves=[wave(1),wave(5)])
        pair=dict(cycles=[proof(1,'dcat'),proof(2,'dcatpfi-registry')],reader_contract='declared')
        def capture(r=run,entry=pair):
            return impact.evidence_counts(r,entry,implementation='installed',wheel='artifact')
        view=capture()
        self.assertEqual(view['members'],[9,1,8,4])
        self.assertEqual(view['tp'],[[9,1],[8,4]])
        self.assertEqual([x['consumed'] for x in view['endpoints']['dcat']['final_query']],[5,5,0,0])
        for bad in (dict(run,tp=[[9,1],[1,4]]),dict(run,boots=['a','b','c','a']),
                    dict(run,wheel='other'),dict(run,software='other'),dict(run,tp=[[9,1],[]])):
            with self.assertRaises(ValueError):
                capture(bad)
        stale=deepcopy(pair)
        stale['cycles'][1]['waves'][-1].pop()
        with self.assertRaisesRegex(ValueError,'PRIOR_MEMBERS'):
            capture(entry=stale)
        with self.assertRaisesRegex(ValueError,'PRIOR_PROGRAMS'):
            capture(entry=dict(pair,cycles=pair['cycles'][:1]))

    def test_preserve_ordered_tp_and_ep_rosters(self):
        members=[7,3,11,5]
        teams=[[7,3],[11,5]]
        ep=[3,5,7,11]
        run=dict(members=members,boots=list('abcd'),tp=teams,ep=[ep]*4)
        self.assertEqual(impact._ordered_teams(run),teams)
        for swapped in ([[3,7],[11,5]],teams[::-1],[[7,11],[3,5]],[[7,3,11,5],[]]):
            with self.subTest(tp=swapped),self.assertRaisesRegex(ValueError,'PRIOR_TEAMS'):
                impact._ordered_teams(dict(run,tp=swapped))
        for bad in (ep[::-1],ep[:-1],[3,5,7,91],None):
            with self.subTest(group=bad),self.assertRaisesRegex(ValueError,'PRIOR_EP'):
                impact._ordered_teams(dict(run,ep=[ep,ep,ep,bad]))
        for groups in ([[7,11],[3,5],[7,11],[3,5]],[None]*4):
            self.assertEqual(impact._ordered_teams(dict(run,ep=groups)),teams)

    def test_late_hit_and_idle_group_do_not_borrow_counts(self):
        def sample(h,c):
            return dict(attempts=c,hits=h,consumed=c,skips=c-h,failed=0,readers=c)
        def wave(h,c):
            return [sample(h,c),sample(0,c),sample(0,0),sample(0,0)]
        waves=[wave(0,1),wave(1,3),wave(1,4)]
        teams=[[9,1],[8,4]]
        evidence=impact._increments(waves,teams)
        self.assertEqual(evidence[0][0],dict(rank=9,hit_queries=[1],consumption_queries=[0,1,2]))
        self.assertEqual(evidence[0][1],dict(rank=1,hit_queries=[],consumption_queries=[0,1,2]))
        self.assertTrue(all(not m['hit_queries'] and not m['consumption_queries'] for m in evidence[1]))
        for invalid in (dict(failed=1),dict(hits=True),dict(attempts=2),dict(readers=-1),
                        dict(consumed=0),dict(skips=4)):
            drift=deepcopy(waves)
            drift[1][0].update(invalid)
            with self.subTest(value=invalid),self.assertRaisesRegex(ValueError,'PRIOR_COUNTS'):
                impact._increments(drift,teams)

    def test_one_scale_name_three_scopes(self):
        def item(task,*observations):
            return dict(task=task,public='weight.scale_corruption',parent={'row':21},
                        receipts=[dict(observed=dict(same_installation=val)) for val in observations])
        records=[item('q4-dp-scales',False,True),item('q4-dp-persistent',False),
                 item('q4-ep-resident-scales')]
        summary=impact.summarize(records)
        self.assertEqual(summary['public_count'],1)
        self.assertEqual(summary['row_scopes'],[
            dict(row=21,combinations=3,same_installation=1,prior_only=1,no_receipt=1)])
        self.assertEqual(summary['without_original'],[['q4-ep-resident-scales','weight.scale_corruption']])

    def test_blue_stack_is_not_column_dispatch(self):
        paths=impact.stack_paths(_Locations())
        self.assertIn('~ep_temporary:PacketSession.dispatch',paths['blue_tp1'])
        self.assertIn('~ep_scale:LayerHooks.visit',paths['stack_shared'])
        self.assertIn('~ep_stack_call:ColumnLayerSession.source',paths['field_tp_columns_wire'])
        self.assertFalse(set(paths['blue_tp1']) & set(paths['field_tp_columns_wire']))
