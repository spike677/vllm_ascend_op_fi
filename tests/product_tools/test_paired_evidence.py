"""Check cross-artifact drift with internally valid counts and fresh outer hashes."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from tools.service_release import paired_evidence as audit


class DeclaredSources(unittest.TestCase):
    def test_name_cannot_silently_change_sampling_algorithm_or_reader(self):
        v=dict(name='internal',public='sampling.noise_bias',mode='repeat_counter',
               primitive_id='repeat_counter',semantic_version='3.0.0',
               entry=dict(explicit_command='sampling.repeat_counter',parameter=dict(value=1)),
               consumer_role='choose_random_token',declared_reader='categorical_sample')
        op=dict(mode='repeat_counter',primitive_id='repeat_counter',semantic_version='3.0.0',gain=1)
        command=dict(internal='internal',public='sampling.repeat_counter',operation=op)
        readers=dict(choose_random_token='categorical_sample')
        audit._join_variant(command,v,readers)
        for wrong in (dict(public='sampling.noise_bias'),dict(operation=dict(op,gain=1.0)),
                      dict(operation=dict(op,semantic_version='3.1.0',primitive_id='exponential_noise'))):
            with self.assertRaisesRegex(ValueError,'DEPLOYMENT_VARIANT'):
                audit._join_variant({**command,**wrong},v,readers)
        with self.assertRaisesRegex(ValueError,'DEPLOYMENT_READER'):
            audit._join_variant(command,v,dict(choose_random_token='other'))

    def test_independent_scale_and_reader_paths(self):
        edge=audit._binding_points('q4-combined','previous_scale')
        scale=audit._binding_points('q4-combined','transfer')
        self.assertIn('PredecessorStep._deliver',edge)
        self.assertNotIn('PacketSession.consume',edge)
        self.assertIn('PacketSession.consume',scale)
        self.assertNotIn('History.commit',scale)
        self.assertIn('_Delivery.receive',audit._binding_points('q4-dp-head','output_inf'))
        self.assertIn('ReplicaAlias.run',audit._binding_points('q4-dp-cache','alias_lost_update'))
        self.assertNotIn('ReplicaAlias.run',audit._binding_points('q4-dp-cache','misdirect_kv'))
        with self.assertRaisesRegex(ValueError,'DEPLOYMENT_UNREVIEWED'):
            audit._binding_points('unknown','misdirect_kv')


class CrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Pin the earlier blue record set. This suite neither needs access to
        # raw device archives nor grants a deployment based on the summaries.
        root=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
        names=('build-dev179','paired-provenance-dev179a','paired-client-dev179c',
               'paired-client-delta-dev179','paired-upgrade-dev179','paired-binding-dev179',
               'mechanisms-dev179','paired-prior-dev179a','paired-impact-dev179a','variant-trace-dev169','paired-images-dev179')
        cls.files={}
        cls.data={}
        for key,name in zip(audit.INPUTS,names,strict=True):
            f=root/(name+'.json')
            raw=f.read_bytes()
            cls.files[key]=(f,sha256(raw).hexdigest())
            cls.data[key]=json.loads(raw)

    def test_whole_review_without_upgrading_history(self):
        r=audit.reconcile(self.files)
        self.assertFalse(r['qualification_granted'] or r['actual_84'] or r['field_elf_proven'])
        summary=r['summary']
        self.assertEqual(summary['endpoint_cycles'],{'dcat':50,'dcatpfi-registry':50})
        self.assertEqual(summary['unrecorded_fields'],{'primitive_id':11})
        self.assertEqual((summary['same_install'],summary['historical_only'],summary['missing']),(20,22,2))
        bad=dict(self.files,client=(self.files['client'][0],'0'*64))
        with self.assertRaisesRegex(ValueError,'INPUT_SHA'):
            audit.reconcile(bad)

    def test_same_name_does_not_share_recovery_or_selectors(self):
        task='q4-dp-scales'
        resident='q4-ep-resident-scales'
        name='weight.scale_corruption'
        variants=self.data['delta']['tasks']
        for field,reason in [('recovery','RECOVERY_SCOPE'),('command_sha256','SCOPE_OR_COMMAND')]:
            with self.subTest(field=field):
                replay=deepcopy(variants[task])
                replay['cases'][name][field]=variants[resident]['cases'][name][field]
                rows,=[x['commands'] for x in self.data['binding']['exports'] if x['task']==task]
                with self.assertRaisesRegex(ValueError,reason):
                    audit._cases(task,rows,audit._keyed(self.data['impact']['commands']),
                                 self.data['client']['windows']['profiles'][task],replay)

    def test_no_fallback_from_second_stack(self):
        for mutator,expected in (
            (lambda c:c['checks']['q3']['native']['config']['ingress']['cli'].reverse(),'NATIVE_REFERENCE'),
            (lambda c:c['checks']['q3']['checks']['profiles'].pop('q4-dp-attention'),'PROFILE_SET'),
            (lambda c:c['checks']['q3']['native'].update(api_count=True),'NATIVE_REFERENCE'),
            (lambda c:c['checks']['q3']['checks'].update(software='0'*64),'STATIC_IDENTITY')):
            c=deepcopy(self.data['client'])
            mutator(c)
            with self.assertRaisesRegex(ValueError,expected):
                audit._tasks(self.data['binding'],self.data['impact'],c,self.data['delta'],self.data['upgrade'])

    def test_wrong_gain_type_and_query_drift(self):
        prior=deepcopy(self.data['prior'])
        impact=deepcopy(self.data['impact'])
        inst=self.data['client']['windows']['installed']
        row,=[c for c in prior['runs']['qprod153-review.json']['combinations'] if c['recipe_row']==2]
        self.assertEqual(row['observed']['gain'],96)
        row['observed']['gain']=96.0
        with self.assertRaisesRegex(ValueError,'RUN_SEMANTICS'):
            audit._archive_refs(prior,impact,inst)
        row['observed']['gain']=96
        ref=next(r for cmd in impact['commands'] for r in cmd['receipts'] if r['original_join'])
        ref['observed']['endpoints']['dcat']['queries']+=1
        with self.assertRaisesRegex(ValueError,'ORIGINAL_COUNTS'):
            audit._archive_refs(prior,impact,inst)

    def test_cli_drift_with_unchanged_parsed_fields(self):
        for flag,bad in (('--api-server-count','2'),('--tensor-parallel-size','1'),
                         ('--max-num-seqs','8'),('--worker-extension-cls','other'),
                         ('--additional-config','{}'),('--middleware',None)):
            with self.subTest(flag=flag):
                client=deepcopy(self.data['client'])
                args=client['checks']['q3']['native']['argv']
                if bad is None:
                    args[-1],args[-3]=args[-3],args[-1]
                else:
                    args[args.index(flag)+1]=bad
                with self.assertRaisesRegex(ValueError,'NATIVE_COMMAND'):
                    audit._mirrors(self.data['images'],client,self.data['binding'],client['windows']['installed'])

    def test_image_export_and_synthetic_asgi_are_independent_evidence(self):
        client=self.data['client']
        for edit,reason in (
            (lambda p:p['ingress'].update(field_handler_tested=True),'IMAGE_INGRESS'),
            (lambda p:p['ingress'].update(inflight=1),'IMAGE_INGRESS'),
            (lambda p:p['ingress']['actual_stack'].reverse(),'IMAGE_INGRESS'),
            (lambda p:p['cli_export'].update(elf_executed=True),'IMAGE_TOOLCHAIN'),
            (lambda p:p['cli_export']['runs'][0].update(cfe_sha256='b'*64),'IMAGE_CFE'),
            (lambda p:p['cli_export']['runs'][0]['argv'].pop(),'IMAGE_CFE'),
            (lambda p:p['cli_export']['runs'].pop(),'IMAGE_EXPORT_SET')):
            with self.subTest(reason=reason):
                images=deepcopy(self.data['images'])
                edit(images['profiles']['q2'])
                with self.assertRaisesRegex(ValueError,reason):
                    audit._mirrors(images,client,self.data['binding'],client['windows']['installed'])

    def test_same_action_counts_with_a_different_check_file(self):
        c=deepcopy(self.data['client'])
        c['checks']['q3']['checks']['profiles']['q4-dp-scales']['sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'PROFILE_BYTES'):
            audit._tasks(self.data['binding'],self.data['impact'],c,self.data['delta'],self.data['upgrade'])

    def test_duplicate_preserves_count(self):
        rows=self.data['impact']['commands']
        with self.assertRaisesRegex(ValueError,'REPEATED_COMBINATION'):
            audit._keyed([*rows[:-1],rows[0]])
