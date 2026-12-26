import contextlib, io, json, tempfile, unittest
from pathlib import Path
from subprocess import CompletedProcess as Resp, TimeoutExpired
from unittest.mock import Mock
from card_scan import inventory, preflight, snapshot, metrics, monitor, in_container
from unittest.mock import patch

SMI=''.join('| %s  910B4 | OK  |\n| 0  | pci | 0 0 / 0 2910 / 32768 |\n'
            '| No running processes found in NPU %s |\n'%(n,n) for n in (2,5))
EMPTY=Resp([],1,'','')
def device_scan(*results,sm=SMI,opened=EMPTY):
    return Mock(side_effect=[Resp([],0,sm,''),opened,EMPTY,Resp([],0,CID,''),*results])

CID='a'*64
def state(status='running',devices=()):
    return Resp([],0,json.dumps([dict(Id=CID,Name='/modelstress-fixture',State=dict(Status=status,Pid=73,Running=status=='running'),
        HostConfig=dict(Devices=[dict(PathOnHost='/dev/davinci'+str(d)) for d in devices]))]),'')
def scan(*results):
    return Mock(side_effect=[Resp([],0,CID,'')]+list(results))

class TestScan(unittest.TestCase):
    def test_complete(self):
        r=scan(state(),Resp([],0,'PID\n73\n102\n',''))
        self.assertEqual(inventory(r)[0][0][1],{73,102})
    def observed(self,*,holder=False,owner=None,sm=SMI,opened=EMPTY):
        scan=device_scan(state('running',[2,5]),Resp([],0,'PID 73',''),Resp([],0,sm,''),sm=sm,opened=opened)
        return snapshot(scan,owner=owner,alive=lambda pid:True,inspect_fds=lambda pids:{2:pids if holder else set(),5:set()})

    def test_passive_mapping(self):
        report=self.observed()
        self.assertFalse(report['foreign_pids'])
        item,=report['passive_mapped_containers']
        self.assertEqual((item['cards'],item['open_count']),([2,5],0))
        self.assertTrue(all(c['available'] for c in report['cards'].values()))

    def test_real_descriptor_or_fuser(self):
        for report in (self.observed(holder=True),self.observed(opened=Resp([],0,'73',''))):
            self.assertEqual(report['foreign_pids'],[73])
            self.assertFalse(report['cards'][2]['available'])
            self.assertFalse(report['passive_mapped_containers'])

    def test_compute_only_and_exact_owner(self):
        sm=SMI.replace('No running processes found in NPU 5','5  0 | 73 | Worker')
        self.assertEqual(self.observed(sm=sm)['foreign_pids'],[73])
        self.assertEqual(self.observed(sm=sm,owner=CID)['foreign_pids'],[])
        self.assertEqual(self.observed(sm=sm,owner=CID[:12])['foreign_pids'],[73])

    def test_short_lived_compiler_between_tables(self):
        stale=SMI.replace('No running processes found in NPU 2','2  0 | 91 | compiler')
        for check,live,busy in ((SMI,False,[]),(stale,False,[]),(stale,True,[91])):
            r=device_scan(state(),Resp([],0,'PID 73',''),Resp([],0,check,''),sm=stale)
            report=snapshot(r,owner=CID,alive=lambda pid:live,seen_owned={91})
            self.assertEqual(report['foreign_pids'],busy)
            self.assertEqual(report['expired_own_pids'],[] if busy else [91])

    def test_full_cgroup_only(self):
        with tempfile.TemporaryDirectory() as dst:
            p=Path(dst)/'91'
            p.mkdir()
            for path,expected in (('/docker/'+CID,True),('/system.slice/docker-'+CID+'.scope/foo',True),
                                  ('/docker/'+CID[:12],False),('/docker/'+CID+'0',False),('/',False)):
                (p/'cgroup').write_text('0::'+path+'\n')
                self.assertEqual(in_container(91,CID,Path(dst)),expected)
                self.assertFalse(in_container(91,CID[:12],Path(dst)))

    def test_new_child_between_tables(self):
        sm=SMI.replace('No running processes found in NPU 2','2  0 | 91 | Worker')
        for member,foreign in ((True,[]),(False,[91])):
            r=device_scan(state(),Resp([],0,'PID 73',''),sm=sm,opened=Resp([],0,'91',''))
            report=snapshot(r,owner=CID,member=lambda p,c:member and c==CID and p==91,seen_owned={91})
            self.assertEqual(report['foreign_pids'],foreign)
            self.assertEqual(report['cgroup_owned_pids'],[] if foreign else [91])

    def test_child_identified_on_second_read(self):
        sm=SMI.replace('No running processes found in NPU 2','2  0 | 91 | Worker')
        r=device_scan(state(),Resp([],0,'PID 73',''),Resp([],0,sm,''),sm=sm)
        report=snapshot(r,owner=CID,member=Mock(side_effect=[False,True]))
        self.assertFalse(report['foreign_pids'])
        self.assertEqual(report['cgroup_owned_pids'],[91])

    def test_hold_latched_before_next_generation(self):
        with tempfile.TemporaryDirectory() as dst:
            scan=Mock(side_effect=[self.observed(),self.observed(holder=True),self.observed()])
            self.assertTrue(monitor(dst,'ours',scan=scan)['passive_mapped_containers'])
            self.assertFalse((Path(dst)/'window-hold').exists())
            with self.assertRaisesRegex(RuntimeError,'DEVICE_CONFLICT'):
                monitor(dst,'ours',scan=scan)
            self.assertTrue((Path(dst)/'window-hold').is_file())
            with self.assertRaisesRegex(RuntimeError,'WINDOW_HOLD'):
                monitor(dst,'ours',scan=scan)
            self.assertEqual(scan.call_count,2)

    def test_running_trial_drains_then_refuses_next_inject(self):
        import sys
        tools=Path(__file__).resolve().parent
        with patch.object(sys,'path',[str(tools.parent),str(tools/'service_validation'),*sys.path]):
            import effects_trial as trial
        actions=[]
        def cli(args,**kwargs):
            actions.append(args[1].split()[0])
            return Resp(args,0,'{"confirmation":"all_groups"}','')
        def generate(folder,stage,mode):
            if stage=='active':
                with self.assertRaisesRegex(RuntimeError,'DEVICE_CONFLICT'):
                    monitor(folder.parent,CID,scan=lambda **kw:self.observed(holder=True))
                trial.check_window()
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial,'OUT',Path(tmp)), \
                patch.object(trial.sp,'run',cli), patch.object(trial,'wave',generate), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'EFFECT_WINDOW_HOLD'):
                trial.run_round('effect.repeat',False)
            self.assertEqual(actions,['inject','clean'])
            with self.assertRaisesRegex(ValueError,'EFFECT_WINDOW_HOLD'):
                trial.control(Path(tmp),'new','inject','effect.garbled')
            self.assertEqual(actions,['inject','clean'])

    def test_new_process_on_recheck(self):
        first=SMI.replace('No running processes found in NPU 5','5  0 | 91 | compiler')
        second=SMI.replace('No running processes found in NPU 2','2  0 | 92 | Worker')
        r=device_scan(state(),Resp([],0,'PID 73',''),Resp([],0,second,''),sm=first)
        self.assertEqual(snapshot(r,owner=CID,alive=lambda p:p!=91)['foreign_pids'],[92])

    def test_memory_and_health(self):
        for sm in (SMI.replace('2910','4096'),SMI.replace('OK','Alarm')):
            self.assertFalse(self.observed(sm=sm)['cards'][5]['available'])
        with self.assertRaisesRegex(RuntimeError,'NPU_PROCESS_TABLE'):
            metrics(SMI.split('No running')[0],2)

    def test_exit_race(self):
        for fresh in (state('exited'), Resp([],1,'[]','Error: No such object: '+CID)):
            r=scan(state(),Resp([],1,'','conflict'),fresh)
            self.assertEqual(inventory(r),([],[CID]))
    def test_empty_table_needs_fresh_exit(self):
        for fresh in (state('exited'), state('dead'), Resp([],1,'[]','Error: No such container: '+CID)):
            r=scan(state('running',[5]),Resp([],0,'PID\n',''),fresh)
            self.assertEqual(inventory(r),([],[CID]))
            self.assertEqual(r.call_args_list[-1].args[0],['docker','inspect',CID])

    def test_gone_is_not_an_idle_device_proof(self):
        r=device_scan(state('running',[5]),Resp([],0,'PID\n',''),state('exited'),opened=Resp([],0,'101',''))
        with tempfile.TemporaryDirectory() as dst, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'OPEN_DEVICE_OR_SCAN_ERROR:'):
                preflight(dst,r)

    def test_invalid_must_alert(self):
        for seq in ([state(),Resp([],1,'','failure'),state()],
                    [state(),TimeoutExpired('top',12)],
                    [state(),Resp([],0,'PID\n72','')],
                    [state(),Resp([],0,'PID\n',''),state('running',[2])],
                    [state(),Resp([],0,'PID\n',''),state('restarting')],
                    [state(),Resp([],0,'PID\n',''),Resp([],1,'','daemon down')],
                    [state(),Resp([],0,'PID\n',''),Resp([],1,'','Error: No such object: '+'b'*64)],
                    [state(),Resp([],0,'','')],
                    [state(),Resp([],1,'','gone'),Resp([],1,'','daemon down')]):
            r=device_scan(*seq)
            with tempfile.TemporaryDirectory() as dst, contextlib.redirect_stderr(io.StringIO()) as output:
                with self.assertRaises((ValueError,RuntimeError,TimeoutExpired)):preflight(dst,r)
                self.assertIn('CARD_SCAN_ALERT',output.getvalue())
                msg=json.loads((Path(dst)/'card-alerts.jsonl').read_text())
                self.assertEqual(msg['action'],'STOP_NEW_WINDOWS')
                self.assertTrue(all(c.args[0][1] in ('ps','inspect','top') for c in r.call_args_list[3:]))
