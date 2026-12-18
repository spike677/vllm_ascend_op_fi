"""One registered Q4 W4A8 expert site, DP AllGather, transient operands only.

The DP group already orders the score gather before the dispatcher. Both
workers write a one-use source record before entering it. Without a complete
pair, or with an unproved source range, leave the original operands alone.
"""
from pathlib import Path
import threading

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_binding import EP_INPUTS,EP_SHARED
from fault_injection.b3.service_projection_events import storage,require
from fault_injection.b3.service_routed_inputs import RoutedInput
from fault_injection.b3.service_v41_prebound import stream
from .service_ep_frames import FrameLog,frame_for
from .service_ep_scale import ExpertScaleSession,MAX_STEPS


class PacketSession(ExpertScaleSession):
    def __init__(self,runner,target,ops,spec,*,measure):
        inv=target.inventory
        require(inv.runner is runner and inv.ops is ops and not measure and inv.placement
                and inv.targets[target.scope.name] is target and target.scope.name in EP_INPUTS+EP_SHARED
                and target.facts['dispatch']['mode']==spec.mode,'EP_INPUT_SCOPE')
        self.setup(runner,target,ops,spec,measure)
        self.protected={storage(t) for pin in inv.cache.pins.values() for _,t,_ in pin.pointers}
        self.pages=None
        self.epoch=None

    def attach(self):
        from .service_dedicated_worker import environment
        from .service_dedicated_gate import read_record
        hold=read_record(environment()/'hold')
        name=self.module.scope.name
        require(self.pages is None and hold['key'][0]==self.group['run']==hold['service']
                and hold['key'][-1]==name and hold['stage']=='applied' and hold['action']=='enable'
                and hold['operation'],'EP_INPUT_HOLD')
        self.epoch=fingerprint([hold['key'],hold['operation'],self.inv.placement.identity])
        self.pages=FrameLog(Path('/dev/shm'),self.epoch,self.group['dp'],self.inv.identity['rank'],MAX_STEPS)
        try:
            super().attach()
        except BaseException:
            if self.pages is not None and not self.pins:
                self.pages.close()
                self.pages=None
            raise

    def detach(self):
        require(not self.recovery_required,'EP_UNVERIFIED_INPUT')
        super().detach()
        if self.pages is not None:
            self.pages.close()
            self.pages=None

    def source(self,frame):
        return frame_for(frame,self.runner)

    def check_pair(self):
        require(self.persistent is None and self.pages is not None,'EP_NO_PERSISTENT')
        pin=self.inv.cache.pins['experts',self.site.layer]
        pin.check_live(self.inv.cache.model,self.inv.cache.prefix)

    def begin(self):
        self.check_pair()
        self.pages.publish(self.steps,self.call['frame'])

    def gather(self,args,kw,out):
        t=self.call
        super().gather(args,kw,out)
        if t.get('scores') is out:
            # out.detach().cpu() completed in the parent. The native gather
            # therefore followed BOTH workers' publications, even on dummy steps.
            frames,t['origins'],t['spans']=self.pages.consume(self.steps,t['frame'],t['extent'])
            require(t['parts'][self.group['engine']]==t['part'],'EP_SCORE_SOURCE')
            t['frame_hash']=fingerprint(frames)
            valid={i for i,o in enumerate(t['origins']) if o is not None}
            require(valid.isdisjoint(t['bad_scores']),'EP_ACTIVE_SCORE')

    def dispatch(self,args,kw,out):
        super().dispatch(args,kw,out)
        t=self.call
        valid={i for i,o in enumerate(t['origins']) if o is not None}
        require(not valid or t['weights'][sorted(valid)].isfinite().all().item(),'EP_ACTIVE_PROB')
        t['input']=RoutedInput(self.spec,self.site,t,kw['token_dispatch_input'],out,stream(),
                self.protected,domain=(self.local[0],self.local[-1]+1,t['origins']))

    def observe(self,fn,base,*args,**kw):
        if self.thread!=threading.get_ident() or self.first_failure:
            return base(*args,**kw)
        if getattr(fn,'func',None)==self.gmm:
            fused,=fn.args
            return self.consume(base,args,kw,fused)
        result=super().observe(fn,base,*args,**kw)
        if fn==self.dispatch and not self.first_failure:
            return self.call['input'].out
        return result

    def consume(self,base,args,kw,fused):
        # An observer failure must not replay a real kernel or skip the
        # following collective. Preserve the first failure. A kernel error
        # or unknown in-place restoration still requires isolation.
        called=False
        completed=False
        def once(*a,**k):
            nonlocal called,completed,result
            require(not called,'EP_REPEAT_GMM')
            called=True
            result=base(*a,**k)
            completed=True
            return result
        result=None
        try:
            packet=self.call['input']
            out=packet.apply(once,args,kw,fused,stream)
            require(completed and out is result,'EP_OBSERVED_CALL')
            self.projected(fused,result)
        except Exception as exc:
            self.fail(exc)
            packet=self.call.get('input')
            if packet and packet.pending is not None and packet.pending.unverified:
                self.recovery_required=True
            if called and not completed:
                raise
            if not called:
                return once(*args,**kw)
        return result

    def finish(self,out):
        t=self.call
        packet=t['input']
        require(packet.pending is packet.emission is packet.packet is None
                and [e['role'] for e in packet.events]==['w13','w2'],'EP_PAIR')
        super().finish(out)
        self.records[-1].update(frame_hash=t['frame_hash'],reads=packet.events,
                slots=fingerprint(packet.rows.indices),owners=fingerprint(packet.rows.owners),
                adjacent=len(packet.batch.previous),previous=fingerprint(packet.batch.previous))

    def report(self):
        data=super().report()
        return dict(data,epoch=self.epoch,idle=data['idle'] and self.pages is None)
