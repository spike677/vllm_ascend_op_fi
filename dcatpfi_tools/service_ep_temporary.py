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
    page_class = FrameLog

    def __init__(self,runner,target,ops,spec,*,measure):
        inv=target.inventory
        require(inv.runner is runner and inv.ops is ops and not measure and inv.placement
                and inv.targets[target.scope.name] is target and target.scope.name in EP_INPUTS+EP_SHARED
                and target.facts['dispatch']['mode']==spec.mode,'EP_INPUT_SCOPE')
        self.setup(runner,target,ops,spec,measure)
        self.protected={storage(t) for pin in inv.cache.pins.values() for _,t,_ in pin.pointers}
        self.pages=None
        self.epoch=None
        self.route_observer=None

    def attach(self):
        from .service_dedicated_worker import environment
        from .service_dedicated_gate import read_record
        hold=read_record(environment()/'hold')
        name=self.module.scope.name
        require(self.pages is None and hold['key'][0]==self.group['run']==hold['service']
                and hold['key'][-1]==name and hold['stage']=='applied' and hold['action']=='enable'
                and hold['operation'],'EP_INPUT_HOLD')
        self.epoch=fingerprint([hold['key'],hold['operation'],self.inv.placement.identity])
        self.pages=self.page_class(Path('/dev/shm'),self.epoch,self.group['dp'],self.inv.identity['rank'],MAX_STEPS)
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
        if self.route_observer is not None:
            self.route_observer.observe(t['input'],kw['token_dispatch_input'],out,t,t['origins'],
                self.steps,self.site.layer,self.site.layer,'direct',self.site.path)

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
        if self.route_observer is not None:
            self.route_observer.received(packet,self.steps,self.site.layer,self.site.layer,'direct',self.site.path)
        self.records[-1].update(frame_hash=t['frame_hash'],reads=packet.events,
                slots=fingerprint(packet.rows.indices),owners=fingerprint(packet.rows.owners),
                adjacent=len(packet.batch.previous),previous=fingerprint(packet.batch.previous))

    def report(self):
        data=super().report()
        if self.route_observer is not None:
            data['numeric_sample']=self.route_observer.report()
        return dict(data,epoch=self.epoch,idle=data['idle'] and self.pages is None)


class StepPages(FrameLog):
    """Share only the scheduled frame, never expert choices or dispatches.

    Every layer still calls the real gather, and checks the local part before
    any changes. The first gather establishes both sources for this step.
    """
    def publish(self, step, frame):
        if step == self.sent + 1:
            super().publish(step, frame)
            self.current = None
            self.frame = frame
        else:
            require(step == self.seen == self.sent and self.current is not None
                    and frame == self.frame, 'EP_LAYER_SOURCE')

    def consume(self, step, local, extent):
        if self.current is None:
            self.current = super().consume(step, local, extent)
            self.extent = extent
        require(step == self.sent == self.seen and self.frame == local and self.extent == extent,
                'EP_LAYER_EXTENT')
        return self.current


class LayerSession(PacketSession):
    """A single dispatcher hook for all declared sites sharing that object."""
    page_class = StepPages
    layer_scope = True

    def __init__(self, runner, target, ops, spec, *, measure):
        super().__init__(runner, target, ops, spec, measure=measure)
        self.sites = self.inv.layers
        self.paths = [s.path for s in self.sites]
        dispatch = target.facts['dispatch']
        require(len(self.sites) > 1 and self.paths == dispatch['paths']
                and dispatch['layer_axis'] == 'ep_stack.1'
                and all(s.fused and s.comm is self.site.comm
                        and s.module.moe_config.dp_group is self.dp for s in self.sites),
                'EP_LAYER_DISPATCH')
        self.cursor = 0
        self.tracks = [[] for _ in self.sites]
        self.totals = [0 for _ in self.sites]

    def first_site(self, inv):
        return inv.layers[0]

    def bind_layers(self):
        from functools import partial
        for index, site in enumerate(self.sites):
            layer = self.inv.cache.model.get_submodule(self.inv.cache.prefix+'.'+str(site.layer))
            self._bind(layer.mlp, 'forward', partial(self.visit, index))
            self._bind(site.module, '_select_experts', partial(self.observe, partial(self.select, site)))

    def select(self, site, args, kw, out):
        require(self.site is site, 'EP_LAYER_SELECTOR')
        self.selection(args, kw, out)

    def visit(self, index, base, *args, **kw):
        if self.first_failure or self.active or self.cursor != index:
            if not self.first_failure:
                self.fail(ValueError('EP_LAYER_ORDER'))
            return base(*args, **kw)
        self.site = self.sites[index]
        self.records = self.tracks[index]
        self.total = self.totals[index]
        self.steps = self.completed = len(self.records)
        result = super().run(base, *args, **kw)
        self.totals[index] = self.total
        if not self.first_failure:
            self.cursor = (index + 1) % len(self.sites)
        return result

    def report(self):
        from fault_injection.b3.service_expert_layers import encode_layers
        # Reporting never blocks clean. A partial forward has no usable proof.
        row = super().report()
        row.update(paths=self.paths, records=[], frames=[])
        if not self.first_failure:
            try:
                require(not self.active and self.cursor == 0, 'EP_LAYER_SHORT_STEP')
                row.update(encode_layers(self.epoch, self.inv.identity['rank'], self.paths, self.tracks))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self.fail(exc)
                row['first_failure'] = self.first_failure
                row['attempts'].update(attempts=1, failed=1)
        return row
