"""Public v3 policy execution for joint search, SFT witnesses and RL replay."""
import copy,time
import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import resize,pixel_sha256
from .solver import Objective


class PolicyV3Evaluator:
    def __init__(self,renderer,source,target,resource_recipe,source_id):
        self.renderer=renderer;self.source=np.asarray(source,np.float32)
        self.context=renderer.prepare(source,resource_recipe,source_id=source_id)
        # A v5 context's active frame changes with its absolute warp. These
        # original-source bindings remain stable across geometry proposals.
        self.original_source_sha256=pixel_sha256(self.source)
        self.original_canonical_rgb=self.context.frame.canonical_rgb.copy()
        self.identity=copy.deepcopy(self.context.identity)
        self.target=resize(target,self.context.frame.canonical_rgb.shape[:2])
        self.native_target=np.asarray(target,np.float32);self.objective=Objective(self.target)
        self.last=None;self.timings=[];self.render_timings=[];self.objective_timings=[];self.last_timing={}
        self.public_render_invocations=0;self.public_state_step_invocations=0;self.native_export_invocations=0
        self.native_state_export_invocations=0
        self.external_context_events=[]

    def note_external_context_event(self,name,known_renders,span_seconds,*,count_uncertain=False):
        self.external_context_events.append({'name':name,'known_public_renders':int(known_renders),
            'whole_helper_span_seconds':float(span_seconds),'count_uncertain':bool(count_uncertain)})

    def __call__(self,calls):
        start=time.monotonic();self.last_timing={};self.public_render_invocations+=1
        try:output,receipt=self.context.render(calls)
        finally:
            render_seconds=time.monotonic()-start;self.render_timings.append(render_seconds)
            self.last_timing={'render_seconds':render_seconds,'objective_seconds':0.}
        if self.context.identity!=self.identity:raise ValueError('pinned source/policy identity changed')
        metric_start=time.monotonic()
        try:metric=self.objective(output)
        finally:
            objective_seconds=time.monotonic()-metric_start;self.objective_timings.append(objective_seconds)
            self.last_timing['objective_seconds']=objective_seconds
        self.timings.append(time.monotonic()-start)
        self.last_timing={'render_seconds':render_seconds,'objective_seconds':objective_seconds}
        self.last=(self.context,output,receipt)
        return metric

    def replay(self,calls,export=False):
        metric=self(calls);_,output,receipt=self.last;state=self.context.state()
        self.public_state_step_invocations+=1;rl,rl_receipt=state.step(calls)
        self.public_state_step_invocations+=1;repeat,_=state.step(calls)
        if not np.array_equal(output,rl) or not np.array_equal(output,repeat):raise ValueError('SFT witness differs from repeated actual public RL execution')
        if receipt['program_sha256']!=rl_receipt['program_sha256']:raise ValueError('SFT/RL normalize to different programs')
        result={'metrics':metric,'output':output,'receipt':receipt,'prepared':self.context,
                'replay_status':'exact repeated public PolicyState replay',
                'program_sha256':receipt['program_sha256'],'model_calls':receipt['model_calls']}
        if export:
            start=time.monotonic();self.native_export_invocations+=1;native,native_receipt=self.context.render(calls,export=True)
            export_seconds=time.monotonic()-start
            if native.shape!=self.source.shape or not np.isfinite(native).all():raise ValueError('invalid actual native export')
            returned=resize(native,output.shape[:2]);difference=np.abs(returned-output)*255
            result['native_output']=native;result['native_receipt']=native_receipt
            result['export_diagnostics']={'seconds':export_seconds,'canonical_return_mean_code':float(difference.mean()),
                'canonical_return_p99_code':float(np.percentile(difference,99)),
                'canonical_return_max_code':float(difference.max()),
                'native_output_sha256':pixel_sha256(native),
                'human_final_native_metrics':Objective(self.native_target)(native) if native.shape==self.native_target.shape else None}
        return result

    def timing_receipt(self):
        return {'evaluations':len(self.timings),'mean_seconds':None if not self.timings else float(np.mean(self.timings)),
                'median_seconds':None if not self.timings else float(np.median(self.timings)),
                'p95_seconds':None if not self.timings else float(np.percentile(self.timings,95)),
                'render_seconds_sum':float(sum(self.render_timings)),'objective_seconds_sum':float(sum(self.objective_timings)),
                'public_render_invocations':self.public_render_invocations,'public_state_step_invocations':self.public_state_step_invocations,
                'native_export_invocations':self.native_export_invocations,
                'native_state_export_invocations':self.native_state_export_invocations,
                'external_context_events':self.external_context_events,
                'context_render_count_complete':not any(row['count_uncertain'] for row in self.external_context_events),
                'actual_public_context_render_total':self.public_render_invocations+self.public_state_step_invocations+self.native_export_invocations+
                    sum(row['known_public_renders'] for row in self.external_context_events)}
