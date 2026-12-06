import copy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from action_units_v2 import digest
from policy_probability_v1 import CardinalityBernoulli
from policy_parametric_split_events_v1 import SplitNumericalHold
from . import CurveProgramRegistry, CurveProgramHeld, PreparedCurveValueContext, run_curve_events, curve_program_config, CHANNELS, FIELDS, SPLIT_FIELDS, query

E = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class CurveProgramEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.schema = json.loads((E/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']
        cls.registry = CurveProgramRegistry(cls.schema)

    def calls(self, curves=None, **params):
        if curves is not None: params['curves'] = curves
        return [{'op': 'curves', 'params': params}]

    def supplier(self, *, gradients=False):
        calls = []
        def collect(stage, plan):
            calls.append((stage, copy.deepcopy(plan)))
            result = {}
            for e in plan:
                h = self.registry.heads[e['query']['head']]
                values = torch.zeros(h.output_width, dtype=torch.float64)
                if h.kind == 'normal': values[0] = h.defaults[0]; values[1] = math.log(20.)
                if stage == 'G': values[:] = -5.
                result[e['event_path']] = values.requires_grad_(gradients)
            return result
        collect.calls = calls
        return collect

    def run_events(self, teacher=None, **options):
        return run_curve_events(self.registry, (-1,), self.supplier(),
            conditioning_sha256=digest('fixed source/context identity'), distribution_identity_sha256=digest('actual raw role'),
            teacher=self.registry.prepare(teacher) if teacher is not None else None, **options)

    def test_config_exact_native_heads_all255_fields_and16_channel_subsets(self):
        config = curve_program_config(self.schema, memory_width=8, memory_layers=(0,), width=8, layers=1, attention_heads=2, feedforward_width=16)
        heads = {h.name: h for h in config.heads}
        self.assertEqual(len(heads['curves_fields'].values), 255)
        self.assertEqual(len(heads['curves_channels'].values), 16)
        self.assertIn((), heads['curves_channels'].values)
        self.assertEqual(heads['coverage_curve_x'].output_width, 256)
        self.assertEqual(heads['coverage_curve_y'].values, tuple(range(256)))
        self.assertTrue(config.operations[0].global_allowed and config.operations[0].local_allowed)

    def test_entire_S_joint_mass_normalizes_including_absent_and_explicit_empty(self):
        heads = self.registry.heads
        presence = heads['curves_presence'].distribution(torch.tensor([.7], dtype=torch.float64))
        fields = heads['curves_fields'].distribution(torch.linspace(-1., 1., 255, dtype=torch.float64))
        channels = heads['curves_channels'].distribution(torch.linspace(.4, -.7, 16, dtype=torch.float64))
        total = presence.log_prob(False).exp(); paths = 1
        for selected in heads['curves_fields'].values:
            base = (presence.log_prob(True)+fields.log_prob(selected)).exp()
            if 'curves' in selected:
                total = total+base*sum(channels.log_prob(choice).exp() for choice in heads['curves_channels'].values); paths += 16
            else: total = total+base; paths += 1
        self.assertAlmostEqual(float(total), 1., places=13); self.assertEqual(paths, 2176)

    def test_omitted_object_empty_object_and_absent_call_are_distinct_events(self):
        programs = [[], self.calls(ParametricDarks=0.), self.calls({}), self.calls({}, ParametricDarks=0.)]
        results = [self.run_events(calls) for calls in programs]
        self.assertEqual([len(r['curve_calls']) for r in results], [0, 1, 1, 1])
        self.assertEqual([r['scores']['stage_event_counts']['S'] for r in results], [1, 2, 3, 3])
        self.assertEqual([r['raw_collections'] for r in results], [{'S':1,'G':0,'V':0},{'S':1,'G':0,'V':1},{'S':1,'G':0,'V':0},{'S':1,'G':0,'V':1}])
        self.assertNotEqual(results[1]['curve_calls'], results[3]['curve_calls'])

    def test_selection_rejects_missing_or_extra_channel_and_noncanonical_fields(self):
        r = self.registry
        for fields, channels in [((), None), (('curves',), None), (('ParametricDarks',), ()), (('curves','ParametricDarks'), ())]:
            with self.assertRaises(ValueError): r.selection(fields, channels, target_slot=-1)
        with self.assertRaises(ValueError): r.selection(('curves',), (), target_slot=-1, present=False)
        p, f, c = r.S_plan(-1)
        with self.assertRaises(ValueError): r.selection_from_values({p['event_path']:False, c['event_path']:()}, target_slot=-1)

    def test_x_vector_normalizer_matches_full_binomial_support_and_draw_cardinality(self):
        logits = torch.zeros(256, dtype=torch.float64)
        law = CardinalityBernoulli(logits, 2, 64)
        expected = torch.logsumexp(torch.tensor([math.lgamma(257)-math.lgamma(k+1)-math.lgamma(257-k) for k in range(2,65)], dtype=torch.float64), 0)-256*math.log(2.)
        self.assertAlmostEqual(float(law.log_normalizer()), float(expected), places=11)
        value = law.sample(torch.Generator().manual_seed(88))
        self.assertEqual(len(value),256); self.assertTrue(2 <= sum(value) <= 64)

    def test_V_queries_follow_actual_G_x_coordinates_without_teacher_lookahead(self):
        selected = [self.registry.selection(('curves',), (CHANNELS[0],), target_slot=-1)]
        g = self.registry.G_plan(selected)[0]
        a = [i in (3,200) for i in range(256)]; b = [i in (0,7,255) for i in range(256)]
        pa = self.registry.V_plan(selected,{g['event_path']:a}); pb = self.registry.V_plan(selected,{g['event_path']:b})
        self.assertEqual([e['x']for e in pa],[3,200]);self.assertEqual([e['x']for e in pb],[0,7,255])
        for e in pa+pb:self.assertEqual(query(e).record_index,e['x'])
        self.assertNotEqual({e['event_path']for e in pa},{e['event_path']for e in pb})
        with self.assertRaises(ValueError): self.registry.V_plan(selected,{})

    def test_per_channel_y_chain_resets_and_every_conditional_normalizes(self):
        selected=[self.registry.selection(('curves',),CHANNELS[:2],target_slot=-1)]
        g={e['event_path']:[i in (0,255)for i in range(256)]for e in self.registry.G_plan(selected)}
        plan=self.registry.V_plan(selected,g);raw=torch.linspace(-1.,1.,256,dtype=torch.float64);previous={}
        for i,e in enumerate(plan):
            law=self.registry.value_law(e,raw,selections=selected,g_values=g,previous_values=previous)
            self.assertAlmostEqual(float(sum(law.log_prob(v).exp()for v in law.values)),1.,places=13)
            if i%2==0:self.assertIsNone(e['previous_event_path']);self.assertIn(0,law.values)
            else:self.assertEqual(law.values,tuple(range(250,256)))
            previous[e['event_path']]=250 if i%2==0 else 255

    def test_split_native_order_and_omitted_future_defaults_remain_causal(self):
        r=self.registry; fields=tuple(sorted((*SPLIT_FIELDS,'curves')))
        selected=[r.selection(fields,(),target_slot=-1)];plan=r.V_plan(selected,{})
        self.assertEqual([e['field']for e in plan],list(SPLIT_FIELDS))
        raw=torch.tensor([50.,math.log(20.),0.,0.],dtype=torch.float64)
        first=r.value_law(plan[0],raw,selections=selected,g_values={},previous_values={})
        second=r.value_law(plan[1],raw,selections=selected,g_values={},previous_values={plan[0]['event_path']:60.25})
        self.assertEqual((first.previous,first.following),(0.,99.));self.assertEqual(second.previous,60.25);self.assertNotIn(50.,second.atoms)
        with self.assertRaises(ValueError): r.value_law(plan[1],raw,selections=selected,g_values={},previous_values={e['event_path']:v for e,v in zip(plan,(20.,50.,75.))})
        selection=[r.selection((SPLIT_FIELDS[0],),None,target_slot=-1)];entry=r.V_plan(selection,{})[0]
        self.assertEqual(r.value_law(entry,raw,selections=selection,g_values={},previous_values={}).following,50.)

    def test_complete_mixed_original_preserves_masks_types_omissions_aliases_and_order(self):
        calls=[{'op':'mask','params':{'name':'my local mask','spec':{'kind':'linear','zero':[0.,-0.],'full':[1.,0.]}}},
            {'op':'exposure','params':{'Exposure2012':-.0}},
            {'op':'curves','params':{'ParametricShadowSplit':20.125,'ParametricMidtoneSplit':50.,'ParametricHighlightSplit':90,
                'curves':{CHANNELS[0]:[[0.,1.],[255.,254.]],CHANNELS[1]:[[4,0],[200,255]]}}},
            {'op':'curves','params':{'target':'my local mask','ParametricDarks':-.0,'curves':{}}}]
        before=digest(calls); p=self.registry.prepare(calls)
        restored=p.restore_original(g_values=p.original_G,v_values=p.original_V)
        self.assertEqual(digest(restored),before);self.assertEqual(digest(calls),before)
        self.assertIs(type(restored[2]['params']['curves'][CHANNELS[0]][0][0]),float)
        self.assertIs(type(restored[2]['params']['ParametricHighlightSplit']),int)
        self.assertEqual(restored[3]['params']['target'],'my local mask')
        self.assertEqual(digest(p.restore_original(completed_calls=p.bound_calls)),before)

    def test_noncurve_controls_are_retained_literal_and_outside_declared_compiler_scope_hold_whole(self):
        calls=self.calls({})+[{'op':'look','params':{'name':'none'}}]
        # Use an actual registered look name rather than inventing one.
        definition=next(a for a in self.schema['$defs']['call']['oneOf']if a['properties']['op']['const']=='look')
        calls[1]['params']['name']=definition['properties']['params']['properties']['name']['enum'][0]
        p=self.registry.prepare(calls);self.assertEqual(digest(p.restore_original()),digest(calls))
        bad=self.calls({})+[{'op':'warp','params':{}}];before=digest(bad)
        with self.assertRaises(ValueError):self.registry.prepare(bad)
        self.assertEqual(digest(bad),before)

    def test_actual_teacher_run_independent_reference_replay_and_live_raw_gradients(self):
        calls=self.calls({CHANNELS[0]:[[0.,5.],[255.,240.]]},ParametricDarks=5.25,ParametricShadowSplit=20.5,ParametricMidtoneSplit=55.25,ParametricHighlightSplit=90.)
        p=self.registry.prepare(calls); collect=self.supplier(gradients=True);saved={}
        def actual(stage,plan):saved[stage]=collect(stage,plan);return saved[stage]
        a=run_curve_events(self.registry,(-1,),actual,conditioning_sha256=digest('actualcontext'),distribution_identity_sha256=digest('editor'),teacher=p)
        def reference(stage,plan):return {k:v.detach().clone()for k,v in saved[stage].items()}
        b=run_curve_events(self.registry,(-1,),reference,conditioning_sha256=digest('actualcontext'),distribution_identity_sha256=digest('reference'),replay={'trace':json.loads(json.dumps(a['trace']))})
        self.assertEqual(a['trace']['steps'],b['trace']['steps']);self.assertEqual(a['curve_calls'],b['curve_calls'])
        torch.testing.assert_close(a['scores']['whole_log_prob'],b['scores']['whole_log_prob'],rtol=0,atol=0)
        self.assertEqual(a['raw_collections'],{'S':1,'G':1,'V':1});self.assertEqual(digest(a['restored_original_calls']),digest(calls))
        gradients=torch.autograd.grad(a['scores']['whole_log_prob'],tuple(v for stage in saved.values()for v in stage.values()),allow_unused=True)
        self.assertTrue(all(g is None or bool(torch.isfinite(g).all())for g in gradients));self.assertTrue(any(g is not None and bool(g.abs().sum()>0)for g in gradients))

    def test_sampler_generates_one_actual_G_conditioned_V_bundle_without_hidden_forwards(self):
        collect=self.supplier();result=run_curve_events(self.registry,(-1,),collect,conditioning_sha256=digest('context'),distribution_identity_sha256=digest('raw'),generator=torch.Generator().manual_seed(4))
        self.assertFalse(result['stopped']);self.assertEqual(len({s for s,_ in collect.calls}),len(collect.calls))
        self.assertEqual(result['additional_neural_forwards'],0)
        if result['curve_calls']:
            self.registry.prepare(result['curve_calls'])

    def test_remaining_minima_and_unresolved_mask_nodes_count_without_pruning_x_law(self):
        selected=[self.registry.selection(('curves',),CHANNELS[:2],target_slot=-1)]
        plan=self.registry.G_plan(selected);g={plan[0]['event_path']:[i<64 for i in range(256)]}
        bound=self.registry.completion_bound(selected,actual_G=g,noncurve_operation_calls=2,masks=3,noncurve_points=10,unresolved=('polygon','leaf'))
        self.assertEqual(bound['minimum_calls'],6);self.assertEqual(bound['minimum_points'],80)
        self.assertEqual(self.registry.heads['coverage_curve_x'].maximum,64)
        self.assertEqual(len(plan),2)

    def test_S_count_stop_retains_scored_prefix_and_calls_no_G_or_V_supplier(self):
        result=self.run_events(self.calls({}),noncurve_operation_calls=128)
        self.assertTrue(result['stopped']);self.assertIsNone(result['curve_calls'])
        self.assertEqual(result['raw_collections'],{'S':1,'G':0,'V':0});self.assertEqual(result['trace']['steps'][-1]['packet']['reason'],'minimum_calls')

    def test_first_actual_G_vector_stop_preserves_remaining_minima_and_no_later_draws(self):
        curves={channel:[[i,i]for i in range(64)]for channel in CHANNELS}
        result=self.run_events(self.calls(curves),noncurve_points=1000)
        self.assertTrue(result['stopped']);self.assertEqual(len(result['G_values']),1)
        self.assertEqual(result['raw_collections'],{'S':1,'G':1,'V':0});self.assertEqual(result['trace']['steps'][-1]['packet']['minimum_points'],1070)
        self.assertEqual(result['trace']['steps'][-1]['packet']['reason'],'minimum_points')

    def test_complete_V_raw_preflight_rejects_future_overflow_before_any_rng(self):
        p=self.registry.prepare(self.calls({},**dict(zip(SPLIT_FIELDS,(20.,50.,80.)))))
        plan=self.registry.V_plan(p.selected,p.original_G);raws={e['event_path']:torch.tensor([50.,0.,0.,0.],dtype=torch.float64)for e in plan}
        raws[plan[-1]['event_path']][1]=1000.
        with patch('torch.multinomial',side_effect=AssertionError('RNG before full preflight')):
            with self.assertRaises(SplitNumericalHold):self.registry.validate_value_collection(plan,raws)
        self.assertEqual(p.restore_original(),self.calls({},**dict(zip(SPLIT_FIELDS,(20.,50.,80.)))))

    def test_collection_mutation_nonfinite_missing_inference_and_future_values_hold(self):
        p=self.registry.prepare(self.calls({},ParametricDarks=0.));plan=self.registry.V_plan(p.selected,{})
        raws={plan[0]['event_path']:torch.zeros(4,dtype=torch.float64)};guard=self.registry.validate_value_collection(plan,raws)
        raws[plan[0]['event_path']].add_(1)
        with self.assertRaises(ValueError):guard.verify()
        with self.assertRaises(ValueError):self.registry.validate_value_collection(plan,{})
        with torch.inference_mode():inference={plan[0]['event_path']:torch.zeros(4,dtype=torch.float64)}
        with self.assertRaises(ValueError):self.registry.validate_value_collection(plan,inference)
        with self.assertRaises(ValueError):self.registry.value_law(plan[0],torch.zeros(4),selections=p.selected,g_values={},previous_values=p.original_V)

    def test_continuous_split_and_tone_default_collisions_hold_without_retry(self):
        tone=self.registry.heads['coverage_curves_ParametricDarks'].distribution(torch.tensor([0.,math.log(20.),0.,0.],dtype=torch.float64))
        with patch('torch.multinomial',return_value=torch.tensor([0]))as component,patch('torch.randn',return_value=torch.tensor(0.,dtype=torch.float64))as normal:
            with self.assertRaises(SplitNumericalHold)as held:self.registry.sample_value(tone,torch.Generator().manual_seed(1))
        self.assertEqual(held.exception.terminal,'numerical_hold');self.assertEqual(component.call_count,1);self.assertEqual(normal.call_count,1)
        selected=[self.registry.selection((SPLIT_FIELDS[1],),None,target_slot=-1)];entry=self.registry.V_plan(selected,{})[0]
        law=self.registry.value_law(entry,torch.tensor([50.,math.log(20.),0.,0.],dtype=torch.float64),selections=selected,g_values={},previous_values={})
        with patch('torch.multinomial',return_value=torch.tensor([0]))as component,patch('torch.randint',return_value=torch.tensor(2**52))as uniform:
            # First component can be atom or continuous: identify it explicitly.
            continuous=next(i for i,(atom,_)in enumerate(law._components)if atom is None)
            component.return_value=torch.tensor([continuous])
            with self.assertRaises(SplitNumericalHold):self.registry.sample_value(law,torch.Generator().manual_seed(1))
        self.assertEqual(component.call_count,1);self.assertEqual(uniform.call_count,1)

    def test_literal_schema_and_returned_projection_mutation_cannot_change_original(self):
        p=self.registry.prepare(self.calls({},ParametricDarks=0.));before=p.original_sha256
        copies=[p.bound_calls,p.transport,p.symbols,p.selected,p.original_S,p.original_G,p.original_V]
        for value in copies:
            if type(value)is dict:value.clear()
            else:value.clear()
        self.assertEqual(digest(p.restore_original()),before)
        r=CurveProgramRegistry(self.schema);r.schema['$defs']['call']['oneOf'][0]['type']='array'
        with self.assertRaises(ValueError):r.verify()

    def test_valid_but_wrong_split_template_swap_holds_before_any_collection(self):
        r=CurveProgramRegistry(self.schema)
        r._split_templates[(SPLIT_FIELDS[0],)]=r._split_templates[(SPLIT_FIELDS[1],)]
        with self.assertRaises(ValueError):r.verify()

    def test_complete_teacher_budget_context_is_derived_and_cannot_be_undercounted(self):
        calls=[{'op':'mask','params':{'name':'m','spec':{'kind':'linear','zero':[0,0],'full':[1,0]}}},
            {'op':'exposure','params':{'Exposure2012':1.}},*self.calls({})]
        p=self.registry.prepare(calls)
        self.assertEqual(p.resource_context,{'noncurve_operation_calls':1,'masks':1,'noncurve_points':2})
        result=self.run_events(calls)
        packet=result['trace']['steps'][-1]['packet'];self.assertEqual(packet['minimum_calls'],3);self.assertEqual(packet['minimum_points'],2)
        with self.assertRaises(ValueError):self.run_events(calls,noncurve_operation_calls=0)

    def batch(self, registry, calls, **overrides):
        return registry.metadata_batch(calls,**({'max_records':32,'max_input_bytes':4*1024**2,'max_total_calls':4096,'max_total_curve_points':32768}|overrides))

    def context(self, registry=None, *, calls=None, gradients=False, **overrides):
        r=self.registry if registry is None else registry
        calls=self.calls({CHANNELS[0]:[[0.,5.],[255.,240.]]},ParametricDarks=5.25,ParametricShadowSplit=20.5,ParametricMidtoneSplit=55.25,ParametricHighlightSplit=90.)if calls is None else calls
        p=r.prepare(calls);plan=r.V_plan(p.selected,p.original_G);raws={}
        for e in plan:
            h=r.heads[e['query']['head']];raw=torch.linspace(-.3,.4,h.output_width,dtype=torch.float64)
            if h.kind=='normal':raw=torch.tensor([h.defaults[0],math.log(20.),.2,-.3],dtype=torch.float64)
            raws[e['event_path']]=raw.requires_grad_(gradients)
        ctx=r.prepare_value_context(p.selected,p.original_G,raws,**({'max_events':1143,'max_raw_bytes':8*1024**2,'max_plan_bytes':4*1024**2}|overrides))
        return p,plan,raws,ctx

    def consume_context(self,p,plan,ctx):
        values={};terms=[]
        for e in plan:
            law=ctx.law(e,previous_values=values);value=p.original_V[e['event_path']]
            terms.append(law.log_prob(value));values[e['event_path']]=value
        return values,sum(terms,torch.tensor(0.,dtype=torch.float64))

    def test_batched_metadata_matches_public_complete_projection_and_types(self):
        programs=[[],self.calls({}),self.calls(ParametricDarks=-0.),
            self.calls({CHANNELS[0]:[[0.,5.],[255.,240.]]},ParametricShadowSplit=20.125,ParametricHighlightSplit=90),
            [{'op':'mask','params':{'name':'source alias','spec':{'kind':'linear','zero':[0.,0.],'full':[1.,0.]}}},
             {'op':'curves','params':{'target':'source alias','curves':{},'ParametricDarks':1.25}},
             {'op':'exposure','params':{'Exposure2012':-.0}}]]
        before=digest(programs);result=self.batch(self.registry,programs)
        self.assertTrue(result['complete']);self.assertEqual(result['records_count'],len(programs))
        for calls,row in zip(programs,result['records']):
            p=self.registry.prepare(calls)
            self.assertEqual(digest(row['restored_calls']),digest(calls));self.assertEqual(row['G_values'],p.original_G);self.assertEqual(row['V_values'],p.original_V)
            self.assertEqual(row['G_plan'],self.registry.G_plan(p.selected));self.assertEqual(row['V_plan'],self.registry.V_plan(p.selected,p.original_G))
            self.assertEqual(digest(p.restore_original()),row['original_sha256']);self.assertTrue(row['existing_compiler_query_value_match'])
        self.assertEqual(digest(programs),before)

    def test_metadata_sidecars_are_exact_public_transport_and_own_returned_copies(self):
        calls=[{'op':'mask','params':{'name':'source alias','spec':{'kind':'linear','zero':[0.,0.],'full':[1.,0.]}}},
            {'op':'curves','params':{'target':'source alias','curves':{CHANNELS[0]:[[0.,0.],[255.,255.]]},'ParametricDarks':1.25}}]
        row=self.batch(self.registry,[calls])['records'][0];public=self.registry.prepare(calls)
        self.assertEqual(digest(row['sidecars']),row['sidecars_sha256'])
        self.assertEqual(row['sidecars'],{'transport':public.transport,'symbols':public.symbols,'bound_calls':public.bound_calls})
        row['sidecars']['bound_calls'][1]['params']['ParametricDarks']=99.
        again=self.batch(self.registry,[calls])['records'][0]
        self.assertEqual(again['restored_calls'],calls);self.assertEqual(again['sidecars']['bound_calls'][1]['params']['ParametricDarks'],1.25)

    def test_metadata_owned_compiled_sidecars_query_state_and_mask_mutations_hold(self):
        import policy_curve_program_events_v1.events as module
        calls=[{'op':'mask','params':{'name':'source alias','spec':{'kind':'linear','zero':[0.,0.],'full':[1.,0.]}}},
            {'op':'curves','params':{'target':'source alias','curves':{},'ParametricDarks':1.25}}]
        for mode in ('transport','symbols','bound','query_state','mask_packet','mask_owner'):
            r=CurveProgramRegistry(self.schema);compiled=r._metadata_compile(calls);prepared=object.__new__(module.PreparedCurveProgram)
            prepared._initialize_metadata(r,calls,compiled)
            if mode=='transport':compiled._transport['semantic_calls'][1]['params']['ParametricDarks']=9.
            elif mode=='symbols':compiled._symbols['bound_calls'][1]['params']['ParametricDarks']=9.
            elif mode=='bound':compiled._bound[1]['params']['ParametricDarks']=9.
            elif mode=='query_state':compiled._observed_G={}
            elif mode=='mask_packet':next(iter(compiled._masks.values()))._packet['physical_points']+=1
            else:next(iter(compiled._masks.values())).registry=module.GeometryRegistry(self.schema)
            with self.assertRaises(ValueError):prepared._verify_metadata_owned()

    def test_metadata_midbatch_sidecar_and_compiler_schema_mutation_holds(self):
        import policy_curve_program_events_v1.events as module
        actual_copy=copy.deepcopy
        for mode in ('compiled_sidecar','compiler_schema','geometry_schema','scope_identity'):
            r=CurveProgramRegistry(self.schema);programs=[self.calls({},ParametricDarks=0.)];hits=[]
            def mutate(value,*args,**kwargs):
                result=actual_copy(value,*args,**kwargs)
                if mode=='compiled_sidecar' and type(value)is dict and value.get('schema')=='original-integer-event-transport/1':
                    hits.append(True)
                    if len(hits)==2:value['semantic_calls'][0]['params']['ParametricDarks']=9.
                elif mode!='compiled_sidecar' and value is programs and not hits:
                    hits.append(True)
                    if mode=='scope_identity':r.compiler.identity['operations'].append('unsupported')
                    else:(r.compiler.schema if mode=='compiler_schema'else r.compiler.geometry.schema)['type']='array'
                return result
            with patch.object(module.copy,'deepcopy',side_effect=mutate):
                with self.assertRaises((ValueError,RuntimeError)):self.batch(r,programs)
            self.assertTrue(hits)

    def test_metadata_midbatch_exact_compiled_method_swap_cannot_publish(self):
        import policy_curve_program_events_v1.events as module
        r=CurveProgramRegistry(self.schema);programs=[self.calls({},ParametricDarks=0.)];actual_copy=copy.deepcopy
        original=module.CompiledEdit._state_digest;triggered=[]
        def mutate(value,*args,**kwargs):
            result=actual_copy(value,*args,**kwargs)
            if value is programs and not triggered:
                triggered.append(True);module.CompiledEdit._state_digest=lambda self:'0'*64
            return result
        try:
            with patch.object(module.copy,'deepcopy',side_effect=mutate):
                with self.assertRaises((ValueError,RuntimeError)):self.batch(r,programs)
        finally:module.CompiledEdit._state_digest=original
        self.assertTrue(triggered)

    def test_batched_metadata_rejects_explicit_ceilings_and_never_drops_a_record(self):
        programs=[self.calls({CHANNELS[0]:[[0,0],[255,255]]})]
        for override in ({'max_records':0},{'max_input_bytes':0},{'max_total_calls':0},{'max_total_curve_points':1}):
            with self.assertRaisesRegex(CurveProgramHeld,'ceiling'):self.batch(self.registry,programs,**override)
        self.assertEqual(self.batch(self.registry,[])['records'],[])

    def test_batched_input_and_schema_mutation_between_entry_and_publication_hold(self):
        import policy_curve_program_events_v1.events as module
        actual_copy=copy.deepcopy
        for mutate_schema in (False,True):
            r=CurveProgramRegistry(self.schema);programs=[self.calls({},ParametricDarks=0.)];triggered=[]
            def mutate(value,*args,**kwargs):
                result=actual_copy(value,*args,**kwargs)
                if value is programs and not triggered:
                    triggered.append(True)
                    if mutate_schema:r.schema['type']='array'
                    else:programs[0][0]['params']['ParametricDarks']=1.
                return result
            with patch.object(module.copy,'deepcopy',side_effect=mutate):
                with self.assertRaises((ValueError,RuntimeError)):self.batch(r,programs)
            self.assertTrue(triggered)

    def test_prepared_V_context_is_exact_owned_live_graph_and_matches_public_laws(self):
        p,plan,raws,ctx=self.context(gradients=True);self.assertIs(type(ctx),PreparedCurveValueContext);self.assertIs(ctx.registry,self.registry)
        self.assertTrue(all(v.data_ptr()!=ctx._owned_guard.raws[k].data_ptr()and ctx._owned_guard.raws[k].grad_fn is not None for k,v in raws.items()))
        values,actual=self.consume_context(p,plan,ctx);expected=actual*0;prior={}
        for e in plan:
            law=self.registry.value_law(e,raws[e['event_path']],selections=p.selected,g_values=p.original_G,previous_values=prior)
            expected=expected+law.log_prob(values[e['event_path']]);prior[e['event_path']]=values[e['event_path']]
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        ga=torch.autograd.grad(actual,tuple(raws.values()),retain_graph=True);gb=torch.autograd.grad(expected,tuple(raws.values()))
        for a,b in zip(ga,gb):torch.testing.assert_close(a,b,atol=0,rtol=0)
        receipt=ctx.finish(values);self.assertTrue(receipt['complete']);self.assertEqual(receipt['events'],len(plan))
        with self.assertRaises(ValueError):ctx.finish(values)

    def test_prepared_V_context_has_no_clone_before_complete_bounds_or_scale_preflight(self):
        p=self.registry.prepare(self.calls({},**dict(zip(SPLIT_FIELDS,(20.,50.,80.)))));plan=self.registry.V_plan(p.selected,{})
        raws={e['event_path']:torch.tensor([50.,0.,0.,0.],dtype=torch.float64)for e in plan}
        for override in ({'max_events':2},{'max_raw_bytes':0},{'max_plan_bytes':0}):
            with patch.object(torch.Tensor,'clone',side_effect=AssertionError('clone before ceiling'))as clone:
                with self.assertRaisesRegex(ValueError,'ceiling'):self.registry.prepare_value_context(p.selected,{},raws,**({'max_events':1143,'max_raw_bytes':8*1024**2,'max_plan_bytes':4*1024**2}|override))
            clone.assert_not_called()
        raws[plan[-1]['event_path']][1]=1000.
        with patch.object(torch.Tensor,'clone',side_effect=AssertionError('clone before full preflight'))as clone:
            with self.assertRaises(SplitNumericalHold):self.registry.prepare_value_context(p.selected,{},raws,max_events=1143,max_raw_bytes=8*1024**2,max_plan_bytes=4*1024**2)
        clone.assert_not_called()

    def test_prepared_V_context_rejects_original_owned_and_data_mutations(self):
        for owned in (False,True):
            for data_write in (False,True):
                p,plan,raws,ctx=self.context();values,_=self.consume_context(p,plan,ctx)
                target=(ctx._owned_guard.raws if owned else raws)[plan[0]['event_path']]
                if data_write:target.data.add_(.25)
                else:target.add_(.25)
                with self.assertRaises(ValueError):ctx.finish(values)
                self.assertEqual(ctx._status,'held')

    def test_prepared_V_context_rejects_wrong_receiver_function_plan_G_and_registry_state(self):
        import policy_curve_program_events_v1.events as module
        for mutation in ('registry','plan','G','source_identity','function','receiver_method'):
            r=CurveProgramRegistry(self.schema);p,plan,raws,ctx=self.context(r)
            if mutation=='registry':ctx._registry=CurveProgramRegistry(self.schema)
            elif mutation=='plan':
                with self.assertRaises(TypeError):ctx._plan[0]['kind']='point_y'
                ctx._plan=tuple(list(ctx._plan))
            elif mutation=='G':
                with self.assertRaises(TypeError):next(iter(ctx._g.values()))[1]=True
                ctx._g={}
            elif mutation=='receiver_method':ctx.verify=lambda:None
            if mutation=='function':
                with patch.object(module.CurveProgramRegistry,'_value_law',return_value=None):
                    with self.assertRaises(ValueError):ctx.law(plan[0],previous_values={})
            elif mutation=='source_identity':
                values,_=self.consume_context(p,plan,ctx)
                r.identity['code_sha256']['events.py']='0'*64
                with self.assertRaises(ValueError):ctx.finish(values)
            else:
                with self.assertRaises(ValueError):ctx.law(plan[0],previous_values={})
            self.assertEqual(ctx._status,'held')

    def test_prepared_V_context_rejects_reordered_future_changed_and_unsupported_actual_prefix(self):
        for mode in ('reorder','future','changed','unsupported'):
            p,plan,raws,ctx=self.context(calls=self.calls({CHANNELS[0]:[[0,5],[100,10],[255,20]]}))
            if mode=='reorder':
                with self.assertRaises(ValueError):ctx.law(plan[-1],previous_values={})
            elif mode=='future':
                with self.assertRaises(ValueError):ctx.law(plan[0],previous_values=p.original_V)
            else:
                ctx.law(plan[0],previous_values={});prior={plan[0]['event_path']:5}
                ctx.law(plan[1],previous_values=prior)
                if mode=='changed':
                    prior[plan[0]['event_path']]=6;prior[plan[1]['event_path']]=10
                    with self.assertRaises(ValueError):ctx.law(plan[2],previous_values=prior)
                else:
                    prior[plan[1]['event_path']]=4
                    with self.assertRaises(ValueError):ctx.law(plan[2],previous_values=prior)
            self.assertEqual(ctx._status,'held')

    def test_prepared_V_context_pending_law_and_incomplete_finish_hold(self):
        p,plan,raws,ctx=self.context(calls=self.calls({CHANNELS[0]:[[0,5],[255,20]]}))
        law=ctx.law(plan[0],previous_values={});law.logits.data.add_(1)
        with self.assertRaises(ValueError):ctx.verify()
        p,plan,raws,ctx=self.context()
        with self.assertRaises(ValueError):ctx.finish({})
        self.assertEqual(ctx._status,'held')

    def test_prepared_V_context_unit_empty_and_optional_harness_replay_match(self):
        p,plan,raws,ctx=self.context(calls=self.calls({}),max_events=0,max_raw_bytes=0)
        self.assertEqual(plan,[]);self.assertTrue(ctx.finish({})['complete'])
        calls=self.calls({CHANNELS[0]:[[0.,5.],[255.,240.]]},ParametricDarks=1.5,ParametricMidtoneSplit=51.25)
        p=self.registry.prepare(calls);saved={};base=self.supplier()
        def collect(stage,plan):saved[stage]=base(stage,plan);return saved[stage]
        caps={'max_events':1143,'max_raw_bytes':8*1024**2,'max_plan_bytes':4*1024**2}
        a=run_curve_events(self.registry,(-1,),collect,conditioning_sha256=digest('ctx'),distribution_identity_sha256=digest('editor'),teacher=p,value_context_bounds=caps)
        def reference(stage,plan):return{k:v.detach().clone()for k,v in saved[stage].items()}
        b=run_curve_events(self.registry,(-1,),reference,conditioning_sha256=digest('ctx'),distribution_identity_sha256=digest('reference'),replay={'trace':a['trace']},value_context_bounds=caps)
        self.assertTrue(a['prepared_V_receipt']['complete']);self.assertEqual(a['trace']['steps'],b['trace']['steps'])
        torch.testing.assert_close(a['scores']['whole_log_prob'],b['scores']['whole_log_prob'],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
