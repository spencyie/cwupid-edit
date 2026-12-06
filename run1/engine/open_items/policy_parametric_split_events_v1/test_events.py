import copy
import itertools
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from action_units_v2 import digest
from . import SplitRegistry, SplitHeld, SplitNumericalHold, FIELDS, sample_split

E = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class SplitEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.schema = json.loads((E/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']
        cls.registry = SplitRegistry(cls.schema)

    def calls(self, fields=FIELDS, values=(25., 50., 75.)):
        return [{'op': 'curves', 'params': {f: values[FIELDS.index(f)] for f in fields}|{'curves': {}}}]

    def raws(self, prepared, *, gradients=False):
        return {e['event_path']: torch.tensor([45.+i*3., math.log(22.), .2, -.3],
            dtype=torch.float64, requires_grad=gradients) for i, e in enumerate(prepared.query_plan)}

    def invoke(self, prepared, raws=None, **kwargs):
        return prepared.run(self.raws(prepared) if raws is None else raws,
            conditioning_sha256=digest('fixed actual context'), distribution_identity_sha256=digest('actual raw role'), **kwargs)

    def test_all_eight_fieldsets_normalize_each_factor_and_preserve_omissions(self):
        for bits in itertools.product((False, True), repeat=3):
            fields=tuple(f for f,b in zip(FIELDS,bits)if b);calls=self.calls(fields);p=self.registry.prepare(calls);raws=self.raws(p);prior={}
            self.assertEqual(len(p.query_plan),len(fields))
            for i,e in enumerate(p.query_plan):
                d=p.factor(i,raws[e['event_path']],previous_values=prior)
                mass=sum((lp-d.log_normalizer).exp()for _,lp in d._components)
                self.assertAlmostEqual(float(mass),1.,places=13);prior[e['event_path']]=p.original_values[e['event_path']]
            result=self.invoke(p,raws,teacher_forced=True)
            self.assertEqual(digest(result['restored_original_calls']),digest(calls));self.assertEqual(result['V_queries'],len(fields))
            self.assertEqual(set(result['program'][0]['params'])-{'curves'},set(fields));self.assertEqual(result['additional_neural_forwards'],0)
            self.assertAlmostEqual(float(p.log_prob(p.original_values,raws)),float(result['scores']['whole_log_prob']),places=13)

    def test_future_omitted_defaults_bound_selected_prefix_without_censoring_to_new_atoms(self):
        p=self.registry.prepare(self.calls((FIELDS[0],FIELDS[2]),(20.,50.,80.)));raws=self.raws(p);first=p.query_plan[0];second=p.query_plan[1]
        d=p.factor(0,raws[first['event_path']],previous_values={})
        self.assertEqual((d.previous,d.following),(0.,50.));self.assertEqual(d.atoms,(1.,25.));self.assertNotIn(50.,d.atoms)
        a=p.factor(1,raws[second['event_path']],previous_values={first['event_path']:20.})
        b=p.factor(1,raws[second['event_path']],previous_values={first['event_path']:49.5})
        self.assertEqual((a.previous,a.following),(50.,100.));self.assertEqual(a.atoms,(99.,75.));self.assertEqual(float(a.log_normalizer),float(b.log_normalizer))

    def test_all_selected_leave_room_and_only_final_highlight_retains99_atom(self):
        p=self.registry.prepare(self.calls());raws=self.raws(p);prior={};bounds=[];atoms=[]
        for i,e in enumerate(p.query_plan):
            d=p.factor(i,raws[e['event_path']],previous_values=prior);bounds.append((d.previous,d.following));atoms.append(d.atoms);prior[e['event_path']]=p.original_values[e['event_path']]
        self.assertEqual(bounds,[(0.,99.),(25.,99.),(50.,100.)]);self.assertEqual(atoms,[(1.,25.),(50.,),(99.,75.)])

    def test_legal_native_endpoints_and_default_atoms_are_finite_and_illegal_ties_have_zero_mass(self):
        p=self.registry.prepare(self.calls(values=(1.,50.,99.)));raws=self.raws(p)
        self.assertTrue(bool(torch.isfinite(p.log_prob(p.original_values,raws))))
        keys=[e['event_path']for e in p.query_plan]
        for values in ((99.,99.,99.),(25.,25.,75.),(25.,50.,50.),(0.,50.,75.),(25.,50.,100.)):
            self.assertTrue(bool(torch.isneginf(p.log_prob(dict(zip(keys,values)),raws))))

    def test_fractional_full_native_support_and_literal_float_int_types_survive(self):
        calls=self.calls(values=(1.125,60.25,98.75))+[{'op':'exposure','params':{'Exposure2012':-.0}}]
        calls[0]['params']['curves']={'ToneCurvePV2012':[[0.,0.],[255.,255.]]}
        p=self.registry.prepare(calls);result=self.invoke(p,teacher_forced=True)
        self.assertEqual(digest(result['restored_original_calls']),digest(calls));self.assertIs(type(result['restored_original_calls'][0]['params'][FIELDS[0]]),float)
        calls=self.calls(values=(1,50.,99));p=self.registry.prepare(calls);r=self.invoke(p,teacher_forced=True)['restored_original_calls']
        self.assertIs(type(r[0]['params'][FIELDS[0]]),int);self.assertIs(type(r[0]['params'][FIELDS[1]]),float);self.assertIs(type(r[0]['params'][FIELDS[2]]),int)

    def test_actual_prior_value_changes_support_without_future_teacher_leakage(self):
        a=self.registry.prepare(self.calls(values=(10.,40.,80.)));b=self.registry.prepare(self.calls(values=(20.,60.,90.)))
        self.assertEqual(a.condition,b.condition);self.assertEqual(a.query_plan,b.query_plan);raws=self.raws(a);entries=a.query_plan
        first=a.factor(0,raws[entries[0]['event_path']],previous_values={});other=b.factor(0,raws[entries[0]['event_path']],previous_values={})
        self.assertEqual(float(first.log_normalizer),float(other.log_normalizer))
        lo=a.factor(1,raws[entries[1]['event_path']],previous_values={entries[0]['event_path']:10.})
        hi=a.factor(1,raws[entries[1]['event_path']],previous_values={entries[0]['event_path']:60.})
        self.assertIn(50.,lo.atoms);self.assertNotIn(50.,hi.atoms)
        with self.assertRaises(SplitHeld):a.factor(1,raws[entries[1]['event_path']],previous_values=a.original_values)

    def test_original_range_jacobian_applies_only_to_continuous_events(self):
        p=self.registry.prepare(self.calls(values=(20.5,50.,80.25)));raws=self.raws(p)
        self.assertAlmostEqual(float(p.log_prob(p.original_values,raws,normalized=True)-p.log_prob(p.original_values,raws)),2*math.log(98.),places=12)
        p=self.registry.prepare(self.calls());raws=self.raws(p)
        self.assertEqual(float(p.log_prob(p.original_values,raws,normalized=True)-p.log_prob(p.original_values,raws)),0.)

    def test_schema_remains_continuous_and_old_uniform_integer_transport_is_not_used_for_splits(self):
        p=self.registry.prepare(self.calls(values=(25.125,50.5,75.875)))
        self.assertEqual(p._transport['integer_float_representations'],[])
        for head in self.registry.heads:self.assertEqual(head.kind,'normal');self.assertEqual(head.output_width,4)
        for field in FIELDS:self.assertEqual(self.registry.params['properties'][field]['type'],'number')

    def test_independent_same_parameter_reference_replays_joint_trace_and_scores(self):
        p=self.registry.prepare(self.calls(values=(20.5,55.25,90.)));raws=self.raws(p,gradients=True);a=self.invoke(p,raws,teacher_forced=True)
        refraws={k:v.detach().clone()for k,v in raws.items()}
        b=p.run(refraws,conditioning_sha256=digest('fixed actual context'),distribution_identity_sha256=digest('own reference raw role'),replay=a)
        self.assertEqual(a['trace']['steps'],b['trace']['steps']);self.assertEqual(digest(a['program']),digest(b['program']))
        torch.testing.assert_close(a['scores']['whole_log_prob'],b['scores']['whole_log_prob'],atol=0,rtol=0)
        self.assertTrue(all(v.untyped_storage().data_ptr()!=refraws[k].untyped_storage().data_ptr()for k,v in raws.items()))

    def test_conditional_normalizers_have_live_correct_derivatives_at_atoms_and_densities(self):
        for values in ((25.,50.,75.),(20.5,55.25,80.75)):
            p=self.registry.prepare(self.calls(values=values));keys=[e['event_path']for e in p.query_plan]
            raw=torch.tensor([[30.,math.log(21.),.2,-.3],[50.,math.log(24.),.4,-.1],[70.,math.log(26.),-.1,.2]],dtype=torch.float64,requires_grad=True)
            def objective(r):return p.log_prob(p.original_values,{k:r[i]for i,k in enumerate(keys)})
            self.assertTrue(torch.autograd.gradcheck(objective,(raw,),eps=1e-6,atol=2e-6,rtol=2e-5))
            grad,=torch.autograd.grad(objective(raw),raw);self.assertTrue(bool(torch.isfinite(grad).all()));self.assertTrue(bool((grad.abs().sum(dim=0)>0).all()));self.assertIsNone(raw.grad)

    def test_multiple_global_local_calls_keep_separate_chains_aliases_and_call_order(self):
        calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[0,0],'full':[1,0]}}},
            {'op':'curves','params':{FIELDS[0]:20.,'curves':{}}},
            {'op':'curves','params':{FIELDS[2]:80.,'target':'global','curves':{}}}]
        p=self.registry.prepare(calls);result=self.invoke(p,teacher_forced=True)
        self.assertEqual(digest(result['restored_original_calls']),digest(calls));self.assertEqual(len(set(e['event_path']for e in p.query_plan)),2)
        self.assertEqual([(f['previous'],f['following'])for f in result['factor_support']],[(0.,50.),(50.,100.)])
        self.assertEqual(result['program'][2]['params']['target'],'a')

    def test_invalid_native_order_and_missing_required_fields_hold_without_modifying_original(self):
        for values in ((60.,50.,75.),(25.,75.,75.),(0.,50.,75.),(25.,50.,100.),(True,50.,75.)):
            calls=self.calls(values=values);before=digest(calls)
            with self.assertRaises(ValueError):self.registry.prepare(calls)
            self.assertEqual(digest(calls),before)
        calls=[{'op':'curves','params':{'target':'missing'}}]
        with self.assertRaises(ValueError):self.registry.prepare(calls)

    def test_incomplete_nonfinite_or_mixed_raw_collection_holds_before_any_rng(self):
        p=self.registry.prepare(self.calls());raws=self.raws(p);rng=torch.Generator().manual_seed(7);before=rng.get_state().clone()
        variants=[];missing=copy.copy(raws);missing.pop(next(iter(missing)));variants.append(missing)
        nonfinite=copy.copy(raws);nonfinite[next(reversed(nonfinite))]=torch.full((4,),float('nan'));variants.append(nonfinite)
        wrong=copy.copy(raws);wrong[next(iter(wrong))]=torch.zeros(3);variants.append(wrong)
        mixed=copy.copy(raws);mixed[next(iter(mixed))]=torch.zeros(4,dtype=torch.float32);variants.append(mixed)
        for variant in variants:
            with self.assertRaises(SplitHeld):self.invoke(p,variant,generator=rng)
            self.assertTrue(torch.equal(before,rng.get_state()))

    def test_mutation_of_future_precomputed_raw_holds_without_resampling(self):
        p=self.registry.prepare(self.calls());raws=self.raws(p);keys=list(raws);original=torch.multinomial
        def mutate(*args,**kwargs):
            with torch.no_grad():raws[keys[-1]].add_(1)
            return original(*args,**kwargs)
        with patch('torch.multinomial',side_effect=mutate):
            with self.assertRaises(SplitHeld):self.invoke(p,raws,generator=torch.Generator().manual_seed(19))

    def test_prepared_registry_mutations_and_forged_reference_neighbours_hold(self):
        p=self.registry.prepare(self.calls());raws=self.raws(p);a=self.invoke(p,raws,teacher_forced=True)
        mutated=copy.deepcopy(a);mutated['trace']['steps'][0]['distribution_contract']['previous']=3.
        mutated['trace']['trace_sha256']=digest({k:v for k,v in mutated['trace'].items()if k!='trace_sha256'})
        # Even a freshly rehashed forged neighbour is rejected by own law replay.
        with self.assertRaises(ValueError):self.invoke(p,raws,replay=mutated)
        p._original_values[next(iter(p._original_values))]=3
        with self.assertRaises(SplitHeld):p.restore_original()
        registry=SplitRegistry(self.schema);registry.defaults[FIELDS[0]]=24
        with self.assertRaises(SplitHeld):registry.prepare(self.calls())

    def test_returned_metadata_is_independent_and_default_omission_is_not_a_scored_atom(self):
        p=self.registry.prepare(self.calls((FIELDS[1],)));plan=p.query_plan;plan.clear();condition=p.condition;condition['records'].clear();values=p.original_values;values.clear()
        self.assertEqual(len(p.query_plan),1);self.assertTrue(p.condition['records']);self.assertEqual(len(p.original_values),1)
        result=self.invoke(p,teacher_forced=True);self.assertEqual(result['V_queries'],1)
        self.assertNotIn(FIELDS[0],result['program'][0]['params']);self.assertNotIn(FIELDS[2],result['program'][0]['params'])

    def test_samples_are_native_ordered_without_normal_candidate_resampling(self):
        p=self.registry.prepare(self.calls());raws=self.raws(p);rng=torch.Generator().manual_seed(209)
        with patch('torch.randn',side_effect=AssertionError('no rejected Gaussian candidates')):
            for _ in range(30):
                result=self.invoke(p,raws,generator=rng);v=[result['program'][0]['params'][f]for f in FIELDS]
                self.assertTrue(1<=v[0]<v[1]<v[2]<=99);self.assertTrue(bool(torch.isfinite(p.log_prob(result['values'],raws))))
                self.assertEqual(result['provided_V_output_collections'],1);self.assertEqual(result['additional_neural_forwards'],0)

    def test_joint_two_active_split_integral_includes_all_atom_faces(self):
        # Integrate the S+H law separated by the omitted nativeM=50. This
        # covers continuous, one-atom and two-atom faces of the joint measure.
        p=self.registry.prepare(self.calls((FIELDS[0],FIELDS[2])));raws=self.raws(p);entries=p.query_plan
        nodes,weights=np.polynomial.legendre.leggauss(48)
        def mass(index,prior):
            d=p.factor(index,raws[entries[index]['event_path']],previous_values=prior)
            atom=sum(float(d.log_prob(v).exp())for v in d.atoms)
            xs=d.low+(nodes+1)*(d.high-d.low)/2
            density=sum(w*float(d.log_prob(float(v)).exp())for v,w in zip(xs,weights))*(d.high-d.low)/2
            return atom+density
        self.assertAlmostEqual(mass(0,{})*mass(1,{entries[0]['event_path']:25.}),1.,places=10)

    def test_joint_dependent_splits_integrate_to_one_with_prefix_specific_atoms(self):
        p=self.registry.prepare(self.calls((FIELDS[0],FIELDS[1])));raws=self.raws(p);entries=p.query_plan
        outer=p.factor(0,raws[entries[0]['event_path']],previous_values={})
        nodes,weights=np.polynomial.legendre.leggauss(32)
        def inner_mass(previous):
            d=p.factor(1,raws[entries[1]['event_path']],previous_values={entries[0]['event_path']:previous})
            mass=sum(float(d.log_prob(v).exp())for v in d.atoms)
            xs=d.low+(nodes+1)*(d.high-d.low)/2
            mass+=sum(w*float(d.log_prob(float(x)).exp())for x,w in zip(xs,weights))*(d.high-d.low)/2
            return mass
        total=sum(float(outer.log_prob(atom).exp())*inner_mass(atom)for atom in outer.atoms)
        xs=outer.low+(nodes+1)*(outer.high-outer.low)/2
        total+=sum(w*float(outer.log_prob(float(x)).exp())*inner_mass(float(x))for x,w in zip(xs,weights))*(outer.high-outer.low)/2
        self.assertAlmostEqual(total,1.,places=10)
        self.assertAlmostEqual(inner_mass(50.),1.,places=11)

    def test_scale_floor_keeps_original98_unit_range_after_strict_conditioning(self):
        p=self.registry.prepare(self.calls((FIELDS[1],)));raw=torch.tensor([50.,-100.,0.,0.],dtype=torch.float64)
        law=p.factor(0,raw,previous_values={})
        self.assertAlmostEqual(float(law.base.sigma),.098,places=14)
        self.assertEqual((law.low,law.high),(25.,75.))

    def test_future_finite_but_overflowing_scale_and_bad_anchor_hold_before_rng(self):
        p=self.registry.prepare(self.calls());raws=self.raws(p);rng=torch.Generator().manual_seed(32);before=rng.get_state().clone()
        raws[next(reversed(raws))]=torch.tensor([70.,1000.,0.,0.],dtype=torch.float64)
        with self.assertRaises(ValueError):self.invoke(p,raws,generator=rng)
        self.assertTrue(torch.equal(before,rng.get_state()))
        with self.assertRaises(SplitHeld):self.invoke(p,generator=rng,anchor=torch.tensor(1))
        self.assertTrue(torch.equal(before,rng.get_state()))

    def test_inference_head_outputs_require_normal_owned_copies_before_guarded_use(self):
        p=self.registry.prepare(self.calls());rng=torch.Generator().manual_seed(321);before=rng.get_state().clone()
        with torch.inference_mode():raws={k:v.clone()for k,v in self.raws(p).items()}
        with self.assertRaises(SplitHeld):self.invoke(p,raws,generator=rng)
        self.assertTrue(torch.equal(before,rng.get_state()))
        copied={k:v.clone()for k,v in raws.items()}
        result=self.invoke(p,copied,teacher_forced=True)
        self.assertEqual(digest(result['restored_original_calls']),digest(self.calls()))

    def test_continuous_component_rounding_to_interior_default_atom_holds_once(self):
        p=self.registry.prepare(self.calls((FIELDS[1],)));raw=torch.tensor([50.,math.log(20.),0.,0.],dtype=torch.float64)
        law=p.factor(0,raw,previous_values={})
        continuous=next(i for i,(atom,_)in enumerate(law._components)if atom is None)
        with patch('torch.multinomial',return_value=torch.tensor([continuous]))as category, patch('torch.randint',return_value=torch.tensor(2**52))as uniform:
            with self.assertRaisesRegex(SplitHeld,'default atom'):
                sample_split(law,torch.Generator().manual_seed(7))
        self.assertEqual(category.call_count,1);self.assertEqual(uniform.call_count,1)

    def test_collision_has_explicit_numeric_hold_and_never_publishes_a_policy_outcome(self):
        p=self.registry.prepare(self.calls((FIELDS[1],)));raws={e['event_path']:torch.tensor([50.,math.log(20.),0.,0.],dtype=torch.float64)for e in p.query_plan}
        law=p.factor(0,next(iter(raws.values())),previous_values={});continuous=next(i for i,(atom,_)in enumerate(law._components)if atom is None)
        with patch('torch.multinomial',return_value=torch.tensor([continuous])), patch('torch.randint',return_value=torch.tensor(2**52)):
            with self.assertRaises(SplitNumericalHold)as held:
                self.invoke(p,raws,generator=torch.Generator().manual_seed(7))
        self.assertEqual(held.exception.terminal,'numerical_hold');self.assertFalse(held.exception.retry_within_module)
        self.assertEqual(held.exception.evidence['rounded_quantile'],50.);self.assertEqual(held.exception.evidence['completed_events'],0)
        self.assertFalse(held.exception.evidence['module_published_program']);self.assertEqual(held.exception.evidence['ideal_continuous_probability_of_atom'],0)

    def test_local_sampler_matches_conditional_atom_and_cdf_masses(self):
        p=self.registry.prepare(self.calls((FIELDS[1],)));raw=torch.tensor([50.,math.log(20.),.4,-.2],dtype=torch.float64)
        law=p.factor(0,raw,previous_values={});rng=torch.Generator().manual_seed(329)
        draws=[sample_split(law,rng)for _ in range(1200)]
        atom=float((law.base.atom_log_mass(50.)-law.log_normalizer).exp())
        below=float((law.base.normal_interval_log_mass(25.,40.)-law.log_normalizer).exp())
        self.assertAlmostEqual(sum(v==50. for v in draws)/len(draws),atom,delta=.035)
        self.assertAlmostEqual(sum(v<40. for v in draws)/len(draws),below,delta=.035)
        self.assertTrue(all(25.<v<75. for v in draws))

    def test_tiny_binary64_intervals_fail_closed_without_clamping_or_resampling(self):
        # Mathematically valid input remains stored/restorable. Numerical
        # conditioning may fail explicitly at the inherited primitive's limit.
        calls=self.calls(values=(math.nextafter(math.nextafter(99.,0.),0.),math.nextafter(99.,0.),99.))
        p=self.registry.prepare(calls);self.assertEqual(digest(p.restore_original()),digest(calls))
        raw=torch.tensor([50.,math.log(20.),0.,0.],dtype=torch.float64)
        first=p.query_plan[0]['event_path']
        try:
            law=p.factor(1,raw,previous_values={first:calls[0]['params'][FIELDS[0]]})
        except ValueError as error:self.assertRegex(str(error),'precision|resolv|interval');return
        # If the platform resolves this interval, retain its finite density.
        self.assertTrue(bool(torch.isfinite(law.log_prob(calls[0]['params'][FIELDS[1]]))))


if __name__=='__main__':unittest.main()
