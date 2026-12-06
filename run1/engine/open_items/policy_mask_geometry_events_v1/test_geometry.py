"""Conditional G mathematics and native masks on synthetic RGB only."""
import copy,json,math
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from action_units_v2 import digest
from policy_masks_v3 import validate as native_validate,rasterize
from . import GeometryRegistry
from .geometry import prototypes,DEFAULTS


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema=json.loads((p/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']
        cls.registry=GeometryRegistry(cls.schema)

    def prepare(self,spec):return self.registry.prepare(spec,mask_slot=0)

    def raws(self,prepared,grad=False):
        result=[]
        for entry,width in zip(prepared.packet['queries'],prepared.widths):
            head=self.registry.heads[entry['query']['head']]
            raw=torch.zeros(width,dtype=torch.float64)
            if head.kind=='normal':raw[0]=(head.low+head.high)/2;raw[1]=math.log((head.high-head.low)*.2)
            result.append(raw.requires_grad_(grad))
        return result

    def run_geometry(self,prepared,raws=None,**kwargs):
        return prepared.run(self.raws(prepared) if raws is None else raws,
            conditioning_sha256=digest('synthetic fixed source/structure context'),
            distribution_identity_sha256=digest('explicit raw geometry fixture'),**kwargs)

    def test_all_native_kinds_optional_fields_number_types_and_signed_zero_restore(self):
        specs=prototypes();specs[0]['zero']=[0,-.0]
        for spec in specs:
            before=digest(spec);prepared=self.prepare(spec)
            result=self.run_geometry(prepared,teacher_values=prepared.original_values)
            self.assertEqual(digest(result['spec']),before);self.assertEqual(digest(spec),before)
            self.assertTrue(result['conditional_on_fixed_structure']);self.assertFalse(result['structure_probability_implemented'])
            self.assertFalse(result['full_program_legality_checked'])
        GeometryTests.coverage_report={'native_kinds':7,'color_anchors':2,
            'head_names':sorted(self.registry.heads),'conditional_G_only':True,
            'structure_probability_implemented':False,'full_neural_grammar_qualified':False}

    def test_every_registered_scalar_measure_has_unit_atoms_plus_density_mass(self):
        grid,weights=np.polynomial.legendre.leggauss(128);totals={}
        for spec in prototypes():
            prepared=self.prepare(spec)
            for i,(entry,raw) in enumerate(zip(prepared.packet['queries'],self.raws(prepared))):
                name=entry['query']['head']
                if name in totals or 'constraint' in entry:continue
                event=prepared.distribution(i,raw)
                if entry['support']['kind']=='boolean':total=float(event.log_prob(False).exp()+event.log_prob(True).exp())
                else:
                    low,high=event.low,event.high
                    atomic=sum(float(event.atom_log_mass(v).exp()) for v in event.atoms)
                    xs=low+(grid+1)*(high-low)/2
                    continuous=sum(float(w)*float(event.log_prob(float(x)).exp()) for x,w in zip(xs,weights))*(high-low)/2
                    total=atomic+continuous
                self.assertAlmostEqual(total,1.,places=11,msg=name);totals[name]=total
        self.assertEqual(set(totals),set(self.registry.heads)-self.registry.ordered)
        GeometryTests.mass_report={'conditional_scalar_mass_by_head':totals,'quadrature_nodes':128,'absolute_tolerance':1e-11}

    def test_present_native_defaults_have_atoms_and_boundary_collisions_merge(self):
        for spec in prototypes():
            prepared=self.prepare(spec)
            for i,(entry,raw) in enumerate(zip(prepared.packet['queries'],self.raws(prepared))):
                name=entry['query']['head']
                if name not in DEFAULTS:continue
                event=prepared.distribution(i,raw);default=DEFAULTS[name][0]
                self.assertIn(default,event.atoms)
                self.assertTrue(bool(torch.isfinite(event.atom_log_mass(default))))
                self.assertEqual(float(event.log_prob(default)),float(event.atom_log_mass(default)))
                self.assertEqual(len(event.atoms),len(set(event.atoms)))

    def test_omitted_native_default_field_has_no_G_query_and_same_native_pixels(self):
        yy,xx=np.mgrid[:24,:32];source=np.stack([xx/32,yy/24,(xx+yy)/56],axis=-1).astype(np.float32)
        pairs=0
        for spec in prototypes():
            prepared=self.prepare(spec)
            for entry in prepared.packet['queries']:
                if entry['query']['head'] not in DEFAULTS:continue
                path=entry['json_path'];omitted=copy.deepcopy(spec);cursor=omitted
                for key in path[:-1]:cursor=cursor[key]
                del cursor[path[-1]]
                projected=self.prepare(omitted)
                self.assertFalse(any(e['json_path']==path for e in projected.packet['queries']))
                a=rasterize(native_validate(spec),source.shape[:2],source_rgb=source)
                b=rasterize(native_validate(omitted),source.shape[:2],source_rgb=source)
                np.testing.assert_array_equal(a,b);pairs+=1
        self.assertGreater(pairs,10)

    def test_G_targets_do_not_change_committed_structure_identity(self):
        a=prototypes()[1];b=copy.deepcopy(a);b['center']=[.1,.9];b['angle']=7.
        first=self.prepare(a);second=self.prepare(b)
        self.assertEqual(first.structure_sha256,second.structure_sha256)
        left=self.run_geometry(first,teacher_values=first.original_values);right=self.run_geometry(second,teacher_values=second.original_values)
        self.assertEqual(left['trace']['grammar_sha256'],right['trace']['grammar_sha256'])
        self.assertNotEqual(float(left['scores']['whole_log_prob']),float(right['scores']['whole_log_prob']))
        b['invert']=True;self.assertNotEqual(self.prepare(b).structure_sha256,first.structure_sha256)

    def test_full_reference_replay_and_derivatives_keep_exact_original_controls(self):
        prepared=self.prepare(prototypes()[2]);raws=self.raws(prepared,grad=True)
        first=self.run_geometry(prepared,raws,teacher_values=prepared.original_values)
        second=self.run_geometry(prepared,[v.detach().clone() for v in raws],replay=first)
        torch.testing.assert_close(first['scores']['whole_log_prob'].detach(),second['scores']['whole_log_prob'],atol=0,rtol=0)
        self.assertEqual(first['trace'],second['trace'])
        grads=torch.autograd.grad(first['scores']['sft_loss'],tuple(raws),allow_unused=True)
        self.assertTrue(all(g is None or bool(torch.isfinite(g).all()) for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads if g is not None),0.)
        self.assertTrue(all(v.grad is None for v in raws))
        self.assertEqual(digest(first['spec']),digest(prototypes()[2]))

    def test_luminance_ties_and_collapsed_thresholds_are_unscored_without_rng(self):
        prepared=self.prepare({'kind':'luminance','range':[1,1,1,1]})
        result=self.run_geometry(prepared,teacher_values=prepared.original_values)
        self.assertEqual(result['scores']['scored_events'],1)
        self.assertEqual([s['scored'] for s in result['trace']['steps'] if s['kind']=='event'],[True,False,False,False])
        event=prepared.distribution(1,self.raws(prepared)[1],prior_values=[1])
        generator=torch.Generator().manual_seed(511);before=generator.get_state().clone()
        self.assertEqual(event.sample(generator),1.);torch.testing.assert_close(generator.get_state(),before)

    def test_ordered_luminance_requires_actual_predecessor_and_samples_no_rejection(self):
        prepared=self.prepare({'kind':'luminance','range':[0,.5,.5,1]})
        with self.assertRaises(ValueError):prepared.distribution(2,self.raws(prepared)[2])
        result=self.run_geometry(prepared,generator=torch.Generator().manual_seed(512))
        self.assertEqual(result['spec']['range'],sorted(result['spec']['range']))
        self.assertEqual(len([s for s in result['trace']['steps'] if s['kind']=='event']),4)

    def test_1024_records_keep_full_indexed_layout_without_consuming_T_depth(self):
        for kind in ('brush','polygon'):
            spec=({'kind':'brush','dabs':[{'point':[i/1024,0],'radius':.01} for i in range(1024)]} if kind=='brush'
                else {'kind':'polygon','points':[[i/1024,0] for i in range(1024)]})
            prepared=self.prepare(spec)
            self.assertEqual(len(prepared.widths),3072 if kind=='brush' else 2048)
            self.assertEqual(max(e['query']['record_index'] for e in prepared.packet['queries']),1023)
            self.assertEqual([n['stage'] for n in prepared.packet['nodes']],['S'])
            self.assertEqual(digest(prepared.materialize(prepared.original_values)),digest(spec))

    def test_depth_four_combine_child_order_and_modes_stay_fixed(self):
        spec=prototypes()[1]
        for mode in ('subtract','intersect','add','subtract'):
            spec={'kind':'combine','components':[{'mode':mode,'spec':spec}],'opacity':.8}
        prepared=self.prepare(spec);result=self.run_geometry(prepared,teacher_values=prepared.original_values)
        self.assertEqual(digest(result['spec']),digest(spec))
        self.assertEqual([n['stage'] for n in prepared.packet['nodes']],['S','T1','T2','T3','T4'])
        self.assertEqual(result['scores']['stage_event_counts'],{'G':len(prepared.widths)})
        self.assertFalse(result['structure_probability_implemented'])

    def test_boolean_erase_is_not_coerced_and_luminance_cannot_reverse(self):
        prepared=self.prepare(prototypes()[2]);values=list(prepared.original_values)
        index=next(i for i,e in enumerate(prepared.packet['queries']) if e['query']['head']=='mask_brush_dab_erase')
        values[index]=1
        with self.assertRaises(ValueError):self.run_geometry(prepared,teacher_values=values)
        lum=self.prepare({'kind':'luminance','range':[0,.2,.7,1.]})
        with self.assertRaises(ValueError):self.run_geometry(lum,teacher_values=[0,.7,.2,1.])

    def test_original_field_normalization_and_scale_floor_do_not_shrink(self):
        prepared=self.prepare(prototypes()[1]);raws=self.raws(prepared)
        index=next(i for i,e in enumerate(prepared.packet['queries']) if e['query']['head']=='mask_radial_angle')
        event=prepared.distribution(index,raws[index]);value=7.
        self.assertAlmostEqual(float(event.log_prob(value,normalized=True)-event.log_prob(value)),math.log(360),places=13)
        raw=raws[index].clone();raw[1]=-100
        self.assertAlmostEqual(float(prepared.distribution(index,raw).sigma),.36,places=14)
        self.assertEqual(prepared.distribution(index,raws[index]).atoms[0:2],(-180.,180.))

    def test_source_schema_layout_or_registry_drift_refuses_before_scoring(self):
        registry=GeometryRegistry(self.schema);prepared=registry.prepare(prototypes()[0],mask_slot=0)
        prepared._packet['nodes'][0]['inversion']['value']=True
        with self.assertRaises(RuntimeError):prepared.materialize(prepared.original_values)
        registry=GeometryRegistry(self.schema);registry.identity['structure_probability_implemented']=True
        with self.assertRaises(RuntimeError):registry.prepare(prototypes()[0],mask_slot=0)
        with patch('policy_mask_geometry_events_v1.geometry._code',return_value={'changed':'source'}):
            with self.assertRaises(RuntimeError):self.registry.verify()

    def test_different_structure_or_condition_cannot_reuse_reference_trace(self):
        prepared=self.prepare(prototypes()[1]);result=self.run_geometry(prepared,teacher_values=prepared.original_values)
        with self.assertRaises(ValueError):
            prepared.run(self.raws(prepared),conditioning_sha256=digest('other source'),
                distribution_identity_sha256=digest('raws'),replay=result)
        spec=prototypes()[1];del spec['angle'];other=self.prepare(spec)
        with self.assertRaises(ValueError):self.run_geometry(other,replay=result)

    def test_complete_finite_head_bundle_is_checked_before_any_sampling_rng(self):
        prepared=self.prepare(prototypes()[1])
        for change in ('shape','nonfinite'):
            raws=self.raws(prepared)
            if change=='shape':raws[-1]=torch.zeros(len(raws[-1])+1,dtype=torch.float64)
            else:raws[-1][0]=float('nan')
            generator=torch.Generator().manual_seed(513);before=generator.get_state().clone()
            with self.assertRaises(ValueError):self.run_geometry(prepared,raws,generator=generator)
            torch.testing.assert_close(generator.get_state(),before)

    def test_mixed_precision_raw_head_bundle_is_not_silently_coerced(self):
        prepared=self.prepare(prototypes()[1]);raws=self.raws(prepared);raws[-1]=raws[-1].float()
        generator=torch.Generator().manual_seed(514);before=generator.get_state().clone()
        with self.assertRaises(ValueError):self.run_geometry(prepared,raws,generator=generator)
        torch.testing.assert_close(generator.get_state(),before)
