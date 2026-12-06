import copy,json,math
from pathlib import Path
import unittest
import torch
from action_units_v2 import digest
from policy_masks_v3 import point_count
from policy_mask_geometry_events_v1.geometry import prototypes
from . import StructureRegistry,StructureHeld,project_structure,run_structure


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema=json.loads((p/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']
    def registry(self):return StructureRegistry(self.schema)
    def force(self,registry,bank,stage,name,value):
        head=registry.heads[name];raw=bank[stage][name]
        with torch.no_grad():
            if head.kind=='presence':raw.fill_(1000. if value else -1000.)
            else:raw.fill_(-1000.);raw[head.values.index(value)]=1000.
    def test_all_schema_derived_categorical_and_inversion_factors_sum_to_one(self):
        r=self.registry();bank=r.zero_bank();totals={}
        for stage,heads in bank.items():
            for name,raw in heads.items():
                # Nonuniform parameters, including the full1024 count support.
                raw.copy_(torch.linspace(-2,1,len(raw),dtype=raw.dtype));head=r.heads[name];law=head.distribution(raw)
                values=(False,True) if head.kind=='presence' else head.values
                total=sum(float(law.log_prob(v).exp()) for v in values)
                self.assertAlmostEqual(total,1.,places=12,msg=stage+'/'+name);totals[stage+'/'+name]=total
        self.assertEqual(len(r.heads['count_brush'].values),1024)
        self.assertEqual(len(r.heads['count_polygon'].values),1022)
        self.assertEqual(len(r.heads['fields_radial'].values),16)
        StructureTests.mass_report={'registered_stage_head_factors':len(totals),'unit_mass_by_factor':totals,
            'count_supports':{'masks':17,'brush':1024,'polygon':1022,'combine':16},'scope':'all scalar-bank conditional factors, no neural controller qualification'}
    def test_complete_recursive_tree_partition_by_factorization_has_mass_one(self):
        r=self.registry();b=r.zero_bank();child=1.
        for stage in reversed(('S','T1','T2','T3','T4')):
            name='leaf_kind' if stage=='T4' else 'node_kind';head=r.heads[name];law=head.distribution(b[stage][name]);total=0.
            for kind in head.values:
                # All optional-field/inversion/color/record factors integrate1.
                descendants=1.
                if kind=='combine':
                    count=r.heads['count_combine'].distribution(b[stage]['count_combine'])
                    descendants=sum(float(count.log_prob(n).exp())*child**n for n in range(1,17))
                total+=float(law.log_prob(kind).exp())*descendants
            self.assertAlmostEqual(total,1.,places=12);child=total
        count=r.heads['mask_count'].distribution(b['S']['mask_count'])
        whole=sum(float(count.log_prob(n).exp())*child**n for n in range(17))
        self.assertAlmostEqual(whole,1.,places=11)
        StructureTests.recursive_report={'uncapped_recursive_structure_partition':whole,
            'depth4_leaf_kinds':6,'earlier_kinds':7,'all_optional_field_and_count_factors_normalized':True,
            'count_stops':'absorbing prefix checkpoints retain probability; finite-harness support, no claim of full action law'}
    def test_every_native_kind_anchor_optional_field_and_brush_record_omission_is_exact(self):
        specs=prototypes();specs[0].pop('invert');specs[2]['dabs']=[{'point':[0,0],'radius':.1},
            {'point':[.4,.2],'radius':.2,'erase':False},{'point':[.1,.8],'radius':.3,'opacity':1.,'hardness':.5,'erase':True}]
        r=self.registry();before=digest(specs);result=run_structure(r,r.zero_bank(),teacher_specs=specs)
        self.assertEqual(result['structure'],project_structure(specs,self.schema));self.assertEqual(digest(specs),before)
        self.assertEqual(result['terminal'],'complete');self.assertFalse(result['whole_action_policy_implemented']);self.assertEqual(result['neural_calls'],0)
        self.assertEqual(sum(point_count(s) for s in specs),result['trace']['steps'][-1]['packet']['fixed_points'])
        StructureTests.coverage_report={'native_kinds':7,'color_anchors':2,'three_distinct_dab_fieldsets':True,'exact_node_omissions_and_invert_values':True,
            'neural_calls':0,'whole_action_policy_implemented':False}
    def test_all_four_tree_levels_have_actual_edge_kind_and_pooled_T_scores(self):
        spec={'kind':'radial','center':[.2,.3],'radius':[.1,.2],'invert':False}
        for i in range(4):spec={'kind':'combine','components':[{'mode':('add','subtract','intersect')[i%3],'spec':spec}],'opacity':1.}
        r=self.registry();result=run_structure(r,r.zero_bank(),teacher_specs=[spec]);events=[s for s in result['trace']['steps'] if s['kind']=='event']
        self.assertEqual({s['stage'] for s in events},set(('S','T1','T2','T3','T4')))
        self.assertEqual(set(result['scores']['stage_nll']),{'S','T'})
        final=[s for s in events if s['stage']=='T4'][1];self.assertEqual(final['distribution_contract']['values'],list(r.heads['leaf_kind'].values) if isinstance(final['distribution_contract']['values'],list) else r.heads['leaf_kind'].values)
        self.assertNotIn('combine',final['distribution_contract']['values']);self.assertEqual(result['terminal'],'complete')
    def test_own_frozen_bank_replay_and_derivatives_keep_parameters_unchanged(self):
        r=self.registry();bank=r.zero_bank(requires_grad=True);before={s:{n:t.detach().clone() for n,t in h.items()} for s,h in bank.items()}
        actual=run_structure(r,bank,teacher_specs=prototypes());reference=run_structure(r,before,replay=actual)
        self.assertEqual(actual['trace'],reference['trace']);torch.testing.assert_close(actual['scores']['whole_log_prob'].detach(),reference['scores']['whole_log_prob'],atol=0,rtol=0)
        values=[t for h in bank.values() for t in h.values()];grads=torch.autograd.grad(actual['scores']['sft_loss'],values,allow_unused=True)
        self.assertTrue(all(g is None or bool(torch.isfinite(g).all()) for g in grads));self.assertTrue(any(g is not None and float(g.abs().sum())>0 for g in grads))
        for stage,h in bank.items():
            for name,t in h.items():self.assertTrue(torch.equal(t,before[stage][name]));self.assertIsNone(t.grad)
    def test_zero_mask_sample_has_scored_count_and_no_mask_descendant_events(self):
        r=self.registry();b=r.zero_bank();self.force(r,b,'S','mask_count',0)
        a=run_structure(r,b,generator=torch.Generator().manual_seed(1));z=run_structure(r,r.zero_bank(),replay=a)
        self.assertEqual(a['structure'],{'mask_count':0,'nodes':[]});self.assertEqual(a['scores']['stage_event_counts'],{'S':1});self.assertEqual(a['trace'],z['trace'])
    def test_oversized_sample_stops_exact_S_prefix_before_any_dab_field_draw(self):
        r=self.registry();b=r.zero_bank()
        for name,value in [('mask_count',16),('node_kind','brush'),('fields_brush',()),('count_brush',1024)]:self.force(r,b,'S',name,value)
        actual=run_structure(r,b,generator=torch.Generator().manual_seed(2));reference=run_structure(r,{s:{n:t.clone() for n,t in h.items()} for s,h in b.items()},replay=actual)
        self.assertEqual(actual['terminal'],'stopped');self.assertEqual(actual['trace'],reference['trace']);self.assertEqual(actual['scores']['stage_event_counts'],{'S':49})
        stop=actual['trace']['steps'][-1]['packet'];self.assertEqual(stop['minimum_points'],16384);self.assertEqual(stop['reason'],'minimum_points')
        self.assertEqual(sum(len(n['dab_fields']) for n in actual['structure']['nodes']),0)
        StructureTests.stop_report={'scored_events':49,'minimum_points':16384,'allowed_points':1024,'stage':'S','dependent_dab_events':0,'exact_frozen_bank_replay':True,'resampling':False}
    def test_complete_brush_1024_records_scores_every_optional_fieldset_once(self):
        spec={'kind':'brush','dabs':[{'point':[.2,.3],'radius':.01} for _ in range(1024)]};r=self.registry();result=run_structure(r,r.zero_bank(),teacher_specs=[spec])
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['scores']['stage_event_counts'],{'S':1028})
        self.assertEqual(len(result['structure']['nodes'][0]['dab_fields']),1024)
    def test_G_values_and_json_key_order_do_not_change_structural_probability(self):
        a=prototypes()[:3];b=copy.deepcopy(a);b[0]['zero']=[.1,.8];b[1]['angle']=5.;b[2]['dabs'][0]['erase']=True
        c=[{k:s[k] for k in reversed(s)} for s in b];r=self.registry();results=[run_structure(r,r.zero_bank(),teacher_specs=v) for v in (a,b,c)]
        self.assertEqual(results[0]['trace'],results[1]['trace']);self.assertEqual(results[0]['trace'],results[2]['trace'])
        b[0]['invert']=True;other=run_structure(r,r.zero_bank(),teacher_specs=b);self.assertNotEqual(results[0]['trace'],other['trace'])
    def test_malformed_original_or_incomplete_nonfinite_bank_rejects_before_RNG(self):
        r=self.registry();gen=torch.Generator().manual_seed(19);before=gen.get_state().clone();b=r.zero_bank();del b['T4']['leaf_kind']
        with self.assertRaises(StructureHeld):run_structure(r,b,generator=gen)
        self.assertTrue(torch.equal(before,gen.get_state()));b=r.zero_bank();b['S']['node_kind'][0]=math.nan
        with self.assertRaises(StructureHeld):run_structure(r,b,generator=gen)
        self.assertTrue(torch.equal(before,gen.get_state()))
        with self.assertRaises(ValueError):run_structure(r,r.zero_bank(),teacher_specs=[{'kind':'linear','zero':[0,0],'full':[1,0],'extra':3}])
    def test_registry_schema_source_and_graph_flags_remain_explicit_and_guarded(self):
        r=self.registry();r.schema['$defs']['mask4']={}
        with self.assertRaises(StructureHeld):r.zero_bank()
        r=self.registry();r.heads.pop('mask_count')
        with self.assertRaises(StructureHeld):run_structure(r,{},generator=torch.Generator())
        r=self.registry();b=r.zero_bank();b['S']['node_kind']=b['S']['node_kind'].float()
        with self.assertRaises(StructureHeld):run_structure(r,b,generator=torch.Generator())
    def test_count_stop_accounts_for_radial_two_point_cost_and_unresolved_frontiers(self):
        r=self.registry();b=r.zero_bank()
        for name,value in [('mask_count',16),('node_kind','combine'),('fields_combine',()),('count_combine',16)]:self.force(r,b,'S',name,value)
        for name,value in [('node_kind','combine'),('fields_combine',()),('count_combine',16),('edge_mode','add')]:self.force(r,b,'T1',name,value)
        result=run_structure(r,b,generator=torch.Generator().manual_seed(4));self.assertEqual(result['terminal'],'stopped')
        last=result['trace']['steps'][-1];self.assertEqual(last['stage'],'T1');self.assertEqual(len(last['packet']['unresolved']),4096)
        self.assertEqual(last['packet']['fixed_points'],0)
