"""Metadata/probability only; actual existing resources read, no LUT pixels."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from action_units_v2 import digest
from policy_probability_v1 import TraceSession,completion_bound
from . import LookRegistry,LookHeld,inventory_looks,verify_inventory,profile_binding
from . import events

E=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
LOOKS=E/'overnight_20261030/dependency_supplement/looks'


class LookEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.schema=json.loads((E/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']

    def registry(self):return LookRegistry(self.schema)

    def project(self,registry,params,**options):
        return registry.project_call({'op':'look','params':params},mask_names=options.get('mask_names',()),
            call_index=3,original_program_sha256=digest('explicit synthetic containing program'))

    def test_exact59_names_required_name_four_complete_fieldsets_and_value_specs(self):
        r=self.registry();self.assertEqual(len(r.names),59);self.assertEqual(len(r.fieldsets),4)
        self.assertTrue(all('name' in f for f in r.fieldsets))
        self.assertEqual(r.heads[r.value_head('name')].values,r.names)
        self.assertEqual(r.heads[r.value_head('amount')].defaults,(1.,))
        self.assertEqual(r.heads[r.value_head('OverrideLookVignette')].values,(False,True,'False','True'))
        self.assertEqual(len(r.config_heads()),5);self.assertEqual(r.slots(2),(-1,0,1))
        for field in r.fieldsets:self.assertEqual(r.fieldset_selected(list(field)),field)
        for fields in ((),('amount',),('name','amount'),('name','name')):
            with self.assertRaises(ValueError):r.fieldset_observed(fields)

    def test_name_flag_and_selection_categoricals_have_complete_normalized_mass(self):
        r=self.registry()
        for head in (r.selection,r.heads[r.value_head('name')],r.heads[r.value_head('OverrideLookVignette')]):
            logits=torch.linspace(-2,2,head.output_width,dtype=torch.float64,requires_grad=True);law=head.distribution(logits)
            mass=torch.stack([law.log_prob(v).exp() for v in head.values]).sum()
            torch.testing.assert_close(mass,torch.tensor(1.,dtype=torch.float64),atol=1e-13,rtol=1e-13)
            (-law.log_prob(head.values[0])).backward();self.assertGreater(float(logits.grad.abs().sum()),0.)

    def test_amount_boundary_default_atoms_and_continuous_mass_normalize(self):
        r=self.registry();head=r.heads[r.value_head('amount')]
        raw=torch.tensor([.7,-.8,.3,-.2],dtype=torch.float64,requires_grad=True);law=head.distribution(raw)
        interior=law.log_weights[0].exp()*(torch.special.ndtr((2-law.mean)/law.sigma)-torch.special.ndtr((0-law.mean)/law.sigma))
        mass=sum(law.atom_log_mass(x).exp() for x in (0.,1.,2.))+interior
        torch.testing.assert_close(mass,raw.new_tensor(1.),atol=1e-13,rtol=1e-13)
        for value in (0.,1.,2.):torch.testing.assert_close(law.log_prob(value),law.atom_log_mass(value),atol=0,rtol=0)
        (-law.log_prob(.25)-law.log_prob(1.)).backward();self.assertTrue(bool(torch.isfinite(raw.grad).all()))
        self.assertGreater(float(raw.grad.abs().sum()),0.)

    def test_every_flag_type_omission_amount_presentation_and_signed_zero_restore(self):
        r=self.registry()
        for flag in (False,True,'False','True'):
            for amount in (None,0,-0.0,1,1.0,2.0):
                params={'name':'Modern 01','OverrideLookVignette':flag}
                if amount is not None:params['amount']=amount
                projected=self.project(r,params)
                self.assertEqual(digest(projected.materialize(projected.observations)),digest({'op':'look','params':params}))
                self.assertEqual(len(projected.events),2+int(amount is not None))
                if amount is None:self.assertNotIn('amount',projected.packet['source_call']['params'])

    def test_actual_mask_named_global_is_local_and_addresses_do_not_collide(self):
        r=self.registry();global_call=self.project(r,{'name':'Modern 01'},mask_names=('global',))
        local_call=self.project(r,{'name':'Modern 01','target':'global'},mask_names=('global',))
        self.assertEqual(global_call.packet['target_slot'],-1);self.assertEqual(local_call.packet['target_slot'],0)
        self.assertNotEqual(global_call.events[0]['event_path'],local_call.events[0]['event_path'])
        self.assertEqual(local_call.materialize(local_call.observations)['params']['target'],'global')
        with self.assertRaises(ValueError):self.project(r,{'name':'Modern 01','target':'global'})

    def test_current_values_are_observations_not_query_features(self):
        r=self.registry();a=self.project(r,{'name':'Modern 01','amount':.3,'OverrideLookVignette':'False'})
        b=self.project(r,{'name':'Vintage 01','amount':1.7,'OverrideLookVignette':True})
        self.assertEqual(a.events,b.events);self.assertNotEqual(a.observations,b.observations)
        self.assertNotEqual(a.packet['projection_sha256'],b.packet['projection_sha256'])

    def test_JSON_literal_trace_replay_uses_exact_qualified_primitives(self):
        r=self.registry();projected=self.project(r,{'name':'Modern 01','amount':1,'OverrideLookVignette':'True'})
        def trace(replay=None):
            t=TraceSession(digest(r.identity),digest('explicit fixture primitive coefficients'),anchor=torch.tensor(0.,dtype=torch.float64),replay=replay)
            for event in projected.events:
                h=r.heads[event['query']['head']];law=h.distribution(torch.linspace(-.3,.4,h.output_width,dtype=torch.float64))
                t.decision(event['event_path'],'V',law,**({} if replay else {'teacher_forced':True,'observed':projected.observations[event['event_path']]}))
            return t.finish(),t.scores()
        actor,score=trace();reference,other=trace(json.loads(json.dumps(actor)))
        self.assertEqual(actor,reference);torch.testing.assert_close(score['whole_log_prob'],other['whole_log_prob'],atol=0,rtol=0)
        self.assertEqual(score['scored_events'],3)

    def test_bad_flags_names_amounts_targets_and_extra_fields_hold(self):
        r=self.registry()
        for params in ({'name':'unknown'},{'name':'Modern 01','amount':True},
            {'name':'Modern 01','amount':float('nan')},{'name':'Modern 01','amount':2.1},
            {'name':'Modern 01','OverrideLookVignette':1},{'name':'Modern 01','OverrideLookVignette':'true'},
            {'name':'Modern 01','extra':1},{'amount':1}):
            with self.assertRaises(ValueError):self.project(r,params)

    def test_selected_fields_cannot_be_dropped_or_added_on_materialization(self):
        r=self.registry();p=self.project(r,{'name':'Modern 01','amount':1.0});values=p.observations
        with self.assertRaises(ValueError):p.materialize({})
        with self.assertRaises(ValueError):p.materialize({**values,'unselected_flag':True})
        values[next(e['event_path'] for e in p.events if e['field']=='amount')]=3
        with self.assertRaises(ValueError):p.materialize(values)

    def test_registry_projection_receiver_source_and_observation_mutations_hold(self):
        r=self.registry();p=self.project(r,{'name':'Modern 01'});p.registry=self.registry()
        with self.assertRaises(ValueError):p.verify()
        r=self.registry();p=self.project(r,{'name':'Modern 01'});p._observed[next(iter(p._observed))]='Modern 02'
        with self.assertRaises(ValueError):p.verify()
        r=self.registry();other=self.registry();r.value_head=other.value_head
        with self.assertRaises(ValueError):r.verify()
        r=self.registry()
        with patch.object(events,'_code',lambda:{}):
            with self.assertRaises(ValueError):r.verify()


class LookResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        LookEventTests.setUpClass.__func__(cls)
        cls.inventory=inventory_looks(LOOKS/'tables_v1',(LOOKS/'looks_census_full.json',LOOKS/'looks_census.json'),max_table_bytes=64*1024**2)
        cls.actual_identity=json.loads((E/'look_program_events_followup_20261030/actual_resource_smoke_v2/ACTUAL_RENDERER_IDENTITY.json').read_text())

    def test_actual_existing59_resource_metadata_is_authenticated_without_loading_deltas(self):
        checked=verify_inventory(self.inventory)
        self.assertEqual(checked['status'],'metadata_verified');self.assertEqual(len(checked['catalog']),59)
        self.assertFalse(checked['table_metadata']['deltas_values_loaded'])
        self.assertEqual(checked['table_metadata']['deltas_shape'],[476,25,25,25,3])
        self.assertEqual(checked['table_metadata']['deltas_dtype'],'float32')
        self.assertTrue(all(v['span']==[0.,2.] for v in checked['catalog'].values()))

    def test_missing_resources_or_explicit_read_bound_remain_held_without_fake_LUTs(self):
        with tempfile.TemporaryDirectory() as path:
            missing=inventory_looks(path,(Path(path)/'absent.json',),max_table_bytes=1024)
            self.assertEqual(missing['status'],'held');self.assertEqual(missing['catalog'],{})
        small=inventory_looks(LOOKS/'tables_v1',(LOOKS/'looks_census_full.json',),max_table_bytes=1)
        self.assertEqual(small['status'],'held');self.assertEqual(small['catalog'],{})

    def test_catalog_profile_identity_is_explicit_and_does_not_claim_pixel_qualification(self):
        r=LookRegistry(self.schema)
        held=profile_binding(r,self.inventory,{})
        self.assertFalse(held['catalog_matches_supplied_runtime_identity'])
        binding=profile_binding(r,self.inventory,self.actual_identity)
        self.assertTrue(binding['catalog_matches_supplied_runtime_identity'])
        self.assertFalse(binding['pixel_or_full_controller_qualification'])
        self.assertFalse(binding['training_admission'])

    def test_same_catalog_different_table_or_manifest_hash_is_held(self):
        r=LookRegistry(self.schema)
        for name in ('looks.npz','looks_manifest.json'):
            supplied=copy.deepcopy(self.actual_identity)
            supplied['bundle_manifest']['resources']['looks'][name]='0'*64
            self.assertEqual(supplied['look_catalog_sha256'],self.inventory['catalog_sha256'])
            binding=profile_binding(r,self.inventory,supplied)
            self.assertFalse(binding['catalog_matches_supplied_runtime_identity'])
            self.assertTrue(any(h['reason']=='actual_runtime_look_table_or_manifest_bytes_missing_or_different' for h in binding['holds']))

    def test_missing_resource_hash_names_bundle_and_wrong_configured_path_are_held(self):
        r=LookRegistry(self.schema)
        for mode in ('bundle','resources','looks','npz','manifest','extra','configured','path','wrong_path','catalog_only'):
            supplied=copy.deepcopy(self.actual_identity)
            if mode=='bundle':supplied.pop('bundle_manifest')
            elif mode=='resources':supplied['bundle_manifest'].pop('resources')
            elif mode=='looks':supplied['bundle_manifest']['resources'].pop('looks')
            elif mode=='npz':supplied['bundle_manifest']['resources']['looks'].pop('looks.npz')
            elif mode=='manifest':supplied['bundle_manifest']['resources']['looks'].pop('looks_manifest.json')
            elif mode=='extra':supplied['bundle_manifest']['resources']['looks']['unregistered.npz']='0'*64
            elif mode=='configured':supplied['bundle_manifest'].pop('configured_resources')
            elif mode=='path':supplied['bundle_manifest']['configured_resources'].pop('looks')
            elif mode=='wrong_path':supplied['bundle_manifest']['configured_resources']['looks']=self.inventory['directory']+'/different'
            else:supplied={'look_catalog_sha256':self.inventory['catalog_sha256']}
            self.assertFalse(profile_binding(r,self.inventory,supplied)['catalog_matches_supplied_runtime_identity'])

    def test_tampered_catalog_or_inventory_is_rejected(self):
        changed=copy.deepcopy(self.inventory);changed['catalog']['Modern 01']['span']=[0,1]
        with self.assertRaises(ValueError):verify_inventory(changed)
        changed=copy.deepcopy(self.inventory);changed['inventory_sha256']='0'*64
        with self.assertRaises(ValueError):verify_inventory(changed)


if __name__=='__main__':unittest.main()
