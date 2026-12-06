"""Synthetic admission/codec tests; these are not real corpus calibration evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import action_units_v2 as a


def h(text): return hashlib.sha256(text.encode()).hexdigest()


def registry():
    return {'schema':'training-source-registry/1','evaluation_family_ids':[],
            'renderer_fit_ids':[],'source_receipts_sha256':h('fixture registry receipts')}


def admit(*args, **kwargs):return a.admit(*args,admission_registry=registry(),**kwargs)
def model_target(*args, **kwargs):return a.model_target(*args,admission_registry=registry(),**kwargs)
def reusable(*args, **kwargs):return a.reusable(*args,admission_registry=registry(),**kwargs)


def identity():
    return {'contract_version':a.CONTRACT_VERSION,
        **{key:h(key) for key in ('executor_bundle_sha256','preprocess_sha256','action_order_sha256',
              'resolution_policy_sha256','mask_policy_sha256','calibration_sha256')},
        'source_admission_registry_sha256':a.digest(registry()),
        'canonical_context_long_edge':512,'tool_versions':{'dehaze':'fixture-dehaze-v2','clarity':'fixture-clarity-v1'},
        'legacy_op_order':['wb','exposure','curves','local'],'new_tool_order':['dehaze','clarity'],
        'targets':{'sky':{'mask_sha256':h('mask'),'geometry_sha256':h('geometry')}}}


def native():
    row={'pair_id':'pair','family_id':'family','split':'train','source_domain':'rendered_proxy',
        'r2':{role:{'sha256':h(role)} for role in ('before_jpg','final_jpg','before_xmp','after_xmp')},
        'label':{'lr_jpeg_xmp_sha256':h('translated'), 'action':[
            {'op':'wb','params':{'IncrementalTemperature':5}},
            {'op':'exposure','params':{'Exposure2012':1}},
            {'op':'curves','params':{'points':[[0,0],[255,250]]}},
            {'op':'dehaze','params':{'Dehaze':22}},
            {'op':'clarity','params':{'Clarity2012':30}}]},
        'flags':{'has_masks':False,'has_local_edits':False,'framing_matches':True,
                 'needs_homography':False,'renderer_fit_family':False},
        'source_build':{'scope_policy':'non-generative-sft-rl/20261022',
            'native_scope_revision':'all-retained-native-xmp/20261022',
            'native_settings_inventory_sha256':h('inventory'),
            'all_native_xml_sha256_verified':[h('before_xmp'),h('after_xmp'),h('auxiliary')]}}
    return row


def parts(row=None, executor=None, legacy=None, actions=None, hashes=None):
    row=native() if row is None else row;executor=identity() if executor is None else executor
    binding=a.bind(row,executor,source_hashes=hashes)
    legacy=[c for c in row['label']['action'] if c['op'] not in ('dehaze','clarity')] if legacy is None else legacy
    actions=[{'tool':'dehaze','amount':.4,'color':.2,'version':executor['tool_versions']['dehaze']},
             {'tool':'clarity','amount':-.3,'version':executor['tool_versions']['clarity']}] if actions is None else actions
    recipe={'settings':{'Exposure2012':1,'Dehaze':0,'Clarity2012':'0'},'curves':[[0,0],[255,250]]}
    program=a.make_program(recipe,legacy,actions,executor)
    evidence={'binding_sha256':binding['binding_sha256'],'program_sha256':a.digest(program),
        'executor_identity_sha256':binding['executor_identity_sha256'],'calibration_sha256':executor['calibration_sha256'],
        'source_before_sha256':binding['native_source']['before_jpg_sha256'],
        'source_final_sha256':binding['native_source']['final_jpg_sha256'],
        **{key:h(key) for key in ('fit_artifact_sha256','replay_artifact_sha256','canonical_input_sha256',
            'canonical_output_sha256','canonical_target_sha256')},'accepted':True,'finite':True,'metrics':{'fixture_error':1.2}}
    return row,executor,binding,recipe,legacy,actions,evidence


def sidecar(*args,**kwargs):
    row,executor,binding,recipe,legacy,actions,evidence=parts(*args,**kwargs)
    return row,executor,a.calibrated_sidecar(binding,recipe,legacy,actions,evidence)


class ActionContractTests(unittest.TestCase):
    def test_central_amount_mapping_color_and_named_target(self):
        ex=identity();actions=[{'tool':'dehaze','amount':-.25,'color':.3,'target':'sky','version':ex['tool_versions']['dehaze']}]
        before=copy.deepcopy(actions)
        result=a.to_strength_actions(actions,ex,contract_version=a.CONTRACT_VERSION)
        self.assertEqual(result,[{'tool':'dehaze','strength':-25.,'color':.3,'target':'sky','version':ex['tool_versions']['dehaze']}])
        self.assertEqual(actions,before)
    def test_versions_and_ranges_fail_closed(self):
        ex=identity()
        bad=[{'tool':'dehaze','amount':.5}, {'tool':'dehaze','amount':.5,'version':'wrong'},
             {'tool':'clarity','amount':1.1,'version':ex['tool_versions']['clarity']},
             {'tool':'dehaze','amount':True,'version':ex['tool_versions']['dehaze']},
             {'tool':'dehaze','amount':float('nan'),'version':ex['tool_versions']['dehaze']}]
        for action in bad:
            with self.subTest(action=action),self.assertRaises(a.ContractError):a.execution_actions([action],ex)
        with self.assertRaises(a.ContractError):a.to_strength_actions([],ex,contract_version='unknown')
    def test_color_is_not_a_clarity_param_or_a_rescaled_strength(self):
        ex=identity()
        for color in (-.1,1.1,float('inf'),True):
            with self.subTest(color=color),self.assertRaises(a.ContractError):
                a.compile_model_actions([{'op':'dehaze','params':{'amount':.3,'color':color}}],ex)
        with self.assertRaises(a.ContractError):a.compile_model_actions([{'op':'clarity','params':{'amount':.3,'color':.2}}],ex)
        compiled=a.compile_model_actions([{'op':'dehaze','params':{'amount':.3}}],ex)
        self.assertEqual(compiled['actions'][0]['color'],1.)
    def test_native_params_are_never_guessed_into_normalized_actions(self):
        ex=identity()
        for params in ({'Dehaze':30},{'amount':.3,'Dehaze':30},{'amount':.3,'strength':30},{'amount':.3,'version':'pretend'}):
            with self.subTest(params=params),self.assertRaises(a.ContractError):a.compile_model_actions([{'op':'dehaze','params':params}],ex)
        with self.assertRaises(a.ContractError):a.compile_model_actions([{'op':'local','params':{'mask':{'LocalClarity2012':20}}}],ex)
    def test_compiler_enforces_order_and_known_mask_geometry(self):
        ex=identity()
        for target in ([{'op':'clarity','params':{'amount':.2}},{'op':'dehaze','params':{'amount':.1}}],
                       [{'op':'dehaze','params':{'amount':.1}},{'op':'wb','params':{}}],
                       [{'op':'dehaze','params':{'amount':.1,'target':'unknown'}}]):
            with self.subTest(target=target),self.assertRaises(a.ContractError):a.compile_model_actions(target,ex)
    def test_pending_sidecars_have_no_model_target(self):
        ex=identity();ex['calibration_sha256']=None;row=native()
        pending=a.pending_sidecar(a.bind(row,ex))
        self.assertIsNone(pending['actions']);self.assertIsNone(pending['legacy_actions'])
        self.assertFalse(reusable(pending,row,ex))
        with self.assertRaises(a.AdmissionError):model_target(pending,row,ex)
    def test_unified_target_preserves_other_actions_without_provenance(self):
        row,ex,record=sidecar();snapshot=copy.deepcopy(row)
        loaded=json.loads(json.dumps(record));target=model_target(loaded,row,ex)
        self.assertEqual(target[:3],row['label']['action'][:3])
        self.assertEqual(target[3],{'op':'dehaze','params':{'amount':.4,'color':.2}})
        self.assertEqual(target[4],{'op':'clarity','params':{'amount':-.3}})
        self.assertNotIn('version',json.dumps(target));self.assertNotIn('sha256',json.dumps(target))
        compiled=a.compile_model_actions(target,ex)
        self.assertEqual(compiled['actions'],loaded['actions']);self.assertEqual(compiled['legacy_actions'],loaded['legacy_actions'])
        self.assertEqual(row,snapshot)
    def test_every_executor_dimension_and_native_source_invalidates_reuse(self):
        row,ex,record=sidecar();self.assertTrue(reusable(record,row,ex))
        for key in ('executor_bundle_sha256','preprocess_sha256','action_order_sha256','resolution_policy_sha256',
                    'mask_policy_sha256','calibration_sha256'):
            changed=copy.deepcopy(ex);changed[key]=h('changed-'+key)
            with self.subTest(key=key):self.assertFalse(reusable(record,row,changed))
        changed=copy.deepcopy(ex);changed['targets']['sky']['geometry_sha256']=h('new geometry')
        self.assertFalse(reusable(record,row,changed))
        changed=copy.deepcopy(row);changed['label']['action'][0]['params']['IncrementalTemperature']=6
        self.assertFalse(reusable(record,changed,ex))
    def test_missing_native_hash_requires_explicit_override_each_time(self):
        row=native();value=row['r2'].pop('before_xmp')['sha256'];ex=identity()
        with self.assertRaises(a.ContractError):a.bind(row,ex)
        overrides={'before_xmp_sha256':value}
        row,ex,b,recipe,legacy,actions,evidence=parts(row=row,executor=ex,hashes=overrides)
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence)
        with self.assertRaises(a.ContractError):admit(record,row,ex)
        self.assertEqual(admit(record,row,ex,source_hashes=overrides),record)
    def test_replay_and_program_tampering_refuse_admission(self):
        row,ex,record=sidecar()
        for key,value in [('actions',[]),('replay_evidence',None),('program_sha256',h('wrong'))]:
            changed=copy.deepcopy(record);changed[key]=value
            with self.subTest(key=key),self.assertRaises(a.ContractError):admit(changed,row,ex)
        changed=copy.deepcopy(record);changed['replay_evidence']['metrics']['fixture_error']=0
        with self.assertRaisesRegex(a.AdmissionError,'content hash'):admit(changed,row,ex)
    def test_missing_failed_or_unbound_fit_never_admits(self):
        row,ex,b,recipe,legacy,actions,evidence=parts()
        for field,value in [('accepted',False),('fit_artifact_sha256',None),('binding_sha256',h('wrong')),
                            ('metrics',{}),('calibration_sha256',h('wrong'))]:
            bad=copy.deepcopy(evidence);bad[field]=value
            with self.subTest(field=field),self.assertRaises(a.ContractError):a.calibrated_sidecar(b,recipe,legacy,actions,bad)
    def test_supported_other_action_families_cannot_be_dropped(self):
        row=native();legacy=[row['label']['action'][0]]
        row,ex,record=sidecar(row=row,legacy=legacy)
        with self.assertRaisesRegex(a.AdmissionError,'families were dropped'):admit(record,row,ex)
    def test_changed_legacy_payload_requires_explicit_materialization_replay(self):
        row=native();legacy=copy.deepcopy(row['label']['action'][:3]);legacy[1]['params']['Exposure2012']=.5
        row,ex,b,recipe,legacy,actions,evidence=parts(row=row,legacy=legacy)
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence)
        with self.assertRaisesRegex(a.AdmissionError,'payloads changed'):admit(record,row,ex)
        evidence['legacy_action_coverage']={'covered':True,'native_other_actions_sha256':a.digest(row['label']['action'][:3]),
            'prepared_legacy_actions_sha256':a.digest(legacy),'artifact_sha256':h('real materialization fixture')}
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence);admit(record,row,ex)
    def test_masks_and_local_conversion_require_explicit_replay_coverage(self):
        row=native();row['flags']['has_masks']=True
        row,ex,b,recipe,legacy,actions,evidence=parts(row=row)
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence)
        with self.assertRaisesRegex(a.AdmissionError,'unsupported/pending'):admit(record,row,ex)
        evidence['native_local_coverage']={'covered':True,'program_sha256':evidence['program_sha256'],
            'mask_policy_sha256':ex['mask_policy_sha256'],'artifact_sha256':h('actual local fixture')}
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence);admit(record,row,ex)
    def test_nonzero_native_global_or_local_scaffold_values_are_refused(self):
        row,ex,b,recipe,legacy,actions,evidence=parts()
        for prepared in ({'settings':{'Dehaze':2}},{'masks':[{'LocalClarity2012':1}]}):
            with self.subTest(prepared=prepared),self.assertRaises(a.AdmissionError):a.make_program(prepared,legacy,actions,ex)
    def test_uncertified_native_scope_cannot_be_promoted_by_replay(self):
        row=native();row['source_build'].pop('native_scope_revision');row,ex,record=sidecar(row=row)
        with self.assertRaisesRegex(a.AdmissionError,'scope qualification'):admit(record,row,ex)

    def test_current_registry_is_required_and_eval_or_fit_sources_are_refused(self):
        row,ex,record=sidecar()
        with self.assertRaisesRegex(a.AdmissionError,'registry required'):a.admit(record,row,ex)
        changed=registry();changed['renderer_fit_ids']=['family']
        with self.assertRaisesRegex(a.AdmissionError,'registry differs'):
            a.admit(record,row,ex,admission_registry=changed)
        for key in ('evaluation_family_ids','renderer_fit_ids'):
            current=registry();current[key]=['family'];executor=identity()
            executor['source_admission_registry_sha256']=a.digest(current)
            row,ex,record=sidecar(executor=executor)
            with self.subTest(key=key),self.assertRaisesRegex(a.AdmissionError,'source is excluded'):
                a.admit(record,row,ex,admission_registry=current)
        row=native();row['flags']['renderer_fit_family']=True;row,ex,record=sidecar(row=row)
        with self.assertRaisesRegex(a.AdmissionError,'explicitly belongs'):admit(record,row,ex)
    def test_unknown_framing_and_geometry_require_bound_conversion_evidence(self):
        row=native();row['flags']['framing_matches']=None
        row,ex,b,recipe,legacy,actions,evidence=parts(row=row)
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence)
        with self.assertRaisesRegex(a.AdmissionError,'Framing/geometry'):admit(record,row,ex)
        evidence['geometry_conversion_coverage']={'covered':True,'program_sha256':evidence['program_sha256'],
            'preprocess_sha256':ex['preprocess_sha256'],'artifact_sha256':h('actual geometry fixture')}
        record=a.calibrated_sidecar(b,recipe,legacy,actions,evidence);admit(record,row,ex)


if __name__=='__main__':unittest.main()
