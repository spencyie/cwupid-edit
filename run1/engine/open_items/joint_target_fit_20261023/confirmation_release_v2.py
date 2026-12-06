"""New explicit v6/v4 confirmation authority, never an image decoder/fetcher.

Historical release-v1 behavior is preserved. Its source-only inventory audit
is reused and pinned; its search validator is not used to admit new settings.
Only an externally SHA-pinned, root-issued current release can grant a ticket.
"""
import copy,hashlib,json,math,os,platform,socket,sys
from pathlib import Path
from action_units_v2 import canonical,digest
from joint_study_release_v1 import guard as sources_v1
from joint_study_release_v1.search_pins import topology_reservation,allocation

VERSION='joint-confirmation-study-release/20261023-v3-v6-v4-native-context'
DENOMINATOR=200
THREAD_ENV=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')
CAPS=copy.deepcopy(sources_v1.CAPS);HORIZON=copy.deepcopy(sources_v1.HORIZON)
PURPOSES=copy.deepcopy(sources_v1.PURPOSES)
REAL_SELECTION_SHA256=sources_v1.REAL_SELECTION_SHA256
GuardError=sources_v1.GuardError
inspect_sources=sources_v1.inspect_sources
actual_source_refs=sources_v1.actual_source_refs
source_registry=sources_v1.source_registry
sha_file=sources_v1.sha_file
reference=sources_v1.reference


def _check(value,message):
    if not value:raise GuardError(message)


def original_path(root,name):
    """Containment only for exact original-role filenames; never a decoder.

    The historical metadata helper deliberately rejects image suffixes. Keep
    that guard intact rather than weakening it to build an image destination.
    """
    _check(name in {'before.jpg','final.jpg'},'only the two declared original-role filenames are allowed')
    root=Path(root).resolve();path=(root/name).resolve()
    _check(path.is_relative_to(root),'original destination escapes its source folder')
    return path


def artifact_reference(ref,config):
    """Resolve canonical frozen proof/code refs to an explicit host location."""
    return {**ref,'path':str(sources_v1._mapped(ref['path'],config['source_path_maps']))}


def identity():
    return {'version':VERSION,'source_inspection':sources_v1.identity(),
        'code_sha256':{p.name:sha_file(p) for p in sorted(Path(__file__).parent.glob('confirmation*.py'))},
        'pixel_operation':'none; current release precedes original object byte verification and decoder'}


def native_protocol():
    from . import native_guard_v1 as guard
    return {'implementation_version':guard.VERSION,'defaults':copy.deepcopy(guard.DEFAULTS),'rules':list(guard.RULES),
        'actual_native_exports_including_state':4,'native_candidates':3,'native_state_verifications':1,
        'selection':'actual native human-final metric; aligned2x ranks only; primary/screen/all-blur-zero candidates dedup',
        'gate':'all200 native-selected same-program witnesses with actual RL/native and one-step context verified; missing or refused=positive infinity',
        'canonical_primary':'retained separately; selected canonical metric belongs to native-selected program',
        'lossless_recovery':'protected float32/proof/metric ledger; no repeated unknown or completed native invocation'}


def tier_identity():
    from . import untrusted_native_v1 as proposer,untrusted_stage_v1 as stage
    return {'version':stage.VERSION,'proposer_version':proposer.VERSION,
        'code_sha256':{p.name:sha_file(p) for p in [Path(proposer.__file__),Path(stage.__file__)]},
        'literal_programs':4,'composite':'all active corrections within actual public caps; reserve4 warp points; source-shared finite contour budget',
        'individuals':'up to3 source-order alternatives; no target-ranked proposal generation',
        'eligibility':'existing verified source only; unknown native coordinates remain uncertain identity-warp hypotheses',
        'refinement':'only best complete geometry may refine; independent base and best direct literal retained',
        'extra_budget':False,'renderer_calls_in_preparation':0}


def validate_settings(settings,require_frozen=False):
    expected={'search','selection','execution','mask_proposals','untrusted_native_masks','seed_programs','native_outcome_policy','model_context','source_transport'}
    _check(isinstance(settings,dict) and set(settings)==expected,'complete explicit v6/v4/tier/native/context settings required')
    search=settings['search']
    _check(set(search)=={'solver_version','global_budget','joint_budget','global_seconds','joint_seconds','goal','seed','options'} and search['solver_version']=='v4','new release requires explicit solver-v4')
    _check(set(search['options'])=={'solver_v2_no_jacobian'} and type(search['options']['solver_v2_no_jacobian']) is bool,'exact actual Jacobian flag required')
    from . import solver
    _check(search['seed']==solver.PROTOCOL['seed'],'declared seed must equal actual fixed search seed')
    for name in ['global_budget','joint_budget','seed']:_check(type(search[name]) is int and search[name]>0,'positive integer '+name+' required')
    for name in ['global_seconds','joint_seconds','goal']:_check(type(search[name]) in (int,float) and math.isfinite(search[name]) and search[name]>0,'finite positive '+name+' required')
    _check(settings['selection']=={'denominator':200,'only_family':[],'stratum':'all','renderer_ready_filter':False,'geometry_filter':False,'easy_filter':False,'drop_failed_sources':False},'all200 denominator without execution-ready or outcome filters required')
    execution=settings['execution']
    _check(execution=={'backend':'v6','workers_per_host':1,'threads':{**{key:1 for key in THREAD_ENV},'OpenCV':1},'canonical_long_edge':512,'native_export':True,'native_guard':'v1','mask_caps':CAPS,'model_horizon':HORIZON},'exact actual v6/native-guard/thread/mask/horizon settings required')
    from joint_target_mask_proposals_v1 import identity as proposal_identity
    _check(settings['mask_proposals']=={'enabled':True,'identity':proposal_identity()},'actual all-kind source proposal implementation must be enabled and pinned')
    _check(settings['untrusted_native_masks']=={'option':'v1','identity':tier_identity()},'actual optional tier flag and implementation must match')
    _check(isinstance(settings['seed_programs'],dict),'explicit pinned seed-program references required')
    from policy_study_context_v1 import protocol as context_protocol
    from .confirmation_fetch_v2 import protocol as fetch_protocol
    for name,protocol in [('native_outcome_policy',native_protocol()),('model_context',context_protocol()),('source_transport',fetch_protocol())]:
        row=settings[name]
        _check(isinstance(row,dict) and set(row)=={'status','protocol','artifacts'} and row['status'] in {'pending','frozen'} and row['protocol']==protocol and isinstance(row['artifacts'],dict),'exact actual '+name+' protocol/artifacts required')
        if require_frozen:_check(row['status']=='frozen' and row['artifacts'],'root review/freeze pending: '+name)
    _check({'reader','launcher','connection'}<=set(settings['source_transport']['artifacts']),'actual credentialed reader, launcher and public connection file pins required')
    canonical(settings)


def settings_from_args(args,policies):
    """Project actual parsed execution arguments, never a parallel declaration."""
    from .solver import PROTOCOL
    from joint_target_mask_proposals_v1 import identity as proposal_identity
    value={'search':{'solver_version':args.solver_version,'global_budget':args.global_budget,'joint_budget':args.joint_budget,
        'global_seconds':args.global_seconds,'joint_seconds':args.joint_seconds,'goal':args.goal,'seed':PROTOCOL['seed'],
        'options':{'solver_v2_no_jacobian':args.solver_v2_no_jacobian}},
        'selection':{'denominator':200,'only_family':list(args.only_family),'stratum':args.stratum,'renderer_ready_filter':False,'geometry_filter':False,'easy_filter':False,'drop_failed_sources':False},
        'execution':{'backend':args.runtime,'workers_per_host':1,'threads':{**{key:1 for key in THREAD_ENV},'OpenCV':1},'canonical_long_edge':512,
            'native_export':args.export,'native_guard':args.native_guard,'mask_caps':CAPS,'model_horizon':HORIZON},
        'mask_proposals':{'enabled':args.solver_version=='v4','identity':proposal_identity()},
        'untrusted_native_masks':{'option':args.untrusted_native_masks,'identity':tier_identity()},'seed_programs':{},
        'native_outcome_policy':copy.deepcopy(policies['native_outcome_policy']),'model_context':copy.deepcopy(policies['model_context']),
        'source_transport':copy.deepcopy(policies['source_transport'])}
    _check(args.seed_run is None and not args.extra_seed_runs,'confirmation has no engineering or target witness-bank warm seeds')
    validate_settings(value,True);return value


def search_binding(settings):
    from . import solver,solver_v2,solver_v3,solver_v4,topology_v3,untrusted_stage_v1
    from policy_fine_units_v1 import units
    _check(issubclass(solver_v4.PhysicalFineSearch,solver_v3.TopologySearch) and issubclass(solver_v3.TopologySearch,solver_v2.AllocationSearch),'actual solver-v4 inheritance differs')
    search=settings['search'];budget=search['joint_budget'];wall=search['joint_seconds']
    topology=topology_reservation(topology_v3.__file__,budget,wall)
    remaining_budget=max(0,budget-topology['effective']['unit_cap']);remaining_wall=max(0.,wall-topology['effective']['wall_cap'])
    tier=topology_reservation(untrusted_stage_v1.__file__,remaining_budget,remaining_wall)
    return {'solver':{'class':'joint_target_fit_20261023.solver_v4.PhysicalFineSearch','version':solver_v4.VERSION,'class_version':solver_v4.PhysicalFineSearch.version},
        'inheritance':{'v3':solver_v3.VERSION,'v2':solver_v2.VERSION,'base':solver.PROTOCOL},
        'source_sha256':{Path(module.__file__).name:sha_file(module.__file__) for module in [solver,solver_v2,solver_v3,solver_v4,topology_v3,untrusted_stage_v1]},
        'physical_unit_helper':{'version':units.VERSION,'source_sha256':sha_file(units.__file__)},
        'global_use_jacobian':False,'joint_use_jacobian':not search['options']['solver_v2_no_jacobian'],
        'allocation_template':copy.deepcopy(solver_v2.PHASES),'global_initial':allocation(solver_v2.PHASES['global'],search['global_budget'],search['global_seconds']),
        'topology_reservation':topology,'tier_reservation_if_topology_full':tier,
        'joint_initial_if_both_reservations_full':allocation(solver_v2.PHASES['joint'],max(0,remaining_budget-tier['effective']['unit_cap']),max(0.,remaining_wall-tier['effective']['wall_cap'])),
        'actual_ledgers_required':True,'unattempted_and_refused_fates_retained':True,
        'time':'actual preparation/replays charged inside joint; nonpreemptive overruns recorded; terminal native is declared extra'}


def context_budget(config):
    from policy_context_v1.budget import ContextBudget
    from policy_study_context_v1.qualification import PIN,LIMIT,MIN_PIXELS,MAX_PIXELS
    return ContextBudget(config['tokenizer'],PIN,context_limit=LIMIT,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)


def capture_runtime(config,inspection,settings):
    validate_settings(settings)
    _check(set(config)=={'backend','cfg','models','local_models','reconstruction','source_path_maps','tokenizer'} and config['backend']=='v6','explicit fixed-v6 host configuration required')
    _check(all(os.environ.get(key)=='1' for key in THREAD_ENV),'actual OMP/BLAS/NUMEXPR/VECLIB threads must all equal1')
    import cv2,jpath_fast,training_renderer
    from training_executor import policy_renderer
    from policy_training_v3.adapter import runtime_factory
    from policy_tools_v4 import export_contract
    from .study import fit_one  # Preload the real pipeline before pinning pools.
    from skimage.color import rgb2lab,deltaE_ciede2000
    from policy_study_context_v1 import identity as context_identity
    from confirmation_outcome_audit_v1 import identity as outcome_identity
    from confirmation_raw_verifier_v1.verifier import identity as verifier_identity
    from threadpoolctl import threadpool_info
    cv2.setNumThreads(0);_check(cv2.getNumThreads()==1,'actual OpenCV sequential execution required')
    training_renderer._ACTIVE_BUNDLE_SHA=None
    registry=source_registry(inspection);renderer=policy_renderer('v6',jpath_fast.Fast(config['cfg'],config['models']),registry,reconstruction=config['reconstruction'])
    runtime_factory(renderer);budget=context_budget(config)
    pools=threadpool_info();_check(all(row['num_threads']<=1 for row in pools),'actual managed numerical pool exceeds1')
    for before,after in config['source_path_maps'].items():_check(Path(before).is_absolute() and Path(after).is_absolute(),'absolute host source path maps required')
    artifact_pins={}
    for name,ref in settings['seed_programs'].items():
        mapped=artifact_reference(ref,config);sources_v1._bytes(mapped);artifact_pins['seed/'+name]=mapped
    for name in ['native_outcome_policy','model_context','source_transport']:
        for key,ref in settings[name]['artifacts'].items():
            mapped=artifact_reference(ref,config);sources_v1._bytes(mapped);artifact_pins[name+'/'+key]=mapped
    code_root=Path(training_renderer.__file__).resolve().parent;manifest=code_root/'snapshot_manifest.json'
    _check(manifest.is_file() and not manifest.is_symlink(),'immutable complete code snapshot manifest required before runtime capture')
    code=sources_v1._json(reference(manifest));_check(isinstance(code.get('files'),dict) and code['files'],'complete code snapshot file map required')
    for name,entry in code['files'].items():
        path=(code_root/name).resolve();expected=entry if isinstance(entry,str) else entry['sha256']
        _check(path.is_relative_to(code_root) and path.is_file() and sha_file(path)==expected,'frozen code snapshot bytes differ: '+name)
    frozen_code={'root':str(code_root),'manifest':reference(manifest),'file_map_sha256':digest(code['files'])}
    local=Path(config['local_models']);_check((local/'local_manifest.json').is_file(),'complete local numeric resources required')
    return {'guard_identity':identity(),'config':copy.deepcopy(config),'host':{'node':socket.gethostname(),'system':platform.system(),'machine':platform.machine(),'python':str(Path(sys.executable).resolve()),'python_version':platform.python_version()},
        'executor_identity':copy.deepcopy(renderer.identity),'executor_identity_sha256':digest(renderer.identity),'source_registry_sha256':digest(registry),
        'actual_tool_contract':export_contract(renderer),'actual_context_budget_identity':copy.deepcopy(budget.identity),'context_component':context_identity(),
        'outcome_component':outcome_identity(),
        'raw_outcome_verifier_identity':verifier_identity(),
        'frozen_code_snapshot':frozen_code,
        'resolved_frozen_artifacts':artifact_pins,
        'study_python_sha256':{str(p.relative_to(Path(__file__).parent)):sha_file(p) for p in sorted(Path(__file__).parent.rglob('*.py')) if '__pycache__' not in p.parts},
        'search_binding':search_binding(settings),'numeric_and_config_pins':{'cfg':reference(config['cfg']),'local':{str(p.relative_to(local)):reference(p) for p in sorted(local.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}},
        'actual_threads':{**{key:int(os.environ[key]) for key in THREAD_ENV},'OpenCV':cv2.getNumThreads()},'managed_threadpools':pools}


def draft_release(inspection,settings,allowed_hosts,assignments):
    validate_settings(settings);ids=inspection['snapshot']['ordered_pair_ids']
    _check(len(allowed_hosts)==2 and set(assignments)==set(allowed_hosts) and all(len(values)==100 for values in assignments.values()) and sorted(p for values in assignments.values() for p in values)==sorted(ids),'two pinned hosts must each receive100 and cover every selected200 source exactly once')
    return {'schema':VERSION,'status':'unissued_draft','guard_identity':identity(),'source_snapshot':copy.deepcopy(inspection['snapshot']),'source_snapshot_sha256':digest(inspection['snapshot']),
        'issuance_observation':copy.deepcopy(inspection['observation']),'settings':copy.deepcopy(settings),'allowed_hosts':copy.deepcopy(allowed_hosts),'assignments':copy.deepcopy(assignments),
        'required_root_authorization':{'issued_by':'pending root','issued_utc':'pending root','purposes':PURPOSES,'before_any_confirmation_fetch_decode':True,'training_authorized':False},
        'fate_policy':'all200 remain selected; native/context/RL pending=positive infinity for conservative median; no training admission','completeness_scope':sources_v1.SCOPE}


def _existing_originals(inspection,release_sha,host_id,assigned,config,actual_runtime_sha,staging_index):
    """Versioned partial-fetch resume: every existing original needs its receipt.

    A receipt never grants authority: the independently supplied root release
    has already been verified. Both original roles remain separate fates even
    when two roles share one content-addressed remote object.
    """
    present=inspection['observation']['image_paths_present_stat_only']
    if not present and staging_index is None:return []
    _check(staging_index is not None,'existing originals require release-bound staging receipts; no pre-fetch bypass')
    index=json.loads(Path(staging_index).read_bytes())
    _check(index.get('schema')=='confirmation-original-role-staging/2' and index.get('release_sha256')==release_sha and index.get('host_id')==host_id,'staging index belongs to another release or host')
    initial=sources_v1._json(index['initial_before_fetch_ticket'])
    _check(initial.get('schema')=='confirmation-study-preflight-ticket/2' and initial.get('release_sha256')==release_sha and initial.get('host_id')==host_id
        and initial.get('boundary')=='before_fetch' and initial.get('initial_before_fetch') is True and initial.get('actual_runtime_sha256')==actual_runtime_sha
        and initial.get('source_snapshot_sha256')==digest(inspection['snapshot']) and initial.get('assigned_pair_ids')==assigned,'original initial blank pre-fetch ticket differs')
    selected=sources_v1._json(inspection['observation']['physical_references']['selection']);expected={}
    for row in selected['rows']:
        root=sources_v1._mapped(row['path'],config['source_path_maps'])
        for role,name in [('before_jpg','before.jpg'),('final_jpg','final.jpg')]:expected[str(original_path(root,name))]=(row,role,row['expected_images'][role])
    receipts=index.get('roles',{});verified=[]
    for name in present:
        path=str(Path(name).resolve());_check(path in expected,'unexpected existing image path at pixel boundary')
        row,role,obj=expected[path];key=row['pair_id']+'|'+role
        _check(row['pair_id'] in assigned and key in receipts,'existing image is unassigned or has no original-role receipt')
        receipt=sources_v1._json(receipts[key])
        _check(receipt.get('schema')=='confirmation-original-role-receipt/2' and receipt.get('status')=='original_bytes_verified'
            and receipt.get('release_sha256')==release_sha and receipt.get('host_id')==host_id and receipt.get('pair_id')==row['pair_id'] and receipt.get('role')==role
            and receipt.get('initial_ticket_sha256')==index['initial_before_fetch_ticket']['sha256']
            and receipt.get('object')==obj and receipt.get('destination')==path,'existing original role/object/release receipt differs')
        _check(Path(path).stat().st_size==obj['bytes'] and sha_file(path)==obj['sha256'],'existing original image bytes differ from release-bound receipt')
        verified.append(path)
    return verified


def verify_release(path,expected_sha256,refs,*,host_id,actual_config,actual_settings,boundary='before_fetch',
                   staging_index=None,pair_id=None,role=None,expected_selection_sha256=REAL_SELECTION_SHA256):
    """Fresh full source/runtime authority before either fetch role or decoder."""
    _check(isinstance(expected_sha256,str) and len(expected_sha256)==64 and all(c in '0123456789abcdef' for c in expected_sha256),'external trusted root release SHA256 required')
    release=sources_v1._json({'path':str(path),'sha256':expected_sha256})
    _check(release.get('schema')==VERSION and release.get('status')=='root_issued' and release.get('guard_identity')==identity(),'root-issued current v6/v4 release required; old or draft release refuses')
    auth=release.get('root_authorization',{})
    _check(isinstance(auth.get('issued_by'),str) and auth['issued_by'].strip() and isinstance(auth.get('issued_utc'),str) and auth['issued_utc'].strip()
        and auth.get('purposes')==PURPOSES and auth.get('before_any_confirmation_fetch_decode') is True and auth.get('training_authorized') is False,'explicit root study-only authorization required')
    _check(boundary in {'before_fetch','before_decode'},'explicit fetch/decode boundary required')
    if boundary=='before_fetch':_check((pair_id is None)==(role is None) and role in {None,'before_jpg','final_jpg'},'fetch needs both exact source and original role, or an initial global ticket')
    else:_check(isinstance(pair_id,str) and role is None,'decode ticket needs its exact selected source')
    validate_settings(actual_settings,True)
    _check(canonical(actual_settings)==canonical(release.get('settings')),'actual v6/v4/tier/native/context settings drifted')
    inspection=inspect_sources(refs,expected_selection_sha256=expected_selection_sha256,source_path_maps=actual_config.get('source_path_maps'))
    _check(release.get('source_snapshot')==inspection['snapshot'] and release.get('source_snapshot_sha256')==digest(inspection['snapshot']),'full200 source/native/scope/denominator differs')
    _check(release.get('completeness_scope')==sources_v1.SCOPE and release.get('issuance_observation',{}).get('image_paths_present_stat_only')==[],'release must retain honest frozen source scope and blank issuance observation')
    _check(host_id in release.get('allowed_hosts',{}),'host is not released')
    assignments=release.get('assignments',{});ids=inspection['snapshot']['ordered_pair_ids']
    _check(len(assignments)==2 and set(assignments)==set(release['allowed_hosts']) and all(len(values)==100 for values in assignments.values()) and sorted(p for values in assignments.values() for p in values)==sorted(ids),'two host assignments must each cover100 and collectively every selected200 source exactly once')
    assigned=assignments[host_id]
    if pair_id is not None:_check(pair_id in assigned,'requested pixel operation is outside host source assignment')
    actual=capture_runtime(actual_config,inspection,actual_settings)
    _check(canonical(actual)==canonical(release['allowed_hosts'][host_id]),'actual fresh host/runtime/search/context/numeric/thread identity drifted')
    actual_sha=digest(actual);existing=_existing_originals(inspection,expected_sha256,host_id,assigned,actual_config,actual_sha,staging_index)
    requested=None
    if boundary=='before_fetch' and pair_id is not None:
        rows=sources_v1._json(refs['selection'])['rows'];row=next(row for row in rows if row['pair_id']==pair_id)
        name='before.jpg' if role=='before_jpg' else 'final.jpg';destination=str(original_path(sources_v1._mapped(row['path'],actual_config['source_path_maps']),name))
        requested={'pair_id':pair_id,'role':role,'object':copy.deepcopy(row['expected_images'][role]),'destination':destination,'existing_verified':destination in existing}
    return {'schema':'confirmation-study-preflight-ticket/2','guard_identity':identity(),'release_sha256':expected_sha256,'source_snapshot_sha256':digest(inspection['snapshot']),
        'host_id':host_id,'assigned_pair_ids':copy.deepcopy(assigned),'full_denominator':200,'settings':copy.deepcopy(actual_settings),
        'actual_runtime_sha256':actual_sha,'executor_identity_sha256':actual['executor_identity_sha256'],'source_registry_sha256':actual['source_registry_sha256'],
        'boundary':boundary,'pair_id':pair_id,'requested_object':requested,'initial_before_fetch':boundary=='before_fetch' and pair_id is None and not existing,
        'existing_original_paths_verified':existing,'root_release_verified':True,'pixels_fetched_or_decoded_by_guard':False,
        'caller_obligations':'exact assigned sources/objects only; retain every pending fate; all-native/original-byte verification immediately before decoder; no training admission'}
