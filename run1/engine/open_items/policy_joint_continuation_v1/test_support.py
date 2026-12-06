"""Synthetic metadata/tiny random CPU fixtures; no authentic observations or labels."""
import copy
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import torch
from action_units_v2 import digest
from policy_decoder_v1 import MemoryBank, SharedDecoder
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_decoder_v1 import test_raster as fixtures
from policy_original_batch_plan_v1 import index_manifest, plan_first_pass
from policy_original_row_cache_v1 import CacheLimits, build_row_cache, open_row_cache
from policy_joint_batch_prepare_v1 import PreparationLimits, ExpectedObservation, load_cached_physical_batch
from policy_render_meter_v1 import metered_renderer
from . import continuation as c
from . import terminal as t
import policy_joint_editor_v1.controller as engine


class JointFixture:
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1); fixtures.RasterTests.setUpClass()
        cls.schema = json.loads((Path(os.environ['CONTINUATION_TEST_INPUTS'])/'v9_tool_contract.json').read_bytes())['model_tool']['input_schema']
        cls.source = fixtures.RasterTests.source
        cls._meter_path = Path(os.environ['CONTINUATION_TEST_EVIDENCE'])/(cls.__name__+'_MATH_RENDERS.sqlite')
        cls.renderer, cls.meter = metered_renderer(cls._meter_path, fixtures.RasterTests.renderer.F,
            run_id='closed-continuation-tests', max_calls=1, deadline_unix=int(time.time())+180, create=True, look_catalog={})

    @classmethod
    def tearDownClass(cls):
        snapshot = cls.meter.snapshot()
        assert snapshot['used_calls'] == 0, snapshot
        cls.meter.close()
        cls._meter_path.with_suffix('.READBACK.json').write_text(json.dumps(snapshot,indent=2)+'\n')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.leases = []; self.owners = []
        self.addCleanup(lambda: [lease.abort() for lease in self.leases])
        self.addCleanup(lambda: [owner.close() for owner in self.owners])
        self.limits = PreparationLimits(max_manifest_bytes=2**22, max_scan_bytes=2**24, max_row_bytes=2**20,
            max_batch_records=8, max_batch_json_bytes=2**24, max_program_calls=256, max_groups=7,
            max_queries_per_record=10000, max_total_queries=20000, max_prefix_events=20000,
            max_prefix_json_bytes=2**24, max_input_tensor_bytes=2**24, max_packed_tensor_bytes=2**24,
            max_output_tensor_bytes=2**26, max_decoder_tensor_bytes=2**24, deadline_unix=int(time.time())+175)
        self.pending = c.ContinuationLimits(max_pending_count=1, max_pending_payload_bytes=2**24,
            max_queries=100000, max_prefix_events=100000, max_prefix_payload_bytes=2**24,
            max_output_tensor_bytes=2**26, max_retained_raw_tensor_bytes=2**27, max_memory_tensor_bytes=2**24,
            max_source_bytes=2**24, max_schema_bytes=2**24, max_teacher_bytes=2**24,
            max_terminal_payload_bytes=2**24, max_terminal_tensor_bytes=2**24,
            max_payload_nodes=1000000, max_payload_depth=128, max_fingerprint_bytes=2**24,
            deadline_unix=int(time.time())+175)

    def batch(self, *, banks=None, role='editor', overrides=None, n=2, rows=None):
        path = Path(self.temp.name)/('synthetic'+str(len(self.leases))+'.jsonl.gz')
        from policy_joint_batch_prepare_v1.test_prepare import BatchPreparationTests
        rows = [BatchPreparationTests.row(self, i) for i in range(n)] if rows is None else copy.deepcopy(rows)
        n = len(rows)
        for row in rows: row['synthetic_fixture'] = True
        with gzip.open(path, 'wt') as stream:
            for row in rows: stream.write(json.dumps(row)+'\n')
        index = index_manifest(path, hashlib.sha256(path.read_bytes()).hexdigest(), max_compressed_bytes=2**22,
            max_expanded_bytes=2**24, max_row_bytes=2**20, max_records=16)
        plan = plan_first_pass(index, seed='closed-continuation-fixture', physical_batch=n, accumulated_batch=n)
        limits = CacheLimits(max_compressed_bytes=2**22, max_expanded_bytes=2**24, max_row_bytes=2**20,
            max_records=16, max_index_bytes=2**20, max_metadata_bytes=2**20, max_cache_bytes=2**24,
            max_record_metadata_bytes=2**20, sqlite_cache_bytes=2**16, max_batch_records=8,
            max_batch_bytes=2**20, max_requests=100, max_total_read_bytes=2**20, max_full_scan_bytes=2**25,
            deadline_unix=int(time.time())+175)
        directory = Path(self.temp.name)/('cache'+str(len(self.leases)))
        build_row_cache(index, directory, limits=limits); lease = open_row_cache(directory, plan, limits=limits)
        self.leases.append(lease); source = lease.next_batch().pack_source()
        if banks is None:
            banks = []
            for i in range(n):
                with torch.random.fork_rng():
                    torch.manual_seed(901+i)
                    states = tuple(torch.randn((1,3+2*i,12), dtype=torch.float64, requires_grad=role=='editor') for _ in range(3))
                banks.append(MemoryBank(states, torch.ones(states[0].shape[:2],dtype=torch.bool), role=role,
                    component_sha256=digest(['synthetic component',role]), context_sha256=digest(['synthetic context',i]),
                    source_sha256=fixtures.RasterTests.source_sha))
            banks = tuple(banks)
        expected = tuple(ExpectedObservation(r.pair_id,r.row_sha256,r.program_sha256,r.source_record_sha256,
            bank.source_sha256[0],bank.context_sha256,bank.component_sha256,bank.role,
            digest(['SYNTHETIC UNAUTHENTICATED upstream observation',i,role])) for i,(r,bank) in enumerate(zip(source._records,banks)))
        if overrides: expected = tuple(replace(e,**overrides.get(i,{})) for i,e in enumerate(expected))
        return load_cached_physical_batch(source,expected,limits=self.limits), banks, lease

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(701)
            model = SharedDecoder(engine.joint_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,
                layers=1,attention_heads=4,feedforward_width=32)).double().eval()
        choices = {op+'_presence':False for op in engine.OPERATIONS}
        choices.update(mask_count=16,node_kind='brush',fields_brush=(),count_brush=1024)
        with torch.no_grad():
            for name,value in choices.items():
                index = model._heads[name]; head = model.config.heads[index]
                model.output_heads[index].weight.zero_(); model.output_heads[index].bias.fill_(-80.)
                if head.kind == 'presence': model.output_heads[index].bias.fill_(80. if value else -80.)
                else: model.output_heads[index].bias[head.values.index(value)] = 80.
        return model

    def owner(self,batch,banks,model,i,*,mode='generated',limits=None,replay=None):
        record = batch._records[i]
        options = dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
            **engine.resource_bounds(self.schema),max_fingerprint_bytes=2**24)
        if replay is not None: options['replay'] = copy.deepcopy({key:replay[key] for key in ('trace','storage_integrity','backbone_component_sha256')})
        elif mode == 'generated': options['generator'] = torch.Generator().manual_seed(21+i)
        else: options['teacher_calls'] = batch.rows[i]['original_program']['calls']
        result = c.JointAttempt(record.pair_id,record.program_sha256,model,banks[i],self.renderer,
            self.source.copy(),copy.deepcopy(self.schema),limits=limits or self.pending,**options)
        self.owners.append(result); return result

    def pair(self, *, both_stop=False):
        batch,banks,lease = self.batch(); model = self.model()
        owners = (self.owner(batch,banks,model,0),self.owner(batch,banks,model,1,mode='generated' if both_stop else 'teacher'))
        return batch,banks,lease,model,owners

    def after_s(self,batch,owners):
        ready = tuple(owner.advance() for owner in owners)
        output = c.execute_lanes(batch,ready,limits=self.limits)
        self.assertEqual(output[0]._receipt['decoder_calls'],1)
        return tuple(owner.advance(delivery) for owner,delivery in zip(owners,output))

    def forward_count(self,fn):
        count = 0; code = SharedDecoder.forward.__code__; monitor = sys.monitoring
        tool = next(i for i in range(6) if monitor.get_tool(i) is None)
        monitor.use_tool_id(tool,'actual-decoder-count')
        def observe(target,offset):
            nonlocal count
            if target is not code: raise AssertionError('exact observed decoder code required')
            count += 1
        monitor.register_callback(tool,monitor.events.PY_START,observe)
        monitor.set_local_events(tool,code,monitor.events.PY_START)
        try: return fn(),count
        finally:
            monitor.set_local_events(tool,code,monitor.events.NO_EVENTS)
            monitor.register_callback(tool,monitor.events.PY_START,None); monitor.free_tool_id(tool)

    def contention(self,fn,loser,*,code=None,nth=1):
        entered = threading.Event(); release = threading.Event(); output = []; errors = []; hits = 0
        code = SharedDecoder.forward.__code__ if code is None else code
        monitor = sys.monitoring; tool = next(i for i in range(6) if monitor.get_tool(i) is None)
        monitor.use_tool_id(tool,'actual-publication-barrier')
        def observe(target,offset):
            nonlocal hits
            if target is not code: raise AssertionError('exact observed publication/decoder code required')
            hits += 1
            if hits == nth:
                entered.set()
                if not release.wait(20): raise RuntimeError('bounded contender barrier expired')
        monitor.register_callback(tool,monitor.events.PY_START,observe)
        monitor.set_local_events(tool,code,monitor.events.PY_START)
        def worker():
            try: output.append(fn())
            except BaseException as exc: errors.append(exc)
        thread = threading.Thread(target=worker); thread.start()
        try:
            self.assertTrue(entered.wait(20),'winner must enter the exact registered publication/forward barrier')
            loser()
        finally:
            release.set(); thread.join(30)
            monitor.set_local_events(tool,code,monitor.events.NO_EVENTS)
            monitor.register_callback(tool,monitor.events.PY_START,None); monitor.free_tool_id(tool)
        self.assertFalse(thread.is_alive()); self.assertFalse(errors,errors)
        return output[0]
