"""Compatibility against retained scalar execution, not target approximations."""
import copy
import unittest
from unittest.mock import patch
import torch
from . import QueryKey, PrefixDecision, frozen_reference
from .test_core import model, memory


def literal(decoder, queries, stage):
    return torch.stack([decoder._query(q,stage) for q in queries]) if queries else decoder.query_head.weight.new_empty((0,decoder.config.width))


class QueryBatchingTests(unittest.TestCase):
    def test_exact_scalar_oracle_at_every_stage_and_actual_index_boundary(self):
        decoder=model()
        for dtype in (torch.float64,torch.float32,torch.bfloat16):
            decoder.to(dtype)
            for stage,head,path in [('S','kind',()),('T1','kind',(15,)),('T2','kind',(0,15)),
                    ('T3','kind',(15,0,15)),('T4','leaf',(15,15,15,15)),('G','geometry',(1,2,3,4)),('V','amount',())]:
                queries=tuple(QueryKey(head,'mask',i%16,tree_path=path,record_index=i*17%1024,component_index=i%4) for i in range(21))
                queries+= (QueryKey(head,'exposure',-1,tree_path=path,record_index=1023,component_index=3),)
                actual=decoder._queries(queries,stage);expected=literal(decoder,queries,stage)
                self.assertTrue(torch.equal(actual.view(torch.uint8),expected.view(torch.uint8)),(stage,dtype))

    def test_maximum_observed_G_query_assembly_preserves_order_and_addresses(self):
        decoder=model()
        queries=tuple(QueryKey('geometry','mask',i%16,tree_path=tuple((i+j)%16 for j in range(i%5)),
            record_index=i%1024,component_index=i%4) for i in range(2076))
        self.assertTrue(torch.equal(decoder._queries(queries,'G'),literal(decoder,queries,'G')))
        order=tuple(reversed(queries));self.assertTrue(torch.equal(decoder._queries(order,'G'),literal(decoder,order,'G')))

    def test_empty_assembly_has_no_embedding_call_or_scalar_fallback(self):
        decoder=model();calls=[];hooks=[m.register_forward_hook(lambda *unused:calls.append(1)) for m in decoder.modules() if isinstance(m,torch.nn.Embedding)]
        try:
            with patch.object(decoder,'_query',side_effect=AssertionError('unexpected scalar route')):
                actual=decoder._queries((),'G')
        finally:
            for hook in hooks:hook.remove()
        self.assertEqual(tuple(actual.shape),(0,16));self.assertEqual(calls,[])

    def test_every_query_is_prevalidated_before_embedding_allocation(self):
        decoder=model();valid=QueryKey('geometry','mask',0);calls=[]
        hook=decoder.query_head.register_forward_hook(lambda *unused:calls.append(1))
        try:
            for bad in (QueryKey('geometry','mask',16),QueryKey('geometry','mask',0,record_index=1024),
                    QueryKey('geometry','mask',0,tree_path=(0,)*5),QueryKey('presence','mask',0),object()):
                with self.assertRaises(ValueError):decoder._queries((valid,bad),'G')
        finally:hook.remove()
        self.assertEqual(calls,[])

    def test_embedding_kernel_invocations_bounded_by_features_and_active_depth(self):
        decoder=model();counts={};hooks=[]
        for name,module in decoder.named_modules():
            if isinstance(module,torch.nn.Embedding):
                def count(*unused,name=name):counts[name]=counts.get(name,0)+1
                hooks.append(module.register_forward_hook(count))
        queries=tuple(QueryKey('geometry','mask',i%16,tree_path=(i%16,)*4,record_index=i%1024) for i in range(257))
        try:decoder._queries(queries,'G')
        finally:
            for hook in hooks:hook.remove()
        self.assertEqual(sum(counts.values()),11);self.assertTrue(all(v==1 for v in counts.values()))
        QueryBatchingTests.kernel_report={'queries':257,'batched_embedding_calls':sum(counts.values()),'literal_embedding_calls':257*11,
            'forward_feature_equality':'bitwise on tested CPU dtypes and literal query inputs','GPU_speed_or_backbone_claim':False}

    def test_repeated_embedding_gradients_match_literal_FP64_oracle(self):
        batched=model();scalar=copy.deepcopy(batched)
        queries=tuple(QueryKey('geometry','mask',i%16,tree_path=tuple((i+j)%16 for j in range(i%5)),record_index=i%13,component_index=i%4) for i in range(83))
        weights=torch.arange(83*16,dtype=torch.float64).reshape(83,16)/128
        a=(batched._queries(queries,'G')*weights).sum();b=(literal(scalar,queries,'G')*weights).sum()
        a.backward();b.backward()
        for (n,p),(n2,q) in zip(batched.named_parameters(),scalar.named_parameters()):
            self.assertEqual(n,n2);self.assertEqual(p.grad is None,q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=1e-12)

    def test_full_ragged_forward_and_derivative_match_literal_execution(self):
        batch=model().eval();old=copy.deepcopy(batch)
        queries=((QueryKey('geometry','mask',0,tree_path=(0,),record_index=0),),(),tuple(QueryKey('geometry','mask',15,tree_path=(2,3,4,5),record_index=i) for i in range(7)))
        banks=(memory(b=3,grad=True),memory(b=3,grad=True));prefix=PrefixDecision('S',QueryKey('kind','mask',0),'linear');prefixes=((prefix,),(),(prefix,))
        flag=torch.backends.mha.get_fastpath_enabled();torch.backends.mha.set_fastpath_enabled(False)
        try:
            actual=batch('G',queries,banks[0],prefixes=prefixes)
            with patch.object(old,'_queries',side_effect=lambda q,s:literal(old,q,s)):
                expected=old('G',queries,banks[1],prefixes=prefixes)
        finally:torch.backends.mha.set_fastpath_enabled(flag)
        for row1,row2 in zip(actual,expected):
            self.assertEqual(len(row1),len(row2))
            for a,b in zip(row1,row2):self.assertTrue(torch.equal(a,b))
        sum(t.sum() for row in actual for t in row).backward();sum(t.sum() for row in expected for t in row).backward()
        for p,q in zip(batch.parameters(),old.parameters()):
            self.assertEqual(p.grad is None,q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=1e-12,atol=1e-12)
        for a,b in zip(banks[0].hidden_states,banks[1].hidden_states):
            self.assertEqual(a.grad is None,b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-12,atol=1e-12)

    def test_reference_stays_separate_frozen_and_bitwise_matches_actor_same_route(self):
        actor=model().eval();reference=frozen_reference(actor)
        queries=(tuple(QueryKey('geometry','mask',0,tree_path=(0,1),record_index=i) for i in range(13)),)
        flag=torch.backends.mha.get_fastpath_enabled();torch.backends.mha.set_fastpath_enabled(False)
        try:
            a=actor('G',queries,memory(),prefixes=((),))[0]
            with torch.no_grad():b=reference('G',queries,memory(role='reference'),prefixes=((),))[0]
        finally:torch.backends.mha.set_fastpath_enabled(flag)
        for x,y in zip(a,b):self.assertTrue(torch.equal(x,y));self.assertFalse(y.requires_grad)
        self.assertFalse(any(p.requires_grad for p in reference.parameters()))
