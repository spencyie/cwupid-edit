import copy,math
import unittest
from action_units_v2 import canonical,digest
from . import encode_state,decode_state,CodecHeld


class CodecTests(unittest.TestCase):
    def options(self,**kwargs):return dict(max_input_bytes=2**20,max_nodes=10000,max_depth=64,**kwargs)
    def encode(self,state,**kwargs):return encode_state(state,**self.options(**kwargs))
    def decode(self,packet,**kwargs):return decode_state(packet,**self.options(**kwargs),max_encoded_bytes=2**21)
    def signed_state(self):
        spec={'kind':'brush','dabs':[{'point':[i/32.,-0.0],'radius':.1,'erase':False} for i in range(32)]}
        return {'applied':{'calls':[{'op':'mask','params':{'name':'global','spec':spec}}]},'readback':{'global':{'spec':copy.deepcopy(spec),'native':True}},
            'unicode':'繁體🧪é','numbers':[0,0.,-0.,False,True,None,1,1.0]}
    def resign(self,p):
        p['packet_sha256']=digest({k:v for k,v in p.items() if k!='packet_sha256'});return p
    def test_repeated_native_structure_is_lossless_for_types_signed_zero_and_omissions(self):
        state=self.signed_state();before=canonical(state);packet=self.encode(state);restored=self.decode(packet)
        self.assertEqual(canonical(restored),before);self.assertEqual(canonical(state),before);self.assertGreater(len(packet['definitions']),0)
        self.assertEqual([type(x) for x in restored['numbers']],[int,float,float,bool,bool,type(None),int,float]);self.assertEqual(restored['numbers'][2].hex(),(-0.).hex())
        CodecTests.roundtrip_report={'source_canonical_bytes':len(before),'encoded_bytes':len(canonical(packet)),
            'definitions':len(packet['definitions']),'canonical_roundtrip':True,'types_and_signed_zero_preserved':True,'production_context_activated':False}
    def test_marker_shaped_original_dictionaries_and_nested_escapes_are_literal(self):
        state=[{'$state_ref':0},{'$state_literal':[['a',3]]},{'$state_literal':{'$state_ref':2}},
            {'$state_ref':{'$state_literal':3}},{'$state_ref':0},{'both':{'$state_ref':2,'$state_literal':7}}]
        packet=self.encode(state,min_reference_bytes=1);self.assertEqual(canonical(self.decode(packet)),canonical(state))
    def test_reference_expansion_does_not_alias_mutable_subtrees(self):
        state=self.signed_state();result=self.decode(self.encode(state));result['readback']['global']['spec']['dabs'][0]['radius']=.5
        self.assertEqual(result['applied']['calls'][0]['params']['spec']['dabs'][0]['radius'],.1)
    def test_dictionary_insertion_order_is_canonical_and_array_order_is_preserved(self):
        a=self.signed_state();b={k:a[k] for k in reversed(a)}
        self.assertEqual(digest(self.encode(a)),digest(self.encode(b)))
        c=copy.deepcopy(a);c['numbers'].reverse();self.assertNotEqual(digest(self.encode(c)),digest(self.encode(a)))
    def test_nonrepeated_state_can_grow_without_false_savings_or_provider_activation(self):
        state={'a':1};packet=self.encode(state);self.assertEqual(packet['definitions'],[]);self.assertGreater(len(canonical(packet)),len(canonical(state)))
        self.assertIs(packet['production_context_activated'],False);self.assertEqual(self.decode(packet),state)
    def test_packet_integrity_and_code_identity_tampering_hold(self):
        for key,value in [('original_bytes',3),('production_context_activated',True),('encoder_code_sha256',{})]:
            packet=self.encode(self.signed_state());packet[key]=value
            with self.assertRaises(CodecHeld):self.decode(packet)
            self.resign(packet)
            with self.assertRaises(CodecHeld):self.decode(packet)
    def test_forward_and_self_reference_tables_hold_even_with_recomputed_packet_hash(self):
        for index in (0,1,99,True,-1):
            packet=self.encode(self.signed_state());packet['definitions']=[{'$state_ref':index}];packet['root']={'$state_ref':0};self.resign(packet)
            with self.assertRaises(CodecHeld):self.decode(packet)
    def test_exponential_and_deep_expansion_are_stopped_by_original_bounds(self):
        packet=self.encode(self.signed_state());packet['definitions']=[['x']]+[[{'$state_ref':i-1},{'$state_ref':i-1}] for i in range(1,20)];packet['root']={'$state_ref':19};self.resign(packet)
        with self.assertRaises(CodecHeld):self.decode(packet)
        packet=self.encode(self.signed_state());packet['definitions']=[['x']]+[[{'$state_ref':i-1}] for i in range(1,90)];packet['root']={'$state_ref':89};self.resign(packet)
        with self.assertRaises(CodecHeld):self.decode(packet)
    def test_literal_escape_duplicates_and_unused_definitions_reject(self):
        for root in ({'$state_literal':[['a',1],['a',2]]},{'$state_literal':'not pairs'}):
            packet=self.encode({'a':1});packet['root']=root;self.resign(packet)
            with self.assertRaises(CodecHeld):self.decode(packet)
        packet=self.encode({'a':1});packet['definitions']=[{'unused':3}];self.resign(packet)
        with self.assertRaises(CodecHeld):self.decode(packet)
    def test_complete_original_and_transport_bounds_refuse_without_truncation(self):
        state=self.signed_state()
        for options in [dict(max_input_bytes=10,max_nodes=10000,max_depth=64),dict(max_input_bytes=2**20,max_nodes=2,max_depth=64),dict(max_input_bytes=2**20,max_nodes=10000,max_depth=2)]:
            with self.assertRaises(CodecHeld):encode_state(state,**options)
        packet=self.encode(state)
        with self.assertRaises(CodecHeld):decode_state(packet,**self.options(),max_encoded_bytes=10)
        with self.assertRaises(CodecHeld):decode_state(packet,max_input_bytes=2**19,max_nodes=10000,max_depth=64,max_encoded_bytes=2**21)
    def test_nonJSON_nonfinite_and_bad_key_types_hold(self):
        for state in ({1:'bad key'},(1,2),{'x':math.nan},{'x':math.inf},{'x':set()},b'bad'):
            with self.assertRaises(CodecHeld):self.encode(state)
    def test_one_definition_can_be_used_at_many_positions_without_losing_order(self):
        a={'label':'same'*40,'value':[-0.0,1,1.0]};state=[a,{'x':2},a,a,{'x':3}];packet=self.encode(state)
        self.assertEqual(len(packet['definitions']),1);self.assertEqual(canonical(self.decode(packet)),canonical(state))

    def test_deep_marker_literals_roundtrip_within_declared_original_depth(self):
        value={'number':-0.0}
        for i in range(16):value={'$state_literal':value} if i%2 else {'$state_ref':value}
        packet=self.encode(value,min_reference_bytes=1);self.assertEqual(canonical(self.decode(packet)),canonical(value))
