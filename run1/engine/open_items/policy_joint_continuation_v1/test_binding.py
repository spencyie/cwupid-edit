"""Zero-neural regression checks for immutable module-completion authority."""
import unittest
from unittest.mock import patch
from . import continuation as c
from . import terminal as t


class BindingTests(unittest.TestCase):
    def test_dual_guardian_and_public_class_replacement_cannot_self_certify(self):
        calls = []
        def bad(*args,**kwargs): calls.append('invoked')
        class Fake: _verify = bad
        with patch.multiple(c,JointAttempt=Fake,module_verify=bad,_MODULE_VERIFY=bad):
            with self.assertRaises(ValueError): t._core_binding()
        self.assertEqual(calls,[]); self.assertIs(t._core_binding()[1],c.JointAttempt)

    def test_late_repeat_supplied_or_unbound_registration_preserves_anchor(self):
        anchor = t._core_binding()
        collection_anchor = t._collection_binding()
        with self.assertRaises(ValueError): t._bind_from_finished_core()
        with self.assertRaises(TypeError): t._bind_from_finished_core(c.JointAttempt)
        fresh_pin,fresh_read,fresh_collection_read = t._make_core_binding()
        with self.assertRaises(ValueError): fresh_pin()
        with self.assertRaises(ValueError): fresh_read()
        with self.assertRaises(ValueError): fresh_collection_read()
        self.assertIs(t._core_binding(),anchor)
        self.assertIs(t._collection_binding(),collection_anchor)

    def test_factory_or_reader_replacement_holds_before_bad_callbacks(self):
        calls = []
        def bad(*args,**kwargs): calls.append('invoked')
        anchor = t._core_binding()
        with patch.object(c,'_closed_engine_binding',bad):
            with self.assertRaises(ValueError): t._core_binding()
        with patch.object(t,'_core_binding',bad):
            with self.assertRaises(ValueError): t.function_binding()
        self.assertEqual(calls,[]); self.assertIs(t._core_binding(),anchor)

    def test_owner_functions_and_constructor_replacement_hold_without_invocation(self):
        calls = []
        def bad(*args,**kwargs): calls.append('invoked')
        for obj,name in ((c.JointAttempt,'_verify'),(c,'_terminal_result_state'),(c,'module_verify')):
            with self.subTest(name=name),patch.object(obj,name,bad):
                with self.assertRaises(ValueError): t._core_binding()
        with patch.object(t.TerminalSlot,'__new__',staticmethod(bad)):
            with self.assertRaises(ValueError): t.function_binding()
        self.assertEqual(calls,[]); t.function_binding(); c.module_verify()
