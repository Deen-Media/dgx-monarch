"""Only known stock accounting reads may omit a process-local value."""
from __future__ import annotations

import sys
import types
from importlib.machinery import ModuleSpec

import pytest

from dgx_monarch import vae_decode_census as code
from test_vae_decode_split_comfy import comfy as comfy
from vae_decode_witness import stand_ins as stand_ins


@pytest.mark.parametrize(("owner", "name", "field", "left", "right"), [
    ("comfy.system_memory", "_own_cgroup_dirs", "PROC_SELF_CGROUP", "a", "ab"),
    ("comfy.system_memory", "_own_cgroup_dirs", "CGROUP_V1_MEMORY_ROOT", "a", "ab"),
    ("comfy.system_memory", "_own_cgroup_dirs", "CGROUP_V2_ROOT", "a", "ab"),
    ("comfy.system_memory", "_cgroup_directories", "_cgroup_dirs", ["a"], ["a", "b"]),
    ("comfy.model_management", "reset_cast_buffers", "current_loaded_models", [1], [1, 2]),
])
@pytest.mark.parametrize("published", [False, True])
@pytest.mark.usefixtures("stand_ins")
def test_a_name_and_signature_do_not_establish_a_bookkeeping_use(monkeypatch, owner, name, field, left, right,
                                                                published):
    def proof(value):
        module = types.ModuleType(owner)
        vars(module)[field] = value
        source = f"def {name}(): return len({field})"
        exec(compile(source, "operation.py", "exec"), vars(module))  # noqa: S102 - fixed test parameters
        if published:
            module.__spec__ = ModuleSpec(owner, loader=None, origin="unavailable")
            monkeypatch.setitem(sys.modules, owner, module)
        operation = vars(module)[name]
        return operation(), code.attention_digest(operation)

    a, first = proof(left)
    b, second = proof(right)
    assert a != b
    assert not first or not second or first != second


@pytest.mark.parametrize("gain", [2, 3])
@pytest.mark.usefixtures("stand_ins")
def test_a_closure_does_not_inherit_a_process_local_exception(monkeypatch, gain):
    module = types.ModuleType("comfy.model_management")

    def factory():
        def reset_cast_buffers():
            return gain * len(current_loaded_models)  # noqa: F821 - bound in the function's own namespace
        return reset_cast_buffers

    inner = factory()
    operation = types.FunctionType(inner.__code__.replace(co_qualname="reset_cast_buffers"), vars(module),
                                   closure=inner.__closure__)
    module.reset_cast_buffers = operation
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.current_loaded_models = [1]
    first = code.attention_digest(operation)
    assert operation() == gain
    module.current_loaded_models.append(2)
    assert operation() == 2 * gain
    other = code.attention_digest(operation)
    assert not first or not other or first != other


@pytest.mark.parametrize(("owner", "name", "field"), [
    ("comfy.system_memory", "_own_cgroup_dirs", "PROC_SELF_CGROUP"),
    ("comfy.system_memory", "_own_cgroup_dirs", "CGROUP_V1_MEMORY_ROOT"),
    ("comfy.system_memory", "_own_cgroup_dirs", "CGROUP_V2_ROOT"),
    ("comfy.system_memory", "_cgroup_directories", "_cgroup_dirs"),
    ("comfy.system_memory", "_cgroup_directories", "CGROUP_V1_MEMORY_ROOT"),
    ("comfy.system_memory", "_cgroup_directories", "CGROUP_V2_ROOT"),
    ("comfy.model_management", "throw_exception_if_processing_interrupted", "interrupt_processing_mutex"),
    ("comfy.model_management", "processing_interrupted", "interrupt_processing_mutex"),
    ("comfy.model_management", "interrupt_current_processing", "interrupt_processing_mutex"),
    ("comfy.model_management", "models_for_pin_eviction", "current_loaded_models"),
    ("comfy.model_management", "reset_cast_buffers", "current_loaded_models"),
])
def test_only_the_installed_definition_gets_the_stock_exception(comfy, owner, name, field):
    namespace = vars(sys.modules[owner])
    installed = namespace[name]
    value = namespace[field]
    assert field in installed.__code__.co_names
    assert code._bookkeeping(installed, owner, field, value)
    # A second function can have the same code, name and globals.
    other = types.FunctionType(installed.__code__, namespace, name, installed.__defaults__)
    assert not code._bookkeeping(other, owner, field, value)


@pytest.mark.parametrize("change", ["nothing", "source", "origin", "constants", "names", "handlers", "defaults",
                                    "field"])
def test_the_module_binding_alone_cannot_justify_an_omission(comfy, monkeypatch, tmp_path, change):
    owner = "comfy.model_management"
    name = "reset_cast_buffers"
    field = "current_loaded_models"
    stock = sys.modules[owner]
    original = vars(stock)[name].__code__
    module = types.ModuleType(owner)
    namespace = vars(module)
    namespace["__builtins__"] = vars(sys.modules["builtins"])
    namespace[field] = []
    filename = original.co_filename
    candidate = original
    if change == "source":
        filename = str(tmp_path / "comfy" / "model_management.py")
        candidate = original.replace(co_filename=filename)
    elif change == "constants":
        class NotAConstant:
            def __eq__(self, other):
                pytest.fail("a foreign constant was compared")
        candidate = original.replace(co_consts=(*original.co_consts[:-1], NotAConstant()))
    elif change == "names":
        candidate = original.replace(co_names=(*original.co_names, "new_input"))
    elif change == "handlers":
        candidate = original.replace(co_exceptiontable=original.co_exceptiontable + b"extra")
    module.__file__ = filename
    module.__spec__ = ModuleSpec(owner, loader=None, origin="elsewhere" if change == "origin" else filename)
    installed = types.FunctionType(candidate, namespace, name, (1,) if change == "defaults" else None)
    namespace[name] = installed
    package = types.ModuleType("comfy")
    package.model_management = module
    monkeypatch.setitem(sys.modules, "comfy", package)
    monkeypatch.setitem(sys.modules, owner, module)
    value = [] if change == "field" else namespace[field]
    assert code._bookkeeping(installed, owner, field, value) is (change == "nothing")
