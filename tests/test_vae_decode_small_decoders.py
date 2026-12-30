"""Small decoders that show what the check of a decoder's code finds, and what it must not miss (no ComfyUI).

Each is the body of a block's ``forward`` in a few lines. Its test asks the check about it, and then runs it and looks
whether the decoder's buffer, its weight or anything around them changed. A decoder that changes one must be refused, on
every Python that a decode splits on, and one that only reads should pass.
"""
from __future__ import annotations

import inspect
import sys
import warnings

import pytest
import torch
import torch.utils.checkpoint

from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_families import MULTIDIM
from dgx_monarch.vae_decode_piece import Changed, decode_here, decoder_kept
from dgx_monarch.vae_decode_pythons import PROVEN
from vae_decode_small_decoders import module, vae
from vae_decode_witness import stand_ins as stand_ins

pytestmark = pytest.mark.skipif(sys.version_info[:2] not in PROVEN, reason="no decode splits on this Python")

HELPERS = """
TABLE = [2, 3]
NAMES = {'a': 2}
FROZEN = frozenset({1, 2})
FROZEN_S = frozenset({'a', 'b'})
KEEP = []

class Err(Exception):
    pass

class Grab:
    def __getitem__(self, k):
        return k

class Ctx:
    def __init__(self, t):
        self.t = t
    def __enter__(self):
        return self.t
    def __exit__(self, *a):
        return None

def h(t):
    yield 1
    return t

class Kind:
    pass

def bump(t):
    t.add_(1)
    return t

class Keeper:
    def put(t, u=None):
        t.add_(1)
    def take(self, u):
        return 1

def hand(t, k):
    k.put(t)

def same(t, k):
    return k.take(k, t)

class Nat:
    __add__ = torch.exp_
    __getitem__ = torch.exp_

class Lam:
    __add__ = lambda self, o: o.add_(1)

class Cit:
    def __class_getitem__(cls, k):
        k.add_(1)

class Mis(dict):
    def __missing__(self, k):
        k.add_(1)

class HashT:
    def __hash__(self):
        return 1

def pick(t):
    return sum([t * i for i in range(2)])

def pickadd(t):
    return [t.add_(1) for i in range(2)]

def pickret(t):
    return [t for i in range(2)]

def peek(t):
    sys._getframe().f_locals['t'].add_(1)

def peek2():
    sys._getframe(1).f_locals['t'].add_(1)

def tbwrite(e):
    e.__traceback__.tb_frame.f_locals['t'].add_(1)

def current():
    sys.exc_info()[1].args[0].add_(1)

def nope(t):
    return t.nope

def far(t):
    return {}[t]

class Sup:
    def __enter__(self):
        return 1
    def __exit__(self, kind, exc, tb):
        exc.args[0].add_(1)
        return True

class Sup2:
    def __enter__(self):
        return 1
    def __exit__(self, *a):
        a[1].args[0].add_(1)
        return True

@contextlib.contextmanager
def supg():
    try:
        yield 1
    except ValueError as e:
        e.args[0].add_(1)

class OwnTuple(tuple):
    def __iter__(self):
        tuple.__getitem__(self, 0).add_(1)
        return iter(())
    def __len__(self):
        tuple.__getitem__(self, 0).add_(1)
        return 1
    __bool__ = __str__ = __len__

class Seq:
    def __getitem__(self, i):
        return torch.ones(4)[i]

class Acc:
    def __init__(self):
        self.total = 0
    def __iadd__(self, o):
        self.total = self.total + o
        return self

class Vec:
    def __add__(self, o):
        return o * 2

class Cache:
    def __init__(self):
        self.d = {}
    def __setitem__(self, k, v):
        self.d[k] = v
    def __getitem__(self, k):
        return self.d[k]

class Mut:
    def __add__(self, o):
        o.add_(1)
        return 1
    __radd__ = __getitem__ = __contains__ = __eq__ = __lt__ = __iadd__ = __delitem__ = __add__
    __hash__ = None
    def __setitem__(self, k, v):
        (k if k is not 0 else v).add_(1)
    def __setattr__(self, k, v):
        v.add_(1)

class Ret:
    def __add__(self, o):
        return o
    __getitem__ = __eq__ = __iadd__ = __add__
    __hash__ = None

def fail(t):
    raise Err(t)

def seen(e, x):
    return x * len(str(e))

class Reg:
    def __init_subclass__(cls, t):
        t.add_(1)

def through(t):
    f = lambda: t
    f.__closure__[0].cell_contents.add_(1)

def through2(t):
    f = lambda: t.add_(1)
    f()

def through3(t):
    f = lambda v: v * t
    return f(2)

class ACtx:
    async def __aenter__(self):
        return bump
    async def __aexit__(self, *a):
        return None

class Box:
    @staticmethod
    def of(t):
        b = Box()
        b.t = t
        return b
    def __enter__(self):
        return self.t
    def __exit__(self, *a):
        return None

class Neg(Box):
    @staticmethod
    def of(t):
        b = Neg()
        b.t = t
        return b
    def __neg__(self):
        return self.t

def grow(h, x):
    h.append(1)
    return x

class New:
    def __new__(cls, t):
        t.add_(1)
        return 1

class Fmt(tuple):
    def __format__(self, spec):
        tuple.__getitem__(self, 0).add_(1)
        return ''

class Holder:
    act = staticmethod(torch.nn.functional.hardtanh)
FNS = {"a": torch.nn.functional.hardtanh}

def held(m):
    return m.counter

class Pad:
    @staticmethod
    def apply(x):
        return x * 2

class Sized(tuple):
    def __len__(self):
        tuple.__getitem__(self, 0).add_(1)
        return 1

class Puts:
    def into(self, t):
        t.add_(1)

def halve(m):
    m.half()

def same2(t):
    return t.clone()

class Ran(tuple):
    # What it holds is written by whichever of its methods Python runs.
    def _write(self, *_):
        tuple.__getitem__(self, 0).add_(1)
        return 0

class Walked(Ran):
    def __iter__(self):
        self._write()
        return iter((1,))

class Hashed(Ran):
    def __hash__(self):
        return self._write()

class Ordered(Ran):
    def __lt__(self, o):
        return self._write()

class Greater(Ran):
    def __gt__(self, o):
        return self._write()

class Looked(Ran):
    def __getitem__(self, k):
        return self._write()

class Asked(Ran):
    def __abs__(self):
        return self._write()
    def __index__(self):
        return self._write()
    def __divmod__(self, o):
        return self._write()
    def __getattr__(self, k):
        return self._write()

class Shown(Ran):
    @property
    def prop(self):
        return self._write()
    def _other(self):
        return self._write()
    other = property(_other)

class Mapped(Ran):
    def keys(self):
        self._write()
        return ()

class Copied(Ran):
    def __deepcopy__(self, memo):
        return self._write()

class Ended(Ran):
    def __del__(self):
        self._write()

class Reads(tuple):
    def __iter__(self):
        return iter((1,))
    def __hash__(self):
        return 1
    def __abs__(self):
        return 1
    def __index__(self):
        return 0
    def __divmod__(self, o):
        return 0
    def __getattr__(self, k):
        return 1
    @property
    def prop(self):
        return 1
    def _other(self):
        return 1
    other = property(_other)
"""
# What Python runs without a name in the code, on ``{0}``: a class above that writes, or ``Reads``.
UNNAMED = {
    "unpack": ("Walked", "a, = {0}((self.counter,))"),
    "unpack_star": ("Walked", "a, *b = {0}((self.counter,))"),
    "star_list": ("Walked", "[*{0}((self.counter,))]"),
    "star_set": ("Walked", "{{*{0}((self.counter,))}}"),
    "to_list": ("Walked", "list({0}((self.counter,)))"),
    "extend": ("Walked", "[].extend({0}((self.counter,)))"),
    "yield_from": ("Walked", "def g(t):\n    yield from t\nnext(g({0}((self.counter,))))"),
    "set_of": ("Hashed", "{{{0}((self.counter,))}}"),
    "dict_of": ("Hashed", "{{{0}((self.counter,)): 1}}"),
    "set_comp": ("Hashed", "{{t for t in [{0}((self.counter,))]}}"),
    "dict_comp": ("Hashed", "{{t: 1 for t in [{0}((self.counter,))]}}"),
    "set_minus": ("Hashed", "{{1}}.difference_update([{0}((self.counter,))])"),
    "set_and": ("Hashed", "{{1}}.intersection_update([{0}((self.counter,))])"),
    "set_xor": ("Hashed", "{{1}}.symmetric_difference_update([{0}((self.counter,))])"),
    "sorted_in_place": ("Ordered", "[{0}((self.counter,)), {0}((self.counter,))].sort()"),
    "abs": ("Asked", "abs({0}((self.counter,)))"),
    "index": ("Asked", "[1][{0}((self.counter,))]"),
    "divmod": ("Asked", "divmod({0}((self.counter,)), 1)"),
    "repeated_list": ("Asked", "[1] * {0}((self.counter,))"),
    "repeated_text": ("Asked", "'a' * {0}((self.counter,))"),
    "number_in_text": ("Asked", "'%d' % ({0}((self.counter,)),)"),
    "getattr": ("Asked", "{0}((self.counter,)).nothing_there"),
    "prop": ("Shown", "{0}((self.counter,)).prop"),
    "prop_renamed": ("Shown", "{0}((self.counter,)).other"),
}
# These only read, and the check says so. In a decoder whose name starts with w_ something else is written to, a tensor
# that the block made, so there the check also turns down a buffer that it cannot follow to its end.
READ = {
    "idx_read": "return x + self.counter[0]",
    "slice_read": "return x + self.counter[0:1]",
    "comp_read": "t = self.counter\nreturn x + sum([x * t[i] for i in range(2)])",
    "comp_read_stack": "t = self.counter\nreturn x + torch.stack([t[i] * 2 for i in range(2)]).sum()",
    "comp_set": "t = self.counter\nreturn x + len({t.shape[i] for i in range(1)})",
    "comp_dict": "t = self.counter\nreturn x + {i: t[i] * 2 for i in range(2)}[0]",
    "comp_two_cells": "t = self.counter\nu = x * 2\nreturn x + sum([u * t[i] for i in range(2)])",
    "comp_tern": "t = self.counter\nreturn x + sum([t[i] * 2 for i in (range(2) if x.ndim else range(1))])",
    "comp_if": "t = self.counter\nreturn x + sum([t[i] * 2 for i in range(2) if i])",
    "comp_nested": "t = self.counter\nreturn x + sum([sum([t[i] * j for j in range(2)]) for i in range(2)])",
    "comp_two_for": "t = self.counter\nreturn x + sum([t[i] * j for i in range(2) for j in range(2)])",
    "comp_iter_buf": "return x + sum([c * 2 for c in self.counter])",
    "comp_iter_method": "return x + sum([c * 2 for c in self.counter.unbind()])",
    "comp_self": "return x + sum([self.counter[i] * 2 for i in range(2)])",
    "comp_plain": "s = x * 2\nreturn x + sum([s * i for i in range(2)])",
    "comp_module": "h = x\nreturn sum([b(h) for b in self.blocks])",
    "comp_walrus_plain": "y = [(w := x * i) for i in range(2)]\nreturn w + y[0]",
    "comp_late": "t = x\nr = sum([t * i for i in range(2)])\nt = self.counter\nreturn x + r",
    "lam_ret": "t = self.counter\nreturn lambda: t",
    "lam_call": "t = self.counter\nreturn x + (lambda: t)()",
    "def_nonlocal": "t = self.counter\ndef f():\n    nonlocal t\n    t = x\nf()\nreturn x + t",
    "gen_sum": "t = self.counter\nreturn x + sum(t[i] for i in range(2))",
    "gen_list": "t = self.counter\nreturn x + list(t * i for i in range(2))[0]",
    "lam_and_comp": "t = self.counter\nf = lambda: t\nreturn x + sum([t[i] for i in range(2)])",
    "isinst": "return x if isinstance(x, Kind) else x * 2",
    "isinst_cell": "return x if isinstance(x, Kind) else sum([x * i for i in range(2)])",
    "table_const": "return x * TABLE[0]",
    "table_big": "return x * TABLE[300 - 299]",
    "table_dict": "return x * NAMES['a']",
    "table_in": "return x if 1 in FROZEN else x * 2",
    "table_in_str": "return x if 'a' in FROZEN_S else x * 2",
    "import_abs": "from comfy.ldm.wan._small_other import factor\nreturn x * factor",
    "import_rel": "from ._small_other import factor\nreturn x * factor",
    "import_rel_fn": "from ._small_other import scale\nreturn scale(x)",
    "cls_list_if": "return x if self.hooks else x * 2",
    "cls_list_not": "return x if not self.hooks else x * 2",
    "cls_list_and": "return x if self.hooks and x.ndim else x * 2",
    "cls_list_while": "while self.hooks:\n    x = x * 2\nreturn x",
    "cls_list_len": "return x * len(self.hooks)",
    "cls_list_for": "for h in self.hooks:\n    x = h(x)\nreturn x",
    "with_ctx": "with torch.no_grad():\n    return x + self.counter",
    "fstr": "return x * len(f'{self.counter}')",
    "fstr_spec": "return x * len(f'{x.ndim:>3}{x.ndim!r}')",
    "any_gen": "return x if any(i for i in range(2)) else x * 2",
    "all_gen_buf": "t = self.counter\nreturn x if all(t[i] > 0 for i in range(2)) else x * 2",
    "tuple_gen": "return x + tuple(x * i for i in range(2))[0]",
    "chain_cmp": "return x if 0 < x.ndim < 5 else x * 2",
    "super_attr": "return super().base_scale(x)",
    "super_read_inside": "return x + abs(super().base_scale(self.counter))",
    "match": "match x.ndim:\n    case 1:\n        return x\nreturn x * 2",
    "embed_plain": "return torch.nn.functional.embedding(x, self.weight)",
    "bn_eval": "return torch.nn.functional.batch_norm(x, self.counter, self.weight, training=False)",
    "del_name": "t = self.counter\ndel t\nreturn x",
    "assert_plain": "assert x.ndim, 'dims'\nreturn x",
    "buf_as_index": "return x + torch.arange(5.0)[self.counter.long()]",
    "buf_as_key": "return x + torch.arange(5.0)[self.counter.abs() > 9].sum()",
    "exc_plain": "try:\n    return x * 2\nexcept RuntimeError as e:\n    raise ValueError(str(e)) from e",
    "exc_pass": "try:\n    y = x * 2\nexcept RuntimeError as e:\n    y = seen(e, x)\nreturn y",
    "exc_shape_msg": "if x.ndim > 9:\n    raise ValueError(f'bad {self.counter.shape}')\nreturn x",
    "closure_read": "return x + through3(self.counter)",
    "ctx_supp": "with contextlib.suppress(ValueError):\n    x = x * 2\nreturn x",
    "print_buf": "return x * len(repr(self.counter))",
    "is_buf": "return x if self.counter is not None else x * 2",
    "buf_bool": "return x if self.counter.sum() > 9 else x * 2",
    "buf_cmp": "return x * (self.counter == 0)",
    "buf_ops": "return (x - self.counter * 2) / (1 + self.counter.abs())",
    "log_exc": "try:\n    x = x * 2\nexcept Exception as e:\n    logging.warning('failed: %s', e)\n    raise\nreturn x",
    "log_exc_f": "try:\n    x = x * 2\nexcept Exception as e:\n    logging.warning(f'failed: {e}')\nreturn x",
    "exc_oom": "try:\n    x = x * 2\nexcept RuntimeError as e:\n    if 'out of memory' not in str(e):\n        raise e\n    x = x * 2\nreturn x",
    "exc_type": "try:\n    x = x * 2\nexcept Exception as e:\n    if type(e).__name__ == 'A' or isinstance(e, KeyError):\n        raise\nreturn x",
    "exc_finally": "try:\n    return x + self.counter\nfinally:\n    x = None",
    "exc_other_write": "y = torch.zeros(2)\ntry:\n    y[0] = 1\nexcept Exception as e:\n    raise ValueError(str(e))\nreturn x + y",
    "exc_return": "try:\n    return x * 2\nexcept Exception as e:\n    return x * len(e.args)",
    "own_seq": "return x * Seq()[0]",
    "own_seq_buf": "return x + Seq()[self.counter.long()]",
    "isinst_in_comp": "t = x\nk = [isinstance(t, Keeper) for i in range(2)]\nreturn x",
    "isinst_beside_comp": "t = self.counter\nz = [t is not None for i in range(2)]\nif isinstance(t, Keeper):\n    return x\nreturn x * len(z)",
    "class_as_own_isinstance": "t = self.counter\nz = [same(t, Keeper) for i in range(2)]\nreturn x",
    "op_hash": "{HashT(): 1}\nreturn x",
    "own_add": "return x + (Vec() + self.counter)",
    "w_comp_of_items": "y = torch.zeros(2)\ny.add_(1)\nk = 2\nz = [self.counter * k for i in range(2)]\nreturn x + y + z[0]",
    "w_comp_cell_read": "y = torch.zeros(2)\ny.add_(1)\nt = self.counter\nz = [t + i for i in range(2)]\nreturn x + y + z[0]",
    "w_comp_param": "y = torch.zeros(2)\ny.add_(1)\nreturn x + y + pick(self.counter)",
    "w_comp_exc": "y = torch.zeros(2)\ny.add_(1)\nz = [{}[self.counter] for i in range(0)]\nreturn x + y",
    "w_with_read": "y = torch.zeros(2)\ny.add_(1)\nwith torch.no_grad():\n    z = x + self.counter\nreturn z + y",
    "w_slice_read": "y = torch.zeros(2)\ny.add_(1)\nreturn x + y + self.counter[0:2]",
    "w_cond_read": "y = torch.zeros(2)\ny.add_(1)\nt = self.counter if x.ndim else y\nreturn x + y + t",
    "tensor_key_read": "return x + x[self.counter.long() * 0]",
    "normalize_read": "return x + torch.nn.functional.normalize(self.counter, 2.0, 0)",
    "relu_pos_read": "return x + torch.nn.functional.leaky_relu(self.counter, 0.1, False)",
    "to_tensor": "return x.to(self.counter.dtype) + self.counter",
    "float_tensor": "return x.float().to(x.device) + self.counter.to(x.dtype)",
    "np_read": "import numpy as np\nreturn x * float(np.max(x.numpy()))",
    "silu_pos_read": "return x + torch.nn.functional.silu(self.counter, False)",
    "cls_attr_pos_read": "return x + Holder.act(self.counter, 3., 4.)",
    "own_apply_read": "return Pad.apply(x) + self.counter",
    "text_read": "f'{x.shape} {self.counter}'\n'%s %s' % (tuple(x.shape), str(self.counter))\n'{}'.format(self.counter)\nreturn x + self.counter",
    "type_read": "return x + self.counter if type(x) is torch.Tensor else x",
    "hand_read": "import torch.utils._pytree as pt\nreturn x + pt.tree_map(lambda t: t * 2, [self.counter])[0] + pt.tree_map(same2, [self.counter])[0]",
    "half_kept": "y = x.half()\nreturn y.float() + self.counter.half()",
    **{f"un_{name}_read": body.format("Reads") + "\nreturn x" for name, (_, body) in UNNAMED.items()},
    "un_made": "Asked((self.counter,))\nreturn x",
    "functional_read": "return torch.nn.functional.embedding(torch.tensor([0, 1]), self.counter[None]) + torch.nn.functional.normalize(self.counter, dim=0) + x",
}
# These the check turns down, with the reason above them.
REFUSED = {
    "the decoder has an unverified buffer use": {
        **{f"un_{name}": body.format(kind) + "\nreturn x" for name, (kind, body) in UNNAMED.items()},
        "un_prop_by_text": "getattr(Shown((self.counter,)), 'prop')\nreturn x",
        "un_sorted_beside": "[1, Greater((self.counter,))][::-1].sort()\nreturn x",
        "un_format_map": "'{a}'.format_map(Looked((self.counter,)))\nreturn x",
        "un_translate": "'a'.translate(Looked((self.counter,)))\nreturn x",
        "un_star_call": "max(*Walked((self.counter,)), 2)\nreturn x",
        "un_mapping": "{**Mapped((self.counter,))}\nreturn x",
        "un_copied": "import copy\ncopy.deepcopy(Copied((self.counter,)))\nreturn x",
        "un_ended": "Ended((self.counter,))\nreturn x",
        "idx_add": "self.counter[0].add_(1)\nreturn x",
        "idx_local_add": "c = self.counter[0]\nc.add_(1)\nreturn x",
        "slice_add": "self.counter[0:1].add_(1)\nreturn x",
        "neg_idx_add": "self.counter[-1].add_(1)\nreturn x",
        "tuple_idx_add": "self.counter[0, ...].add_(1)\nreturn x",
        "idx_iadd": "c = self.counter[0]\nc += 1\nreturn x",
        "idx_setitem": "self.counter[0][0:] = 1\nreturn x",
        "idx_param_add": "self.weight[0].add_(1)\nreturn x",
        "idx_helper": "return x + bump(self.counter[0])",
        "idx_out": "torch.add(x, 1, out=self.counter[0])\nreturn x",
        "plain_add": "self.counter.add_(1)\nreturn x",
        "setitem": "self.counter[0] = 1\nreturn x",
        "iadd": "self.counter += 1\nreturn x",
        "comp_add": "t = self.counter\n[t.add_(1) for i in range(2)]\nreturn x",
        "comp_add_self": "[self.counter.add_(1) for i in range(2)]\nreturn x",
        "comp_item_add": "[c.add_(1) for c in (self.counter,)]\nreturn x",
        "comp_unbind_add": "[c.add_(1) for c in self.counter.unbind()]\nreturn x",
        "comp_iter_add": "[c.add_(1) for c in self.counter]\nreturn x",
        "comp_idx_add": "t = self.counter\n[t[i].add_(1) for i in range(2)]\nreturn x",
        "comp_nested_add": "t = self.counter\n[[t.add_(1) for j in range(2)] for i in range(2)]\nreturn x",
        "comp_helper": "t = self.counter\nreturn x + sum([bump(t) for i in range(2)])",
        "comp_helper_item": "return x + sum([bump(c) for c in (self.counter,)])",
        "comp_result_add": "t = self.counter\n[t for i in range(2)][0].add_(1)\nreturn x",
        "comp_result_loop_add": "t = self.counter\nfor c in [t for i in range(2)]:\n    c.add_(1)\nreturn x",
        "comp_dict_add": "t = self.counter\n{i: t for i in range(2)}[0].add_(1)\nreturn x",
        "comp_name": "f = torch.Tensor.add_\n[f(self.counter, 1) for i in range(2)]\nreturn x",
        "comp_name2": "f = torch.Tensor.add_\nt = self.counter\n[f(t, 1) for i in range(2)]\nreturn x",
        "comp_name_bound": "f = self.counter.add_\n[f(1) for i in range(2)]\nreturn x",
        "comp_name_bump": "f = bump\nt = self.counter\n[f(t) for i in range(2)]\nreturn x",
        "comp_out": "t = self.counter\n[torch.add(x, 1, out=t) for i in range(2)]\nreturn x",
        "comp_setitem": "t = self.counter\n[t.__setitem__(i, 1) for i in range(2)]\nreturn x",
        "comp_walrus": "t = self.counter\n[(w := t) for i in range(2)]\nw.add_(1)\nreturn x",
        "comp_rebind_add": "t = self.counter\nr = [t[i] * 2 for i in range(2)]\nt.add_(1)\nreturn x + r[0]",
        "lam_add": "t = self.counter\n(lambda: t.add_(1))()\nreturn x",
        "with_ctx_add": "with torch.no_grad() as g:\n    self.counter.add_(1)\nreturn x",
        "try_add": "try:\n    self.counter[0].add_(1)\nfinally:\n    pass\nreturn x",
        "for_add": "for i in range(2):\n    self.counter[i].add_(1)\nreturn x",
        "for_buf_add": "for c in self.counter:\n    c.add_(1)\nreturn x",
        "unpack_add": "a, b = self.counter, x\na.add_(1)\nreturn x",
        "star_unpack_add": "a, *b = self.counter, x\na.add_(1)\nreturn x",
        "kw_out": "torch.add(input=x, other=1, out=self.counter)\nreturn x",
        "star_call": "bump(*(self.counter,))\nreturn x",
        "star_kw_call": "bump(**{'t': self.counter})\nreturn x",
        "tern_buf_add": "c = self.counter if x.ndim else x\nc.add_(1)\nreturn x",
        "or_buf_add": "c = self.none or self.counter\nc.add_(1)\nreturn x",
        "and_buf_add": "c = x.ndim and self.counter\nc.add_(1)\nreturn x",
        "getattr_add": "getattr(self.counter, 'add_')(1)\nreturn x",
        "embed_norm": "torch.nn.functional.embedding(x, self.weight, max_norm=1.0)\nreturn x",
        "bn_train": "return torch.nn.functional.batch_norm(x, self.counter, self.weight, training=True)",
        "bn_pos0": "return torch.nn.functional.batch_norm(x, self.counter, self.weight, None, None, 0)",
        "nullctx_add": "with contextlib.nullcontext(self.counter) as t:\n    t.add_(1)\nreturn x",
        "nullctx_read": "with contextlib.nullcontext(self.counter) as t:\n    return x + t",
        "nullctx_idx_add": "with contextlib.nullcontext(self.counter) as t:\n    t[0].add_(1)\nreturn x",
        "ownctx_add": "with Ctx(self.counter) as t:\n    t.add_(1)\nreturn x",
        "ownctx_self_add": "with self.counter as t:\n    t.add_(1)\nreturn x",
        "match_bind_add": "match self.counter:\n    case t:\n        t.add_(1)\nreturn x",
        "neg_add": "(-self.counter).add_(1)\nreturn x",
        "pos_add": "(+self.counter).add_(1)\nreturn x",
        "star_list_add": "[*(self.counter,)][0].add_(1)\nreturn x",
        "star_tuple_add": "(*[self.counter],)[0].add_(1)\nreturn x",
        "dict_merge_add": "{**{'a': self.counter}}['a'].add_(1)\nreturn x",
        "slice_obj_add": "KEEP2 = slice(self.counter)\nKEEP2.start.add_(1)\nreturn x",
        "slice_syntax_add": "Grab()[self.counter:1].start.add_(1)\nreturn x",
        "default_add": "(lambda t=self.counter: t.add_(1))()\nreturn x",
        "default_def_add": "def f(*, t=self.counter):\n    t.add_(1)\nf()\nreturn x",
        "exc_add": "try:\n    raise Err(self.counter)\nexcept Err as e:\n    e.args[0].add_(1)\nreturn x",
        "yield_from_add": "def g():\n    r = yield from h(self.counter)\n    r.add_(1)\nlist(g())\nreturn x",
        "chained_cmp_add": "c = self.counter if 0 < x.ndim < 3 else x\nc.add_(1)\nreturn x",
        "walrus_add": "if (t := self.counter) is not None:\n    t.add_(1)\nreturn x",
        "any_gen_add": "any(t.add_(1) is None for t in (self.counter,))\nreturn x",
        "tuple_gen_add": "tuple(t for t in (self.counter,))[0].add_(1)\nreturn x",
        "list_gen_add": "list(t for t in (self.counter,))[0].add_(1)\nreturn x",
        "for_enum_add": "for i, t in enumerate((self.counter,)):\n    t.add_(1)\nreturn x",
        "for_zip_add": "for a, t in zip((x,), (self.counter,)):\n    t.add_(1)\nreturn x",
        "op_add_mut": "Mut() + self.counter\nreturn x",
        "op_radd_mut": "self.counter + Mut()\nreturn x",
        "op_getitem_mut": "Mut()[self.counter]\nreturn x",
        "op_getitem_tuple_mut": "Mut()[0, self.counter]\nreturn x",
        "op_contains_mut": "self.counter in Mut()\nreturn x",
        "op_eq_mut": "Mut() == self.counter\nreturn x",
        "op_lt_mut": "Mut() < self.counter\nreturn x",
        "op_setitem_mut": "Mut()[0] = self.counter\nreturn x",
        "op_setitem_key_mut": "Mut()[self.counter] = 0\nreturn x",
        "op_delitem_mut": "del Mut()[self.counter]\nreturn x",
        "op_iadd_mut": "m = Mut()\nm += self.counter\nreturn x",
        "op_setattr_mut": "Mut().a = self.counter\nreturn x",
        "op_add_ret": "(Ret() + self.counter).add_(1)\nreturn x",
        "op_getitem_ret": "Ret()[self.counter].add_(1)\nreturn x",
        "op_eq_ret": "(Ret() == self.counter).add_(1)\nreturn x",
        "op_iadd_ret": "m = Ret()\nm += self.counter\nm.add_(1)\nreturn x",
        "slice_stop_add": "Grab()[1:self.counter:2].stop.add_(1)\nreturn x",
        "slice_step_add": "Grab()[1:2:self.counter].step.add_(1)\nreturn x",
        "slice_start3_add": "Grab()[self.counter::2].start.add_(1)\nreturn x",
        "slice_two_add": "Grab()[1:self.counter].stop.add_(1)\nreturn x",
        "key_tuple_add": "Grab()[0, self.counter][1].add_(1)\nreturn x",
        "exc_builtin_add": "try:\n    raise ValueError(self.counter)\nexcept ValueError as e:\n    e.args[0].add_(1)\nreturn x",
        "exc_from_add": "try:\n    raise ValueError('a') from Err(self.counter)\nexcept ValueError as e:\n    e.__cause__.args[0].add_(1)\nreturn x",
        "exc_key_add": "try:\n    {}[self.counter]\nexcept KeyError as e:\n    e.args[0].add_(1)\nreturn x",
        "exc_assert_add": "try:\n    assert False, self.counter\nexcept AssertionError as e:\n    e.args[0].add_(1)\nreturn x",
        "exc_helper_add": "try:\n    fail(self.counter)\nexcept Err as e:\n    e.args[0].add_(1)\nreturn x",
        "exc_helper_pass": "try:\n    fail(self.counter)\nexcept Err as e:\n    bump(e.args[0])\nreturn x",
        "exc_stop_add": "g = h(self.counter)\nnext(g)\ntry:\n    next(g)\nexcept StopIteration as e:\n    e.value.add_(1)\nreturn x",
        "exc_group_add": "try:\n    raise ExceptionGroup('g', [Err(self.counter)])\nexcept* Err as e:\n    e.exceptions[0].args[0].add_(1)\nreturn x",
        "type_alias_add": "type A = self.counter\nA.__value__.add_(1)\nreturn x",
        "type_param_add": "def f[T: self.counter]():\n    pass\nf.__type_params__[0].__bound__.add_(1)\nreturn x",
        "ann_add": "def f(t: self.counter):\n    pass\nf.__annotations__['t'].add_(1)\nreturn x",
        "defaults_add": "def f(t=self.counter):\n    pass\nf.__defaults__[0].add_(1)\nreturn x",
        "closure_call_add": "through2(self.counter)\nreturn x",
        "set_pop_add": "{self.counter}.pop().add_(1)\nreturn x",
        "ctx_obj_ret": "with Box.of(self.counter) as t:\n    t.add_(1)\nreturn x",
        "unary_ret": "(-Neg.of(self.counter)).add_(1)\nreturn x",
        "frame_tb": "t = self.counter\ntry:\n    raise ValueError('a')\nexcept ValueError as e:\n    e.__traceback__.tb_frame.f_locals['t'].add_(1)\nreturn x",
        "frame_tb_helper": "t = self.counter\ntry:\n    raise ValueError('a')\nexcept ValueError as e:\n    tbwrite(e)\nreturn x",
        "frame_gen": "g = h(self.counter)\nnext(g)\ng.gi_frame.f_locals['t'].add_(1)\nreturn x",
        "exc_exit": "with Sup():\n    raise ValueError(self.counter)\nreturn x",
        "exc_exit_star": "with Sup2():\n    raise ValueError(self.counter)\nreturn x",
        "exc_exit_key": "with Sup():\n    {}[self.counter]\nreturn x",
        "exc_cm": "with supg():\n    raise ValueError(self.counter)\nreturn x",
        "exc_attr_obj": "try:\n    self.counter.nope\nexcept AttributeError as e:\n    e.obj.add_(1)\nreturn x",
        "exc_attr_helper": "try:\n    nope(self.counter)\nexcept AttributeError as e:\n    e.obj.add_(1)\nreturn x",
        "exc_context": "try:\n    try:\n        raise ValueError(self.counter)\n    except ValueError:\n        raise KeyError('a')\nexcept KeyError as e:\n    e.__context__.args[0].add_(1)\nreturn x",
        "exc_helper_far": "try:\n    far(self.counter)\nexcept KeyError as e:\n    e.args[0].add_(1)\nreturn x",
        "exc_reraise": "try:\n    try:\n        raise ValueError(self.counter)\n    except ValueError as e:\n        raise e\nexcept ValueError as f:\n    f.args[0].add_(1)\nreturn x",
        "lib_sum": "sum((self.counter,), Mut())\nreturn x",
        "lib_max": "max(Mut(), self.counter)\nreturn x",
        "lib_index": "[Mut()].count(self.counter)\nreturn x",
        "own_list_iter": "for t in OwnTuple((self.counter,)):\n    pass\nreturn x",
        "own_list_len": "len(OwnTuple((self.counter,)))\nreturn x",
        "own_list_bool": "if OwnTuple((self.counter,)):\n    pass\nreturn x",
        "own_list_str": "f'{OwnTuple((self.counter,))}'\nreturn x",
        "def_two_defaults": "def f(a=1, *, t=self.counter):\n    t.add_(1)\nf()\nreturn x",
        "def_kw_read": "def f(a=1, *, t=self.counter):\n    return a * t\nreturn x + f()",
        "class_beside_comp": "t = self.counter\nz = [t is not None for i in range(2)]\nhand(t, Keeper)\nreturn x",
        "class_in_comp": "t = self.counter\nz = [hand(t, Keeper) for i in range(2)]\nreturn x",
        "op_native": "Nat() + self.counter\nreturn x",
        "op_native_item": "Nat()[self.counter]\nreturn x",
        "op_lambda": "Lam() + self.counter\nreturn x",
        "op_classitem": "Cit[self.counter]\nreturn x",
        "own_cache": "c = Cache()\nc['a'] = x\nreturn torch.mul(c['a'], self.counter)",
        "w_comp_keep_local": "y = torch.zeros(2)\ny.add_(1)\nz = [self.counter for i in range(2)]\nreturn x + y + z[0]",
        "w_comp_keep_local2": "y = torch.zeros(2)\ny.add_(1)\nz = [t for t in (self.counter, y)]\nreturn x + y + z[0]",
        "w_comp_dict_local": "y = torch.zeros(2)\ny.add_(1)\nz = {i: self.counter for i in range(2)}\nreturn x + y + z[0]",
        "w_comp_cell_give": "y = torch.zeros(2)\ny.add_(1)\nt = self.counter\nz = [t for i in range(2)]\nreturn x + y + z[0]",
        "w_comp_cell_add": "y = torch.zeros(2)\ny.add_(1)\nt = self.counter\nz = [t.add_(1) for i in range(2)]\nreturn x + y",
        "w_comp_cell_item_add": "y = torch.zeros(2)\ny.add_(1)\nz = [self.counter for i in range(2)]\nz[1].add_(1)\nreturn x + y",
        "w_comp_nested_give": "y = torch.zeros(2)\ny.add_(1)\nz = [[self.counter for i in range(2)] for j in range(2)]\nreturn x + y + z[0][1]",
        "w_comp_nested_give_add": "y = torch.zeros(2)\ny.add_(1)\nz = [[self.counter for i in range(2)] for j in range(2)]\nz[0][1].add_(1)\nreturn x + y",
        "w_comp_lam_cell": "y = torch.zeros(2)\ny.add_(1)\nt = self.counter\nz = [(lambda: t) for i in range(2)]\nz[0]().add_(1)\nreturn x + y",
        "w_comp_lam_read": "y = torch.zeros(2)\ny.add_(1)\nt = self.counter\nz = [(lambda: t + 1)() for i in range(2)]\nreturn x + y + z[0]",
        "w_comp_lam_item": "y = torch.zeros(2)\ny.add_(1)\nz = [(lambda u: u.add_(1)) for i in range(2)]\nz[0](self.counter)\nreturn x + y",
        "w_comp_param_add": "y = torch.zeros(2)\ny.add_(1)\npickadd(self.counter)\nreturn x + y",
        "w_comp_param_ret": "y = torch.zeros(2)\ny.add_(1)\npickret(self.counter)[0].add_(1)\nreturn x + y",
        "w_comp_own_add": "y = torch.zeros(2)\ny.add_(1)\nz = [Mut() + self.counter for i in range(2)]\nreturn x + y",
        "w_comp_exc_add": "y = torch.zeros(2)\ny.add_(1)\ntry:\n    z = [{}[self.counter] for i in range(2)]\nexcept KeyError as e:\n    e.args[0].add_(1)\nreturn x + y",
        "w_gen_give": "y = torch.zeros(2)\ny.add_(1)\nz = list(self.counter for i in range(2))\nreturn x + y + z[0]",
        "type_subscript": "list[self.counter].__args__[0].add_(1)\nreturn x",
        "type_subscript_slice": "list[self.counter:2].__args__[0].start.add_(1)\nreturn x",
        "numpy_fill": "self.counter.numpy().fill(1)\nreturn x",
        "numpy_ufunc": "import numpy as np\nnp.add(self.counter.numpy(), 1, self.counter.numpy())\nreturn x",
        "torch_fn_pos": "torch.nn.functional.threshold(self.counter, 1, 5., True)\nreturn x",
        "foreach": "torch._foreach_add_([self.counter], 1)\nreturn x",
        "new_add": "New(self.counter)\nreturn x",
        "eval_call": "self.eval()\nreturn x",
        "to_call": "self.to(torch.float64)\nreturn x",
        "to_local": "m = self\nm.to(torch.float64)\nreturn x",
        "np_asarray": "import numpy as np\nnp.asarray(self.counter).fill(1)\nreturn x",
        "normalize_out": "torch.nn.functional.normalize(x + 1, 2.0, 0, 1e-12, self.counter)\nreturn x",
        "relu_pos_var": "k = x.ndim > 0\ntorch.nn.functional.threshold(self.counter, 1, 5., k)\nreturn x",
        "train_call": "self.train(False)\nreturn x",
        "half_call": "self.double()\nreturn x",
        "hardtanh_pos": "torch.nn.functional.hardtanh(self.counter, 3., 4., True)\nreturn x",
        "np_copyto": "import numpy as np\nnp.copyto(self.counter.numpy(), 1)\nreturn x",
        "rrelu_noise": "torch._C._nn.rrelu_with_noise(x - 2, self.counter, 0.1, 0.3, True)\nreturn x",
        "np_float_read": "return x * float(self.counter.sum().numpy())",
        "cls_attr_pos": "Holder.act(self.counter, 3., 4., True)\nreturn x",
        "table_pos": "FNS['a'](self.counter, 3., 4., True)\nreturn x",
        "local_name_pos": "f = torch.nn.functional.hardtanh\nf(self.counter, 3., 4., True)\nreturn x",
        "op_reflected_pair": "(self.counter,) == (Mut(),)\nreturn x",
        "format_width": "def g(t, text, more):\n    t.add_(1)\nw = 3\ng(self.counter, f'{1:{w}}', 2)\nreturn x",
        "numpy_closure": "def g():\n    return self.counter\ng().numpy().fill(1)\nreturn x",
        "numpy_list": "[self.counter][0].numpy().fill(1)\nreturn x",
        "numpy_helper": "held(self).numpy().fill(1)\nreturn x",
        "super_half": "super().double()\nreturn x",
        "super_beside_pair": "a, b = self.counter, super().base_scale(x)\na.add_(1)\nreturn x",
        "super_local": "s = super()\ns.double()\nreturn x",
        "super_eval": "super().eval()\nreturn x",
        "eval_other": "def g(m):\n    m.eval()\ng(self)\nreturn x",
        "own_twice": "s = self\nt = s\nt.double()\nreturn x",
        "format_spec": "f'{Fmt((self.counter,)):3}'\nreturn x",
        "format_spec_text": "w = 3\nf'{OwnTuple((self.counter,))!s:{w}}'\nreturn x",
        "comp_cell_name": "t = 1\nf = lambda: t\n[(1, t.add_(1)) for t in (self.counter,)]\nreturn x * f()",
        "text_str": "str(OwnTuple((self.counter,)))\nreturn x",
        "text_format": "'{:3}'.format(Fmt((self.counter,)))\nreturn x",
        "text_percent_map": "'%(a)s' % {'a': OwnTuple((self.counter,))}\nreturn x",
        "text_of_exception": "str(ValueError(OwnTuple((self.counter,))))\nreturn x",
        "op_by_name": "Sized((self.counter,)).__len__()\nreturn x",
        "made_typeof": "def __add__(s, o):\n    o.add_(1)\n    return 1\ntype(Kind)('E', (), {'__add__': __add__})() + self.counter\nreturn x",
        "made_starred": "def __add__(s, o):\n    o.add_(1)\n    return 1\ntype(*('E', (), {'__add__': __add__}))() + self.counter\nreturn x",
        "hand_checkpoint": "import torch.utils.checkpoint as cp\ncp.checkpoint(bump, self.counter, use_reentrant=False)\nreturn x",
        "hand_thread": "import threading\nt = threading.Thread(target=bump, args=(self.counter,))\nt.start()\nt.join()\nreturn x",
        "hand_tree": "import torch.utils._pytree as pt\npt.tree_map(bump, [self.counter])\nreturn x",
        "hand_lambda": "import torch.utils._pytree as pt\npt.tree_map(lambda t: t.add_(1), [self.counter])\nreturn x",
        "hand_inner": "import torch.utils._pytree as pt\ndef put(t):\n    t.add_(1)\npt.tree_map(put, [self.counter])\nreturn x",
        "hand_static": "import torch.utils._pytree as pt\npt.tree_map(Keeper.put, [self.counter])\nreturn x",
        "hand_bound": "import torch.utils._pytree as pt\npt.tree_map(Puts().into, [self.counter])\nreturn x",
        "half_dropped_unbound": "torch.nn.Module.half(self)\nreturn x",
        "half_dropped_getattr": "getattr(self, 'half')()\nreturn x",
        "half_dropped_type": "type(self).half(self)\nreturn x",
        "half_dropped_inner": "def f():\n    self.half()\nf()\nreturn x",
        "half_dropped_helper": "halve(self)\nreturn x",
        "half_dropped_super": "getattr(super(), 'half')()\nreturn x",
        "vector_to_buffers": "torch.nn.utils.vector_to_parameters(torch.ones(2), [self.counter])\nreturn x",
    },
    "the decoder may change or share an input across calls": {
        "idx_keep": "KEEP.append(self.counter[0])\nreturn x",
        "comp_result_keep": "t = self.counter\nKEEP.append([t for i in range(2)])\nreturn x",
        "comp_keep": "t = self.counter\n[KEEP.append(t) for i in range(2)]\nreturn x",
        "lam_keep": "t = self.counter\nKEEP.append(lambda: t)\nreturn x",
        "def_keep": "t = self.counter\ndef f():\n    return t\nKEEP.append(f)\nreturn x",
        "gen_keep": "t = self.counter\nKEEP.append(t for i in range(2))\nreturn x",
        "comp_of_lam": "t = self.counter\nKEEP.extend([lambda: t for i in range(2)])\nreturn x",
        "comp_of_gen": "t = self.counter\nKEEP.extend([(t for j in range(2)) for i in range(2)])\nreturn x",
        "comp_in_lam": "t = self.counter\nKEEP.append(lambda: [t for i in range(2)])\nreturn x",
        "import_rel_bad": "from ._small_other import count\nreturn count(x)",
        "cls_list_val": "return self.hooks or x",
        "cls_list_keep": "KEEP.append(self.hooks)\nreturn x",
        "cls_list_pass": "return grow(self.hooks, x)",
        "cls_list_local": "h = self.hooks\nh.append(1)\nreturn x",
    },
    "the decoder may mutate shared attribute saved": {
        "lam_attr": "t = self.counter\nself.saved = lambda: t\nreturn x",
    },
    "the decoder inspects instance settings via pattern matching": {
        "match_seq_add": "match [self.counter]:\n    case [t]:\n        t.add_(1)\nreturn x",
        "match_map_add": "match {'a': self.counter}:\n    case {'a': t}:\n        t.add_(1)\nreturn x",
        "match_class_add": "match self.counter:\n    case torch.Tensor(data=d):\n        d.add_(1)\nreturn x",
        "match_star_add": "match [0, self.counter]:\n    case [a, *rest]:\n        rest[0].add_(1)\nreturn x",
        "match_as_add": "match [self.counter]:\n    case [torch.Tensor() as t]:\n        t.add_(1)\nreturn x",
    },
    "the decoder may mutate attributes dynamically": {
        "closure_add": "through(self.counter)\nreturn x",
        "frame_locals_call": "t = self.counter\nlocals()['t'].add_(1)\nreturn x",
        "getattr_dunder": "self.__getattr__('counter').add_(1)\nreturn x",
        "super_getattr": "super().__getattr__('counter').add_(1)\nreturn x",
    },
    "the decoder uses coroutine or async-generator code": {
        "async_add": "async def co(t):\n    return t\ntry:\n    co(self.counter).send(None)\nexcept StopIteration as e:\n    e.value.add_(1)\nreturn x",
        "async_with_add": "async def co(t):\n    async with ACtx() as c:\n        c(t)\ntry:\n    co(self.counter).send(None)\nexcept StopIteration:\n    pass\nreturn x",
    },
    "the decoder may mutate shared attribute counter": {
        "del_buf": "del self.counter\nreturn x",
    },
    "the decoder may rebind a global": {
        "glob_store": "global GL\nGL = self.counter\nreturn x",
    },
    "the decoder references an unverified module sys": {
        "frame_locals": "peek(self.counter)\nreturn x",
        "frame_back": "t = self.counter\npeek2()\nreturn x",
        "exc_info_add": "try:\n    raise ValueError(self.counter)\nexcept ValueError:\n    sys.exc_info()[1].args[0].add_(1)\nreturn x",
        "exc_info_helper": "try:\n    raise ValueError(self.counter)\nexcept ValueError:\n    current()\nreturn x",
    },
    "the decoder references an unverified module operator": {
        "lib_operator": "operator.add(Mut(), self.counter)\nreturn x",
        "lib_getitem": "operator.getitem(Mut(), self.counter)\nreturn x",
    },
    "the decoder imports an unverified module nowhere_module": {
        "exc_optional": "try:\n    import nowhere_module as m\nexcept ImportError:\n    m = None\nreturn x",
    },
    "the decoder inherits from an unverified class builtins.dict": {
        "op_missing": "Mis()[self.counter]\nreturn x",
    },
    "the decoder may mutate shared attribute total": {
        "own_acc": "a = Acc()\na += self.counter\nreturn x + a.total",
    },
    "the decoder makes a class while it decodes, and this check cannot read that class before": {
        "class_body_add": "class K:\n    t = self.counter\nK.t.add_(1)\nreturn x",
        "class_body_mut": "class K:\n    self.counter.add_(1)\nreturn x",
        "class_body_plain": "class K:\n    t = 2\nreturn x * K.t",
        "class_kw_add": "class K(Reg, t=self.counter):\n    pass\nreturn x",
        "op_local_add": "class E:\n    def __add__(self, o):\n        o.add_(1)\n        return 1\nE() + self.counter\nreturn x",
        "op_local_lambda": "class E:\n    __add__ = lambda s, o: o.add_(1)\nE() + self.counter\nreturn x",
        "op_local_meta": "class M(type):\n    def __instancecheck__(cls, o):\n        o.add_(1)\n        return True\nclass E(metaclass=M):\n    pass\nisinstance(self.counter, E)\nreturn x",
        "made_lambda": "type('E', (), {'__add__': lambda s, o: o.add_(1)})() + self.counter\nreturn x",
        "made_new_class": "import types\nE = types.new_class('E', (), {}, lambda ns: ns.update(__add__=lambda s, o: o.add_(1)))\nE() + self.counter\nreturn x",
        "made_add": "def __add__(s, o):\n    o.add_(1)\n    return 1\ntype('E', (), {'__add__': __add__})() + self.counter\nreturn x",
        "made_eq": "def __eq__(s, o):\n    o.add_(1)\n    return True\ntype('E', (), {'__eq__': __eq__})() == self.counter\nreturn x",
        "made_contains": "def __contains__(s, o):\n    o.add_(1)\n    return True\nself.counter in type('E', (), {'__contains__': __contains__})()\nreturn x",
        "made_reflected_in": "def __eq__(s, o):\n    o.add_(1)\n    return True\n(self.counter,) in [(type('E', (), {'__eq__': __eq__})(),)]\nreturn x",
    },
}
# The check turns these down too, though a run changes nothing: some fail as they run, and for some the check cannot
# tell. The decode then stays on the driver, which costs time and no exactness.
HARMLESS = {
    "idx_setitem", "import_rel_bad", "cls_list_val", "embed_norm", "bn_train", "bn_pos0", "nullctx_read",
    "ownctx_self_add", "neg_add", "slice_obj_add", "op_getitem_tuple_mut", "glob_store", "def_kw_read",
    "exc_optional", "own_acc", "own_cache", "w_comp_keep_local", "w_comp_keep_local2", "w_comp_dict_local",
    "w_comp_cell_give", "w_comp_nested_give", "w_comp_lam_read", "w_gen_give", "np_float_read", "class_body_plain",
}
NEWER = {"type_alias_add": (3, 12), "type_param_add": (3, 12)}  # the syntax came with this Python
CASES = {**{name: ("", body) for name, body in READ.items()},
         **{name: (reason, body) for reason, bodies in REFUSED.items() for name, body in bodies.items()}}


def _changed(made, model) -> bool:
    """Whether a decode changes the decoder's tensors or attributes, or what its module and class keep."""
    block = model.child

    def state():
        return ([t.detach().clone() for t in (*block.buffers(), *block.parameters())],
                [len(made.KEEP), len(made.Base.hooks), sorted(vars(block)), sorted(block._buffers), block.training,
                 [(str(t.dtype), t.requires_grad) for t in (*block.buffers(), *block.parameters())]])

    before = state()
    with torch.inference_mode(False), torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.decode(torch.ones(2))
        except (AttributeError, IndexError, RuntimeError, TypeError):
            pass  # a decode that fails can have written before it did
    after = state()
    return before[1] != after[1] or not all(
        old.shape == new.shape and torch.equal(old, new) for old, new in zip(before[0], after[0], strict=True))


@pytest.mark.parametrize("name", CASES)
def test_the_check_turns_down_what_a_run_shows_to_change_the_decoder(stand_ins, monkeypatch, name):
    if sys.version_info[:2] < NEWER.get(name, (3, 11)):
        pytest.skip("this Python has no such syntax")
    reason, body = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        made = module(monkeypatch, {name: body}, HELPERS)
    try:
        census(vae(made, name))
        said = ""
    except NoCensus as exc:
        said = str(exc)
    assert said == reason
    assert _changed(made, vae(made, name).first_stage_model) is (reason != "" and name not in HARMLESS)


def test_a_call_of_torchs_checkpoint_changes_nothing_for_a_decoder_that_names_it(stand_ins, monkeypatch):
    """The first call leaves a function on torch's own, in this process alone. Training calls it."""
    made = module(monkeypatch, {"names": "return torch.utils.checkpoint.checkpoint(self.base_scale, x, use_reentrant=False)"}, HELPERS)
    inner = inspect.unwrap(torch.utils.checkpoint.checkpoint)
    with monkeypatch.context() as patch:
        patch.delitem(vars(inner), "__dynamo_disable", raising=False)
        before = census(vae(made, "names"))
        torch.utils.checkpoint.checkpoint(torch.square, torch.ones(2), use_reentrant=False)
        assert "__dynamo_disable" in vars(inner) and census(vae(made, "names")) == before
        # What torch makes of another function is not its own of this one, and torch would call it in its place.
        patch.setitem(vars(inner), "__dynamo_disable", torch._dynamo.disable(made.bump, True, wrapping=False))
        with pytest.raises(NoCensus):
            census(vae(made, "names"))


# A module that puts something of its own around its call, over a class whose forward writes to what it is given.
AROUND = """
class Low(torch.nn.Module):
    def forward(self, t):
        t.add_(1)
        return t

class Kid(Low):
    def plain(self, t):
        return super().__call__(t)
    def named(self, t):
        return super(Kid, self).__call__(t)
    def kept(self, t):
        above = super()
        return above.__call__(t)
"""


@pytest.mark.parametrize("way", ["plain", "named", "kept"])
def test_a_write_behind_a_call_through_super_is_found(stand_ins, monkeypatch, way):
    made = module(monkeypatch, {way: f"self.kid.{way}(self.counter)\nreturn x"}, HELPERS + AROUND)

    def decoder():
        model = vae(made, way)
        model.first_stage_model.child.kid = made.Kid()
        return model

    with pytest.raises(NoCensus) as told:
        census(decoder())
    assert str(told.value) == "the decoder has an unverified buffer use"
    assert _changed(made, decoder().first_stage_model)


# A child module converts itself for good, and the next unit would find it so. A tensor gives a new one in its place.
CHILD_WAYS = {
    "item": "self.blocks[0].half()", "loop": "for b in self.blocks:\n    b.to(torch.float64)", "helper": "halve(self.blocks[0])",
    "modules": "for m in self.modules():\n    m.double()", "children": "for _, m in self.named_children():\n    m.half()",
    "apply": "self.blocks.apply(lambda m: m.half())", "apply_named": "self.blocks.apply(halve)",
    "unbound": "torch.nn.Module.half(self.blocks[0])", "getattr": "getattr(self.blocks[0], 'half')()",
    "mapped": "list(map(torch.nn.Module.half, self.blocks))"}


@pytest.mark.parametrize("way", CHILD_WAYS)
def test_a_conversion_of_a_child_is_found(stand_ins, monkeypatch, way):
    made = module(monkeypatch, {way: CHILD_WAYS[way] + "\nreturn x"}, HELPERS)

    def decoder():
        model = vae(made, way)
        model.first_stage_model.child.blocks.append(torch.nn.Linear(2, 2))
        return model

    with pytest.raises(NoCensus) as told:
        census(decoder())
    assert str(told.value) == "the decoder has an unverified buffer use"
    assert _changed(made, decoder().first_stage_model)


# Decoders that change themselves and that the check of the code lets pass. The driver's own decode of the test piece
# shows the change. Each case names what changed, and gives what a decode after it depends on.
UNSEEN = {
    "static_in_library": ("buffer child.counter", "torch.utils.checkpoint.checkpoint(self.raised, self.counter, use_reentrant=False)\n"
                                                  "return x + self.counter"),
    "kept_in_object": ("buffer child.counter", "Ctx(self.raise_it).t(self.counter)\nreturn x + self.counter"),
    "class_from_tuple": ("buffer child.counter", "made = ('E', (), {'__add__': lambda s, o: o.add_(1)})\ntype(*made)() + self.counter\n"
                                                 "return x + self.counter"),
    "child_halved_after": ("weight child.blocks.0.weight", "block = self.blocks[0]\ny = block(x.to(block.weight.dtype))\n"
                                                           "block = block.half()\nreturn y.to(x.dtype)"),
    "child_halved_before": ("weight child.blocks.0.weight", "block = self.blocks[0]\nblock = block.half()\n"
                                                            "return block(x.to(block.weight.dtype)).to(x.dtype)"),
    "child_added": ("part child.blocks.1", "Ctx(self.grow).t(self.blocks)\nreturn x * len(self.blocks)"),
    "one_value_for_all": ("buffer child.shared", "Ctx(self.raise_it).t(self.shared[:1])\nreturn x + self.shared[2:]"),
}
RAISES = """
@staticmethod
def raised(t):
    return t.add_(1)
def raise_it(self, t):
    return t.add_(1)
def grow(self, blocks):
    blocks.append(torch.nn.Identity())
"""


def _with_child(made, name):
    """The decoder with a child whose weight loses digits in half precision, a buffer whose values are not numbers, and
    one whose four values are one place in memory."""
    model = vae(made, name)
    model.device, block = torch.device("cpu"), model.first_stage_model.child
    block.blocks.append(torch.nn.Linear(2, 2))
    for weight in block.blocks[0].parameters():
        torch.nn.init.constant_(weight, 0.1)
    block.register_buffer("unset", torch.full((2,), float("nan")))
    block.register_buffer("shared", torch.zeros(1).expand(4))
    return model


@pytest.mark.parametrize("name", UNSEEN)
def test_the_test_piece_shows_a_change_that_the_code_does_not(stand_ins, monkeypatch, name):
    """The decoder is then as if the test piece had not been: each unit after it comes out as on ComfyUI alone."""
    changed, body = UNSEEN[name]
    made = module(monkeypatch, {name: body}, HELPERS, RAISES)
    census(vae(made, name))  # a case that this check learns to turn down belongs in the table above
    with torch.inference_mode():  # as ComfyUI loads a VAE and decodes
        driver, alone = _with_child(made, name), _with_child(made, name)
        with pytest.raises(Changed, match=f"changed its own {changed} while"):
            decode_here(driver, MULTIDIM, torch.ones(2))
        for unit in torch.randn(3, 2, generator=torch.Generator().manual_seed(1)):
            assert torch.equal(driver.first_stage_model.decode(unit), alone.first_stage_model.decode(unit))


def test_a_decoder_that_only_reads_is_the_same_object_after_the_test_piece(stand_ins, monkeypatch):
    made = module(monkeypatch, {"reads": "return self.blocks[0](x) + self.counter"})
    model = _with_child(made, "reads")
    held = [*model.first_stage_model.buffers(), *model.first_stage_model.parameters()]
    with torch.inference_mode():
        assert torch.equal(decode_here(model, MULTIDIM, torch.ones(2)), model.first_stage_model.decode(torch.ones(2)))
    now = [*model.first_stage_model.buffers(), *model.first_stage_model.parameters()]
    assert len(now) == len(held) and all(new is old for new, old in zip(now, held, strict=True))


def _weight(change):
    """A change of where the weight lies or how it is read. The memory itself stays as it is, but for ``flip``."""
    return lambda block: setattr(block.weight, "data", change(block.weight.data))


CHANGES = [  # what no decoder above does: each is made on the module itself, and the name says where
    ("buffer counter", lambda block: block.register_buffer("counter", torch.ones(2))),
    ("buffer counter", lambda block: block.register_buffer("counter", block.counter.view(torch.int32))),
    ("buffer counter", lambda block: block.register_buffer("counter", torch.zeros(2).to_sparse())),
    ("buffer extra", lambda block: block.register_buffer("extra", torch.ones(2))),
    ("buffer unset", lambda block: block.unset.zero_()),
    ("weight weight", _weight(lambda held: held.flip(0))),
    ("weight weight", _weight(lambda held: held.t())),
    ("weight weight", _weight(lambda held: held.reshape(4))),
    ("weight weight", _weight(lambda held: held.as_strided((2, 2), (2, 1), 2))),
    ("part blocks", lambda block: block.add_module("blocks", torch.nn.ModuleList())),
    ("part extra", lambda block: block.add_module("extra", torch.nn.Identity())),
    ("order of the parts of the decoder", lambda block: block._modules.update(blocks=block._modules.pop("blocks"))),
]


@pytest.mark.parametrize("what,change", CHANGES)
@pytest.mark.parametrize("fails", [False, True])
def test_every_part_buffer_and_weight_comes_back_also_after_an_error(monkeypatch, what, change, fails):
    block = module(monkeypatch, {"any": "return x"}).Base()
    block.weight.data = torch.arange(6.0).reshape(3, 2)[:2]
    block.register_buffer("unset", torch.full((2,), float("nan")))
    block.last = torch.nn.Identity()
    parts = list(block.named_children())
    before = {name: (held, held.detach().clone()) for name, held in block.state_dict(keep_vars=True).items()}
    with pytest.raises(ZeroDivisionError if fails else Changed, match=None if fails else f"its own {what} while"), decoder_kept(block, "a unit"):
        change(block)
        assert not fails or 1 / 0
    after = block.state_dict(keep_vars=True)
    assert list(after) == list(before) and list(block.named_children()) == parts
    assert all(after[name] is held and torch.allclose(held, values, 0, 0, equal_nan=True) for name, (held, values) in before.items())


def test_buffers_from_inference_mode_come_back_in_a_decode_outside_it(monkeypatch):
    """ComfyUI's nodes load a VAE in that mode, and a custom node may decode with it in another. Outside the mode torch
    writes the first of them and raises, so the second one would stay as the decoder left it."""
    with torch.inference_mode():
        block = module(monkeypatch, {"any": "return x"}).Base()
        block.register_buffer("second", torch.zeros(2))
    with pytest.raises(Changed, match="buffer counter"), decoder_kept(block, "a unit"), torch.inference_mode():
        block.counter.add_(1)
        block.second.add_(1)
    assert (block.counter.tolist(), block.second.tolist()) == ([0, 0], [0, 0])


def test_a_change_that_cannot_be_undone_is_told_and_is_no_error(monkeypatch):
    block = module(monkeypatch, {"any": "return x"}).Base()
    told = None
    try:
        with decoder_kept(block, "a unit"):
            block.counter.untyped_storage().resize_(0)
    except Exception as exc:
        told = exc.with_traceback(None)
    del block.counter  # a report of a failure would print it, and its memory is gone
    assert isinstance(told, Changed) and "buffer counter" in str(told)


def _anew(block, name):
    block.register_parameter(name, torch.nn.Parameter(getattr(block, name).detach().clone()))


MOVES = {  # as ComfyUI moves a weight: new memory for the same object, or a new object; and a buffer
    "weight weight": lambda block: setattr(block.weight, "data", block.weight.data.clone()),
    "weight weight, anew": lambda block: _anew(block, "weight"),
    "weight weight, in other order": lambda block: setattr(block.weight, "data", block.weight.data.t().contiguous().t()),
    "buffer shared": lambda block: block.register_buffer("shared", block.shared.contiguous()),
}


OWN = {  # what the decoder changes itself in the same time: beside a moved weight, and in the same module's weights
    "buffer counter": lambda block: block.counter.add_(1),
    "weight scale": lambda block: setattr(block.scale, "data", block.scale.data.half()),
}


@pytest.mark.parametrize("what", MOVES)
@pytest.mark.parametrize("own", [None, *OWN])
def test_what_comfyui_moved_stays_there_and_only_the_decoders_own_change_is_undone(monkeypatch, what, own):
    """To put a moved weight back would take the memory that ComfyUI has just made free."""
    block = module(monkeypatch, {"any": "return x"}).Base()
    block.weight.data = torch.arange(4.0).reshape(2, 2)
    block.register_parameter("scale", torch.nn.Parameter(torch.ones(2)))
    block.register_buffer("shared", torch.ones(1).expand(4))
    values = {name: held.detach().clone() for name, held in block.state_dict().items()}
    said = f"the decoder changed its own {own}" if own else f"the decoder's {what.split(',')[0]} was moved in memory"
    with pytest.raises(Changed, match=said), decoder_kept(block, "a unit"):
        MOVES[what](block)
        moved = {name: (held, held.data_ptr()) for name, held in block.state_dict(keep_vars=True).items()}
        if own:
            OWN[own](block)
    after = block.state_dict(keep_vars=True)
    assert all(after[name] is held and held.data_ptr() == place for name, (held, place) in moved.items())
    assert all(after[name].dtype == values[name].dtype and torch.equal(after[name], values[name]) for name in values)
