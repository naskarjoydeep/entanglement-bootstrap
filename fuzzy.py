"""Fuzzy-sphere engine for the entanglement-bootstrap reconstruction of CFT data.

N fermions with two (or more) flavours fill the N orbitals of the lowest Landau level on a sphere around a monopole.
The code builds the Fock bases, Hamiltonians, density modes and angular-momentum ladders, and diagonalizes in fixed
(L_z, Z2, parity) sectors. The reconstruction itself (caps, D_rec, OPE estimators) is in bootstrap.py, the DMRG
code in dmrg.py, and each model has its own file.

Contents, in order:
  the store, sections and the command line;
  Wigner symbols, Haldane pseudopotentials, fast Fock bases and operators, sector diagonalization (fs/);
  sections: the twisted Ising engine (twist), whose untwisted case alpha = 0 the DMRG code uses, and the O(N)
  vector models of Guo et al. (onmodel), on which the O(2), O(3) and free-scalar models are built.
"""

# ====================================================================================================
# Infrastructure: the data store, sections and the command line
# ====================================================================================================
import os
import sys
import json
import time
import types
import functools
import tempfile
import fcntl
import base64

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, 'work')          # git-ignored mirror of the research tree, see Store
fuzzy = sys.modules[__name__]              # sections in this file refer to the engine as fuzzy, like the others
TEXT = ('.json', '.csv', '.txt', '.md', '.tex')


def work_file(rel):
    """Where the research file rel (a path relative to the research tree) lives in the work tree.

    Every section's __file__ is the work-tree path of the script it came from, so the paths a script builds from
    its own location (HERE, data/, ../examples/...) land in the work tree, exactly as in the research tree."""
    return os.path.join(WORK, rel)


def _same_npz(path, stored):
    """Whether the arrays of an .npz file equal those of a stored one (np.savez stamps the time, so bytes differ)."""
    import io
    import numpy as np
    a, b = np.load(path, allow_pickle=True), np.load(io.BytesIO(base64.b64decode(stored['__base64__'])), allow_pickle=True)
    return sorted(a.files) == sorted(b.files) and all(np.array_equal(a[f], b[f]) for f in a.files)


def _model_files():
    return sorted(os.path.join(ROOT, f) for f in os.listdir(ROOT)
                  if f.endswith('.json') and os.path.exists(os.path.join(ROOT, f[:-5] + '.py')))


class Store:
    """All stored results, one JSON file per model (ising.json, o2.json, ...), next to the model's .py file.

    Each file maps research paths (eb_drec/data/ope_gs_N10_xz.json, ...) to their contents: a .json path holds the
    JSON object, any other text file (.csv, .txt, .md, .tex) holds the text, and a few small .npz files that a table
    is computed from (the reduced matrices of the long DMRG runs) are held byte for byte as base64. Before a step runs, every stored file
    is written into work/, so the original scripts read and write the paths they always used. After the step, the
    text files it created or changed in work/ are folded back: into the JSON file that already holds the path, or
    else into the JSON file of the model being run. Binary intermediates (.npz caches, DMRG states) stay in work/,
    which git ignores, and are rebuilt by the steps that make them."""

    def __init__(self):
        self.target = os.environ.get('FUZZY_TARGET')
        self._data, self._where = None, None

    def _load(self):
        if self._data is None:
            self._data, self._where = {}, {}
            for f in _model_files():
                self._data[f] = json.load(open(f))
                for k in self._data[f]:
                    self._where[k] = f

    def get(self, k):
        self._load()
        return self._data[self._where[k]][k]

    def exists(self, k):
        self._load()
        return k in self._where

    def keys(self):
        self._load()
        return sorted(self._where)

    def materialize(self):
        """Write every stored file into the work tree, unless the copy there is newer than its JSON file."""
        self._load()
        for f, d in self._data.items():
            tf = os.path.getmtime(f)
            for k, v in d.items():
                p = work_file(k)
                if os.path.exists(p) and os.path.getmtime(p) >= tf:
                    continue
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if isinstance(v, dict) and '__base64__' in v:
                    with open(p, 'wb') as fh:
                        fh.write(base64.b64decode(v['__base64__']))
                    continue
                with open(p, 'w') as fh:
                    if k.endswith('.json'):
                        json.dump(v, fh, indent=1)
                    else:
                        fh.write(v)

    def harvest(self, since):
        """Fold the text files written into the work tree after time since back into the JSON files."""
        self._data = None
        self._load()          # read again: another run may have stored files since this one started
        new = {}
        for d, _, files in os.walk(WORK):
            for name in files:
                p = os.path.join(d, name)
                if os.path.getmtime(p) < since:
                    continue
                k = os.path.relpath(p, WORK).replace(os.sep, '/')
                if name.endswith(TEXT):
                    with open(p) as fh:
                        v = json.load(fh) if k.endswith('.json') else fh.read()
                    if k in self._where and self.get(k) == v:
                        continue      # unchanged, e.g. written into work/ by a concurrent run's materialize
                    new[k] = v
                elif name.endswith('.npz') and k in self._where and not _same_npz(p, self.get(k)):
                    with open(p, 'rb') as fh:
                        new[k] = {'__base64__': base64.b64encode(fh.read()).decode()}
        byfile = {}
        for k, v in new.items():
            f = self._where.get(k) or self.target
            if f is None:
                raise RuntimeError(f'no model file for new result {k}; run this step from its model file')
            byfile.setdefault(f, {})[k] = v
        for f, items in byfile.items():
            lock = os.path.join(tempfile.gettempdir(), 'eb_store_' + os.path.basename(f) + '.lock')
            with open(lock, 'w') as fl:
                fcntl.flock(fl, fcntl.LOCK_EX)
                d = json.load(open(f)) if os.path.exists(f) else {}
                d.update(items)
                tmp = f + '.tmp'
                with open(tmp, 'w') as fh:
                    json.dump(dict(sorted(d.items())), fh, indent=1)   # file names sorted; each file keeps its own key order
                os.replace(tmp, f)
                fcntl.flock(fl, fcntl.LOCK_UN)
            self._data[f] = d
            for k in items:
                self._where[k] = f
        return sorted(new)


store = Store()


class Namespace:
    """The names of a section. Like a module: setting an attribute (M.solve = patched) also rebinds the name for
    the section's own functions, and names the section imported from its file are reachable as attributes."""

    def __init__(self, names, file_globals):
        self.__dict__.update(names)
        cells = {}
        for v in names.values():
            fns = [v] if isinstance(v, types.FunctionType) else []
            if isinstance(v, type):
                for x in vars(v).values():
                    x = getattr(x, '__func__', x)
                    if isinstance(x, types.FunctionType):
                        fns.append(x)
            for f in fns:
                for name, c in zip(f.__code__.co_freevars, f.__closure__ or ()):
                    cells.setdefault(name, []).append(c)
        self.__dict__['_cells'], self.__dict__['_globals'] = cells, file_globals

    def __setattr__(self, k, v):
        self.__dict__[k] = v
        for c in self._cells.get(k, ()):
            c.cell_contents = v

    def __getattr__(self, k):
        if k in self.__dict__['_globals']:
            return self.__dict__['_globals'][k]
        raise AttributeError(k)


def namespace(names, file_globals):
    return Namespace(names, file_globals)


def section(fn):
    """A section holds one original script. Its body runs once, on first use, and its names are returned as a
    namespace, so sections never share global names."""
    cache = {}

    @functools.wraps(fn)
    def get():
        if 'ns' not in cache:
            cache['ns'] = fn()
        return cache['ns']
    return get


_models = {}


def model(name):
    """The sections of another model file, for example model('ising').ope_desc()."""
    import importlib.util
    if name not in _models:
        spec = importlib.util.spec_from_file_location('m_' + name, os.path.join(ROOT, name + '.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _models[name] = mod
    return _models[name]


def cli(file, steps, report=()):
    """python <model>.py <step> [args]: run one step of the model; 'report' runs the listed steps in turn."""
    store.target = os.path.splitext(os.path.abspath(file))[0] + '.json'
    os.environ['FUZZY_TARGET'] = store.target
    argv = sys.argv[1:]
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print((sys.modules['__main__'].__doc__ or '').strip() + '\n\nsteps:')
        for name, s in steps.items():
            doc = (s.__wrapped__.__doc__ or '').strip().splitlines()
            print(f'  {name:22s} {doc[0] if doc else ""}')
        if report:
            print(f'  {"report":22s} runs ' + '; '.join(' '.join(r) for r in report))
        return
    store.materialize()
    t0 = time.time()
    runs = list(report) if argv[0] == 'report' else [argv]
    for r in runs:
        if argv[0] == 'report':
            print(f'\n======== {" ".join(r)}', flush=True)
        sys.argv = list(r)
        steps[r[0]]().cli(list(r))
    changed = store.harvest(t0)
    if changed:
        print(f'\n[store] {len(changed)} result file(s) folded into the JSON store', flush=True)


# ----------------------------------------------------------------------------------------------------
# from fs/wigner.py
"""Exact Wigner 3j / 6j symbols, memoized, returned as floats.

Half-integer arguments are passed around as ``Fraction`` or float; internally we use
sympy's exact rationals so that no precision is lost in the 3j recursion, which matters
because ``haldane_V`` sums many near-cancelling terms.
"""
from fractions import Fraction
from functools import lru_cache

from sympy import Rational
from sympy.physics.wigner import wigner_3j as _w3j, wigner_6j as _w6j


def _rat(x):
    """Coerce a half-integer to an exact sympy Rational."""
    fr = Fraction(x).limit_denominator(2)
    return Rational(fr.numerator, fr.denominator)


@lru_cache(maxsize=None)
def _w3j_cached(j1, j2, j3, m1, m2, m3):
    return float(_w3j(*(_rat(v) for v in (j1, j2, j3, m1, m2, m3))))


@lru_cache(maxsize=None)
def _w6j_cached(j1, j2, j3, j4, j5, j6):
    return float(_w6j(*(_rat(v) for v in (j1, j2, j3, j4, j5, j6))))


def w3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol as a float, with the usual selection rules applied first."""
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if abs(m1 + m2 + m3) > 1e-12:
        return 0.0
    if not (abs(j1 - j2) - 1e-12 <= j3 <= j1 + j2 + 1e-12):
        return 0.0
    return _w3j_cached(j1, j2, j3, m1, m2, m3)


def w6j(j1, j2, j3, j4, j5, j6):
    """Wigner 6j symbol as a float."""
    return _w6j_cached(j1, j2, j3, j4, j5, j6)


# ----------------------------------------------------------------------------------------------------
# from fs/pseudo.py
"""Haldane pseudopotentials on the sphere and the four-index interaction tensor.

Conventions follow 2210.13482 Eq. (15) and Appendix A:

    V_{m1 m2 m3 m4} = sum_l V_l (2L+1) 3j(s,s,L; m1,m2,-m1-m2) 3j(s,s,L; m4,m3,-m3-m4)

with ``L = 2s - l`` the *total* pair angular momentum and ``l`` the Haldane relative
index, so ``V_0`` is the closest-approach channel.
"""
import numpy as np

# was: from .wigner import w3j


def haldane_V(s, Vl):
    """Dense interaction tensor ``V[a1,a2,a3,a4]`` in orbital indices ``a = m + s``.

    Parameters
    ----------
    s : float
        Monopole strength; the LLL holds ``2s+1`` orbitals.
    Vl : sequence of float
        Haldane pseudopotentials ``V_0, V_1, ...`` (relative-angular-momentum index).

    Returns
    -------
    ndarray, shape (2s+1,)*4
        Zero wherever ``m1 + m2 != m3 + m4``.
    """
    norb = int(round(2 * s)) + 1
    ms = np.array([a - s for a in range(norb)])
    V = np.zeros((norb,) * 4)

    # Pair-channel form factors  F_L[a1,a2] = 3j(s,s,L; m1,m2,-m1-m2)
    chans = []
    for l, vl in enumerate(Vl):
        if vl == 0.0:
            continue
        L = 2 * s - l
        if L < 0:
            continue
        F = np.zeros((norb, norb))
        for a1 in range(norb):
            for a2 in range(norb):
                F[a1, a2] = w3j(s, s, L, ms[a1], ms[a2], -(ms[a1] + ms[a2]))
        chans.append((vl * (2 * L + 1), F))

    for weight, F in chans:
        # V += weight * F[a1,a2] * F[a4,a3]; the delta on m-sums is automatic because
        # both 3j's carry the same third magnetic index only when m1+m2 == m3+m4.
        V += weight * np.einsum("ij,lk->ijkl", F, F)

    # Enforce the momentum delta explicitly (kills numerically tiny off-shell leakage).
    tot_in = ms[:, None] + ms[None, :]
    mask = np.abs(tot_in[:, :, None, None] - tot_in[None, None, :, :].transpose(0, 1, 2, 3)) < 1e-9
    # careful: axes are (a1,a2,a3,a4) with in-pair (a3,a4) -> m3+m4
    m34 = ms[:, None] + ms[None, :]
    mask = np.abs(tot_in[:, :, None, None] - m34[None, None, :, :]) < 1e-9
    V *= mask
    return V


def pseudopotentials_from_realspace(s, g0, g1):
    """``(V_0, V_1)`` for the ultralocal real-space interaction ``g0 d(W) + g1 grad^2 d(W)``.

    2210.13482 Eqs. (A9), (A11).  Note both terms feed ``V_0`` while only the
    ``grad^2 delta`` term feeds ``V_1``.
    """
    V0 = g0 * (2 * s + 1) ** 2 / (4 * s + 1) - g1 * s * (2 * s + 1) ** 2 / (4 * s + 1)
    V1 = g1 * s * (2 * s + 1) ** 2 / (4 * s - 1)
    return V0, V1


# ----------------------------------------------------------------------------------------------------
# from fs/fockfast.py
"""Vectorized Fock-space enumeration and operator application.

Two things make the difference between N <= 12 and N = 14:

1. **Enumeration by sector.**  Iterating ``combinations(2N, N)`` and filtering on ``M``
   costs C(32,16) = 6e8 Python steps at N=16.  Here the basis is built orbital by
   orbital with pruning on both particle number and residual ``M``, so only states in
   the target sector are ever materialized.

2. **Vectorized ladder operators.**  All bit twiddling is done on the whole ``states``
   array at once (``np.bitwise_count`` for the Jordan-Wigner sign, ``np.searchsorted``
   for the index lookup), which removes the per-state Python loop entirely.
"""
import numpy as np

ONE = np.int64(1)


def enumerate_sector(norb, ne, M, fixed=None):
    """All bitmasks over ``2*norb`` modes with ``ne`` particles and ``sum_a a*n_a == M``.

    Mode ``k = 2*a + t``; the two bits of orbital ``a`` are ``2a`` (up) and ``2a+1`` (down).

    ``fixed`` is an optional ``{mode: 0 or 1}`` constraint, used for the ``h_d -> infinity``
    magnetic line defect: pinning the ``m = +-s`` orbitals to spin down restricts the
    Hilbert space *before* enumeration, so the defect problem is strictly smaller than the
    bulk one rather than larger (2308.01903 Supp. Note 6).
    """
    fixed = fixed or {}
    # cumulative bounds on what orbitals a..norb-1 can still contribute
    suffix_min = np.zeros(norb + 1, dtype=np.int64)   # min M from placing p particles
    cur = {(0, 0): np.zeros(1, dtype=np.int64)}
    for a in range(norb):
        rem = norb - 1 - a                            # orbitals strictly after a
        # which of the four occupation patterns of orbital `a` are allowed?
        allowed = []
        for bits, dn, dm in ((0, 0, 0), (1, 1, a), (2, 1, a), (3, 2, 2 * a)):
            up_occ, dn_occ = bits & 1, (bits >> 1) & 1
            if fixed.get(2 * a) is not None and up_occ != fixed[2 * a]:
                continue
            if fixed.get(2 * a + 1) is not None and dn_occ != fixed[2 * a + 1]:
                continue
            allowed.append((bits, dn, dm))
        nxt = {}
        for (n, m), arr in cur.items():
            for bits, dn, dm in allowed:
                n2, m2 = n + dn, m + dm
                if n2 > ne or m2 > M:
                    continue
                need = ne - n2
                cap = sum(2 - sum(1 for t in (0, 1) if fixed.get(2 * b + t) == 0)
                          for b in range(a + 1, norb)) if fixed else 2 * rem
                if need > cap:
                    continue
                # cheapest / dearest way to place `need` particles in orbitals a+1..norb-1
                lo, hi, left = 0, 0, need
                for b in range(a + 1, norb):
                    take = min(2, left)
                    lo += take * b
                    left -= take
                    if left == 0:
                        break
                left = need
                for b in range(norb - 1, a, -1):
                    take = min(2, left)
                    hi += take * b
                    left -= take
                    if left == 0:
                        break
                if m2 + lo > M or m2 + hi < M:
                    continue
                key = (n2, m2)
                new = arr + np.int64(bits << (2 * a))
                if key in nxt:
                    nxt[key].append(new)
                else:
                    nxt[key] = [new]
        cur = {k: (v[0] if len(v) == 1 else np.concatenate(v)) for k, v in nxt.items()}
    out = cur.get((ne, M), np.zeros(0, dtype=np.int64))
    out.sort()
    return out


class FastBasis:
    """Sorted bitmask array for one ``(ne, M)`` sector, with vectorized lookup."""

    def __init__(self, s, ne, M, fixed=None):
        self.s = s
        self.norb = int(round(2 * s)) + 1
        self.nmode = 2 * self.norb
        self.ne = ne
        self.M = M
        self.fixed = fixed or {}
        self.states = enumerate_sector(self.norb, ne, M, fixed=self.fixed)
        self.dim = len(self.states)

    @property
    def lz(self):
        return self.M - self.s * self.ne

    @staticmethod
    def mode(a, t):
        return 2 * a + t

    def lookup(self, masks, valid=None):
        """Vectorized mask -> index.  Returns ``(idx, found)``."""
        pos = np.searchsorted(self.states, masks)
        pos_c = np.clip(pos, 0, max(self.dim - 1, 0))
        found = (pos < self.dim) & (self.states[pos_c] == masks)
        if valid is not None:
            found &= valid
        return pos_c, found

    def __repr__(self):
        return (f"FastBasis(s={self.s}, norb={self.norb}, ne={self.ne}, M={self.M}, "
                f"Lz={self.lz:g}, dim={self.dim})")


if hasattr(np, "bitwise_count"):
    def popcount(x):
        """Population count as **int64**.

        ``np.bitwise_count`` returns ``uint8``; doing signed arithmetic on that result
        silently wraps (``1 - 2*1 == 255``), so every caller must widen first.
        """
        return np.bitwise_count(x).astype(np.int64)
else:
    # numpy < 2.0 has no bitwise_count.  SWAR popcount on int64, same int64 contract.
    _M1 = np.int64(0x5555555555555555)
    _M2 = np.int64(0x3333333333333333)
    _M4 = np.int64(0x0F0F0F0F0F0F0F0F)

    def popcount(x):
        """Population count as **int64** (SWAR fallback for numpy < 2.0)."""
        v = np.asarray(x, dtype=np.int64).copy()
        v -= (v >> np.int64(1)) & _M1
        v = (v & _M2) + ((v >> np.int64(2)) & _M2)
        v = (v + (v >> np.int64(4))) & _M4
        return (v * np.int64(0x0101010101010101)) >> np.int64(56)


def _sign_below(masks, k):
    """(-1)^{# occupied modes below k}, vectorized."""
    if k == 0:
        return np.ones(len(masks), dtype=np.int64)
    low = masks & np.int64((1 << k) - 1)
    return 1 - 2 * (popcount(low) & 1)


def apply_ladder_vec(masks, ops):
    """Apply ``ops = [(kind, k), ...]`` right-to-left to every mask at once.

    ``kind`` is ``'c'`` (annihilate) or ``'d'`` (create).  Returns
    ``(new_masks, sign, alive)``.
    """
    m = masks.copy()
    sgn = np.ones(len(masks), dtype=np.int64)
    alive = np.ones(len(masks), dtype=bool)
    for kind, k in reversed(ops):
        bit = ((m >> np.int64(k)) & ONE).astype(bool)
        alive &= bit if kind == "c" else ~bit
        if not alive.any():
            return m, sgn, alive
        s = _sign_below(m, k)
        sgn = np.where(alive, sgn * s, sgn)
        flip = np.where(alive, m ^ (ONE << np.int64(k)), m)
        m = flip
    return m, sgn, alive


# ----------------------------------------------------------------------------------------------------
# from fs/opsfast.py
"""Vectorized operator builders on a :class:`~fs.fockfast.FastBasis`.

Same physics as ``fs.operators``, but every operator is assembled by looping over
*orbital quartets* (O(norb^3) of them after momentum conservation) with a single
vectorized pass over the whole basis inside, instead of looping over basis states in
Python.  At N=12 this is ~50x faster; it is what makes N=14 reachable.

The two discrete symmetries have closed-form Jordan-Wigner signs, verified against the
reference implementation in ``fs.operators`` (see ``tests/test_fast.py``):

    sign(Z2) = (-1)^{# doubly occupied orbitals}
    sign(P)  = (-1)^{sum_{k in occ} k + n_up + # doubly occupied orbitals}

The Z2 result follows because the spin flip ``k -> k^1`` is order preserving except on
doubly occupied orbitals, each of which contributes exactly one inversion.  For P one
additionally uses that ``c_{k}`` acting on the filled state sees exactly ``k`` occupied
modes below it.
"""
import numpy as np
import scipy.sparse as sp

# was: from .fockfast import FastBasis, apply_ladder_vec, popcount, ONE
# was: from .pseudo import haldane_V

UP, DN = 0, 1
_MASK_UP = np.int64(int("01" * 31, 2))     # even bit positions = up modes


def _momentum_quartets(norb, V, tol=1e-14):
    """Yield ``(a1, a2, a3, a4, V)`` with ``|V| > tol`` (momentum already enforced)."""
    out = []
    for a1 in range(norb):
        for a2 in range(norb):
            tot = a1 + a2
            for a3 in range(norb):
                a4 = tot - a3
                if not (0 <= a4 < norb):
                    continue
                v = V[a1, a2, a3, a4]
                if abs(v) > tol:
                    out.append((a1, a2, a3, a4, float(v)))
    return out


class _Accum:
    """COO triplet accumulator.

    ``flush_every=None`` (the default for the Hamiltonian) collects every triplet and
    does a **single** COO->CSR conversion at the end.  That matters at large N: each
    intermediate ``csr + csr`` allocates a fresh matrix of the combined size, so
    flushing k times costs ~2x peak memory on a multi-GB matrix.
    """

    def __init__(self, shape, flush_every=None):
        self.shape = shape
        self.flush_every = flush_every
        self._r, self._c, self._v = [], [], []
        self._n = 0
        self.mat = sp.csr_matrix(shape)

    def add(self, rows, cols, vals):
        if len(rows) == 0:
            return
        self._r.append(rows.astype(np.int32, copy=False))
        self._c.append(cols.astype(np.int32, copy=False))
        self._v.append(vals.astype(np.float64, copy=False))
        self._n += len(rows)
        if self.flush_every is not None and self._n >= self.flush_every:
            self.flush()

    def flush(self):
        if not self._r:
            return
        r = np.concatenate(self._r); self._r = []
        c = np.concatenate(self._c); self._c = []
        v = np.concatenate(self._v); self._v = []
        self._n = 0
        block = sp.coo_matrix((v, (r, c)), shape=self.shape).tocsr()
        del r, c, v
        self.mat = block if self.mat.nnz == 0 else (self.mat + block)

    def result(self):
        self.flush()
        self.mat.sum_duplicates()
        return self.mat


def build_hamiltonian_fast(basis, Vl, h, V=None, verbose=False, symmetrize=None):
    """``H_int + H_t`` as an explicit CSR matrix, vectorized.

    ``symmetrize`` averages with the transpose to scrub round-off asymmetry.  It doubles
    peak memory, so it defaults to on only below 300k basis states; the construction is
    symmetric by exact arithmetic anyway (asserted in the tests), the averaging just
    removes ~1e-15 noise.
    """
    if symmetrize is None:
        symmetrize = basis.dim < 300_000
    if V is None:
        V = haldane_V(basis.s, Vl)
    quartets = _momentum_quartets(basis.norb, V)
    if verbose:
        print(f"    {len(quartets)} momentum-conserving quartets")
    acc = _Accum((basis.dim, basis.dim))
    st = basis.states
    col = np.arange(basis.dim, dtype=np.int32)

    for (a1, a2, a3, a4, v) in quartets:
        ops = [("d", FastBasis.mode(a1, UP)), ("d", FastBasis.mode(a2, DN)),
               ("c", FastBasis.mode(a3, DN)), ("c", FastBasis.mode(a4, UP))]
        new, sgn, alive = apply_ladder_vec(st, ops)
        if not alive.any():
            continue
        idx, found = basis.lookup(new, alive)
        if not found.any():
            continue
        acc.add(idx[found], col[found], 2.0 * v * sgn[found])

    for a in range(basis.norb):
        for (kd, ka) in ((FastBasis.mode(a, UP), FastBasis.mode(a, DN)),
                         (FastBasis.mode(a, DN), FastBasis.mode(a, UP))):
            new, sgn, alive = apply_ladder_vec(st, [("d", kd), ("c", ka)])
            if not alive.any():
                continue
            idx, found = basis.lookup(new, alive)
            if not found.any():
                continue
            acc.add(idx[found], col[found], -h * sgn[found].astype(np.float64))

    H = acc.result()
    if symmetrize:
        H = ((H + H.T) * 0.5).tocsr()
    return H


def build_bilinear_fast(basis_from, basis_to, pairs):
    """``sum over (a1, t1, a2, t2, coef) of coef * c^dag_{a1,t1} c_{a2,t2}``, vectorized."""
    acc = _Accum((basis_to.dim, basis_from.dim))
    st = basis_from.states
    col = np.arange(basis_from.dim, dtype=np.int32)
    for (a1, t1, a2, t2, coef) in pairs:
        if coef == 0.0:
            continue
        new, sgn, alive = apply_ladder_vec(
            st, [("d", FastBasis.mode(a1, t1)), ("c", FastBasis.mode(a2, t2))])
        if not alive.any():
            continue
        idx, found = basis_to.lookup(new, alive)
        if not found.any():
            continue
        acc.add(idx[found], col[found], coef * sgn[found].astype(np.float64))
    return acc.result()


def build_jplus_fast(basis_from, basis_to):
    s = basis_from.s
    pairs = []
    for a in range(basis_from.norb - 1):
        m = a - s
        amp = float(np.sqrt((s - m) * (s + m + 1)))
        for t in (UP, DN):
            pairs.append((a + 1, t, a, t, amp))
    return build_bilinear_fast(basis_from, basis_to, pairs)


def _n_double(states):
    return popcount((states & (states >> ONE)) & _MASK_UP)


def _sum_k(states):
    """sum of occupied mode indices, vectorized over a 64-bit mask array."""
    tot = np.zeros(len(states), dtype=np.int64)
    for k in range(64):
        bit = (states >> np.int64(k)) & ONE
        if not bit.any():
            continue
        tot += np.int64(k) * bit
    return tot


def build_spinflip_fast(basis):
    st = basis.states
    up = st & _MASK_UP
    dn = st & ~_MASK_UP
    new = (up << ONE) | (dn >> ONE)
    sgn = (1 - 2 * (_n_double(st) & 1)).astype(np.float64)
    idx, found = basis.lookup(new)
    assert found.all(), "Z2 image left the sector"
    return sp.csr_matrix((sgn, (idx, np.arange(basis.dim))), shape=(basis.dim,) * 2)


def build_parity_fast(basis):
    st = basis.states
    full = np.int64((1 << basis.nmode) - 1)
    holes = (~st) & full
    up = holes & _MASK_UP
    dn = holes & ~_MASK_UP
    new = (up << ONE) | (dn >> ONE)          # particle-hole, then spin flip
    expo = (_sum_k(st) + popcount(st & _MASK_UP) + _n_double(st)) & 1
    sgn = (1 - 2 * expo).astype(np.float64)
    idx, found = basis.lookup(new)
    assert found.all(), "parity image left the sector"
    return sp.csr_matrix((sgn, (idx, np.arange(basis.dim))), shape=(basis.dim,) * 2)


def build_density_mode_fast(basis_from, basis_to, l, mm, spin_matrix):
    """``n^A_{l,m}`` between two sectors (see ``fs.operators.build_density_mode``)."""
    pass   # was: from .wigner import w3j
    s = basis_from.s
    norb = basis_from.norb
    Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0)
    A = np.asarray(spin_matrix, dtype=float)
    pairs = []
    for a1 in range(norb):
        m1 = a1 - s
        for a2 in range(norb):
            m2 = a2 - s
            if abs((m1 - m2) - mm) > 1e-9:
                continue
            c = Nsl * ((-1.0) ** (s - m1)) * np.sqrt(2 * l + 1) * w3j(s, s, l, m1, -m2, -mm)
            if abs(c) < 1e-14:
                continue
            for t in (UP, DN):
                for tp in (UP, DN):
                    if A[t, tp] != 0.0:
                        pairs.append((a1, t, a2, tp, c * A[t, tp]))
    return build_bilinear_fast(basis_from, basis_to, pairs)


# ----------------------------------------------------------------------------------------------------
# from fs/spectrum.py
"""Diagonalize the fuzzy-sphere Hamiltonian and label states by (Delta, l, Z2, P)."""
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# was: from .fockfast import FastBasis
# was: from .opsfast import ( build_hamiltonian_fast, build_jplus_fast, build_spinflip_fast, build_parity_fast, )
# was: from .pseudo import haldane_V


@dataclass
class Spectrum:
    N: int
    Vl: tuple
    h: float
    energies: np.ndarray          # raw eigenvalues, L_z = 0 sector
    ell: np.ndarray               # SO(3) spin, from ||J_+ psi||^2 = l(l+1)
    z2: np.ndarray               # +-1
    parity: np.ndarray           # +-1
    ell_res: np.ndarray          # |l(l+1) - round| residual, a quality flag
    z2_res: np.ndarray
    parity_res: np.ndarray
    vectors: np.ndarray = field(default=None, repr=False)
    basis: object = field(default=None, repr=False)

    # --- calibration -------------------------------------------------------
    def calibrate(self, target=("T", 3.0)):
        """Rescale so that a chosen reference state sits at its CFT dimension.

        Default: the lowest ``(Z2=+1, P=+1, l=2)`` state is the stress tensor,
        ``Delta_T = 3`` exactly (2210.13482 Sec. IV).
        """
        name, delta = target
        if name == "T":
            sel = (self.z2 > 0) & (self.parity > 0) & (self.ell == 2)
        elif name == "sigma":
            sel = (self.z2 < 0) & (self.ell == 0)
        else:
            raise ValueError(name)
        idx = np.argmin(np.where(sel, self.energies, np.inf))
        gap = self.energies[idx] - self.energies[0]
        if gap <= 0:
            raise RuntimeError("degenerate/inverted reference state; check the tuning")
        return (self.energies - self.energies[0]) * delta / gap, idx

    def table(self, target=("T", 3.0), dmax=None):
        """Rows of ``(Delta, l, Z2, P)`` sorted by dimension."""
        dims, _ = self.calibrate(target)
        rows = []
        for i in range(len(dims)):
            if dmax is not None and dims[i] > dmax:
                continue
            rows.append(dict(idx=int(i), Delta=float(dims[i]), l=int(self.ell[i]),
                             Z2=int(self.z2[i]), P=int(self.parity[i]),
                             ell_res=float(self.ell_res[i]),
                             z2_res=float(self.z2_res[i]),
                             P_res=float(self.parity_res[i])))
        return rows


def _labels_from_operator(Op, vecs):
    """Expectation values of a symmetry operator, rounded to +-1, plus the residual."""
    proj = vecs.T @ (Op @ vecs)
    diag = np.diag(proj).real
    lab = np.where(diag >= 0, 1, -1)
    return lab, np.abs(np.abs(diag) - 1.0)


def solve(N, Vl=(4.75, 1.0), h=3.16, nev=100, verbose=True, full_threshold=6000,
          eig_tol=0.0):
    """Diagonalize the ``L_z = 0`` sector at half filling and label the states.

    Parameters
    ----------
    N : int
        Number of electrons = number of LLL orbitals = 2s+1.
    Vl, h : Haldane pseudopotentials and transverse field.
    nev : int
        Number of low-lying eigenpairs to keep.
    """
    s = (N - 1) / 2
    M0 = N * (N - 1) // 2                      # L_z = 0
    t0 = time.time()
    b0 = FastBasis(s, N, M0)
    b1 = FastBasis(s, N, M0 + 1)               # L_z = +1, for J_+
    if verbose:
        print(f"[N={N}] s={s}  dim(Lz=0)={b0.dim:,}  dim(Lz=1)={b1.dim:,}")

    V = haldane_V(s, Vl)
    H = build_hamiltonian_fast(b0, Vl, h, V=V)
    if verbose:
        print(f"[N={N}] H nnz={H.nnz:,}  built in {time.time()-t0:.1f}s")

    t1 = time.time()
    if b0.dim <= full_threshold:
        w, v = np.linalg.eigh(H.toarray())
        w, v = w[:nev], v[:, :nev]
    else:
        k = min(nev, b0.dim - 2)
        w, v = spla.eigsh(H, k=k, which="SA", tol=eig_tol)
        order = np.argsort(w)
        w, v = w[order], v[:, order]
    if verbose:
        print(f"[N={N}] {len(w)} eigenpairs in {time.time()-t1:.1f}s")

    Jp = build_jplus_fast(b0, b1)
    jj = np.einsum("ij,ij->j", Jp @ v, Jp @ v)          # ||J_+ psi||^2 = l(l+1)
    ell_f = (-1 + np.sqrt(1 + 4 * np.maximum(jj, 0))) / 2
    ell = np.rint(ell_f).astype(int)
    ell_res = np.abs(ell_f - ell)

    Z2 = build_spinflip_fast(b0)
    z2, z2_res = _labels_from_operator(Z2, v)
    P = build_parity_fast(b0)
    par, par_res = _labels_from_operator(P, v)

    return Spectrum(N=N, Vl=tuple(Vl), h=h, energies=w, ell=ell, z2=z2, parity=par,
                    ell_res=ell_res, z2_res=z2_res, parity_res=par_res,
                    vectors=v, basis=b0)


# ====================================================================================================
# Sections
# ====================================================================================================


@section
def twist():
    """Z2 monodromy (twist) line defect of the 3d Ising CFT on the fuzzy sphere.

Construction.  Work in the x-basis psi_pm = (psi_up +- psi_dn)/sqrt2, where the Ising Z2
acts as psi_- -> -psi_-.  A straight line defect through the origin pierces the sphere at the
two poles.  Give psi_- (only) half a unit of Aharonov-Bohm flux through the poles: its LLL
orbitals become

    Phi~_m(theta, phi) = N_m e^{i m phi} cos^{s+m}(theta/2) sin^{s-m}(theta/2),
    m in {-s+1/2, ..., s-1/2}          (N-1 orbitals, regular at both poles)

while psi_+ keeps the usual m in {-s, ..., s}.  Every operator with an odd number of psi_-,
i.e. every Z2-odd operator, is then antiperiodic around the z axis: that is the twist.
The Hamiltonian is Z2-even, hence single-valued, and SO(3) breaks to U(1)_z (transverse spin).

Interaction.  The Ising interaction of 2210.13482 is ultralocal,
U = G0 delta + G1 grad^2 delta, so every matrix element is a single sphere integral of four
orbitals, done in closed form with Beta functions (valid for half-integer offsets).  In the
x-basis

    H = 1/2 sum W_{aa'bb'} V^{(aa'bb')}_{m1 m2 m3 m4} c+_{m1 a} c+_{m2 b} c_{m3 b'} c_{m4 a'}
        - h sum (n_+ - n_-),          W = 1 x 1 - X x X,  X = [[0,1],[1,0]]

(normal ordered, exactly as fs/on.py).  With the twist off this is the pipeline's Ising model
in a rotated basis; tests assert the spectra agree.

[research file: twist/twist.py]
    """
    import sys
    from math import lgamma, log, pi, exp
    import numpy as np
    import scipy.sparse as sp

    pass   # was: sys.path.insert(0, '<research tree>')
    _fs_fockfast = fuzzy; apply_ladder_vec = _fs_fockfast.apply_ladder_vec   # was: from fs.fockfast import apply_ladder_vec
    _fs_opsfast = fuzzy; _Accum = _fs_opsfast._Accum   # was: from fs.opsfast import _Accum


    # ----------------------------------------------------------------------------------------------
    # orbitals and closed-form integrals
    # ----------------------------------------------------------------------------------------------
    def orbital_ms(N, twisted):
        s = (N - 1) / 2
        if twisted:
            return [-s + 0.5 + j for j in range(N - 1)]
        return [-s + j for j in range(N)]


    def _lognorm(s, m):
        return 0.5 * (lgamma(2 * s + 2) - log(4 * pi) - lgamma(s + m + 1) - lgamma(s - m + 1))


    def _beta(x, y):
        return exp(lgamma(x) + lgamma(y) - lgamma(x + y))


    def four_orbital(s, m1, m2, m3, m4):
        """(I_delta, I_lap) for A = Phi*_{m1} Phi_{m4} (point a), B = Phi*_{m2} Phi_{m3} (point b).

        I_delta = int A B dOmega,  I_lap = int A lap(B) dOmega = -int grad A . grad B dOmega.
        Requires m1 + m2 = m3 + m4 (the phi integral); unit sphere.
        """
        if abs((m1 + m2) - (m3 + m4)) > 1e-9:
            return 0.0, 0.0
        lnN = _lognorm(s, m1) + _lognorm(s, m2) + _lognorm(s, m3) + _lognorm(s, m4)
        NN = exp(lnN)
        tot = m1 + m2 + m3 + m4
        P, Qq = 4 * s + tot, 4 * s - tot
        Idel = NN * 2 * pi * 2 * _beta(Qq / 2 + 1, P / 2 + 1)
        pA, qA, muA = 2 * s + m1 + m4, 2 * s - m1 - m4, m4 - m1
        pB, qB = 2 * s + m2 + m3, 2 * s - m2 - m3
        terms = 0.0
        c1 = qA * qB / 4
        if c1 != 0:
            terms += c1 * _beta(Qq / 2, P / 2 + 2)
        c2 = -(qA * pB + pA * qB) / 4
        if c2 != 0:
            terms += c2 * _beta(Qq / 2 + 1, P / 2 + 1)
        c3 = pA * pB / 4
        if c3 != 0:
            terms += c3 * _beta(Qq / 2 + 2, P / 2)
        c4 = muA * muA / 4
        if c4 != 0:
            terms += c4 * _beta(Qq / 2, P / 2)
        Ilap = -NN * 2 * pi * 2 * terms
        return Idel, Ilap


    def pair_pseudopotentials(N, G0, G1):
        """(V0, V1) of the untwisted interaction, from the 2x2 pair problem at M = 2s - 1."""
        s = (N - 1) / 2
        ms = orbital_ms(N, False)
        a, b = ms[-1], ms[-2]                      # m = s and s-1
        basis = [(a, b), (b, a)]
        M = np.zeros((2, 2))
        for i, (m1, m2) in enumerate(basis):
            for j, (m4, m3) in enumerate(basis):
                Id, Il = four_orbital(s, m1, m2, m3, m4)
                M[i, j] = G0 * Id + G1 * Il
        w = np.linalg.eigvalsh((M + M.T) / 2)
        return M, w


    def couplings_for(N, V0, V1):
        """(G0, G1) such that the untwisted pseudopotentials are (V0, V1).

        The delta term lives only in the l=0 (pair-symmetric-in-orbital, L = 2s) channel.  Channel
        identification: at M = 2s-1 the L = 2s pair state is (|s,s-1> + (-1)^? |s-1,s>)/sqrt2; we
        read V_l off the eigenvector overlap with the delta-only eigenvector.
        """
        Md, wd = pair_pseudopotentials(N, 1.0, 0.0)
        Ml, wl = pair_pseudopotentials(N, 0.0, 1.0)
        # eigenvector of the delta interaction with nonzero eigenvalue = the l=0 channel
        ev, U = np.linalg.eigh((Md + Md.T) / 2)
        u0 = U[:, np.argmax(np.abs(ev))]
        u1 = U[:, np.argmin(np.abs(ev))]
        V0d, V1d = u0 @ Md @ u0, u1 @ Md @ u1
        V0l, V1l = u0 @ Ml @ u0, u1 @ Ml @ u1
        A = np.array([[V0d, V0l], [V1d, V1l]])
        G0, G1 = np.linalg.solve(A, [V0, V1])
        return G0, G1, A


    # ----------------------------------------------------------------------------------------------
    # Fock space: + orbitals are modes 0..N-1, - orbitals are modes N..N+Nm-1
    # ----------------------------------------------------------------------------------------------
    class TwistBasis:
        def __init__(self, N, twisted, twoLz, z2):
            self.N, self.twisted = N, twisted
            self.s = (N - 1) / 2
            self.mp = orbital_ms(N, False)
            self.mm = orbital_ms(N, twisted)
            self.Np, self.Nm = len(self.mp), len(self.mm)
            self.twoLz, self.z2 = twoLz, z2
            # group subsets of each flavour by (count, 2*sum m)
            def groups(ms):
                g = {}
                n = len(ms)
                two = [int(round(2 * m)) for m in ms]
                for S in range(1 << n):
                    c = bin(S).count('1')
                    t = sum(two[i] for i in range(n) if S >> i & 1)
                    g.setdefault((c, t), []).append(S)
                return {k: np.array(v, dtype=np.int64) for k, v in g.items()}
            gp, gm = groups(self.mp), groups(self.mm)
            out = []
            for (cm, tm), Sm in gm.items():
                if (cm % 2 == 0) != (z2 == +1):
                    continue
                key = (N - cm, twoLz - tm)
                if key not in gp:
                    continue
                Sp = gp[key]
                out.append((Sp[None, :] | (Sm[:, None] << np.int64(self.Np))).ravel())
            self.states = np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)
            self.dim = len(self.states)

        def lookup(self, masks, valid):
            pos = np.searchsorted(self.states, masks)
            pc = np.clip(pos, 0, max(self.dim - 1, 0))
            found = (pos < self.dim) & (self.states[pc] == masks) & valid
            return pc, found


    W_TABLE = {  # (a, a', b, b') -> W,  flavours: 0 = '+', 1 = '-'
        (0, 0, 0, 0): 1.0, (0, 0, 1, 1): 1.0, (1, 1, 0, 0): 1.0, (1, 1, 1, 1): 1.0,
        (0, 1, 0, 1): -1.0, (0, 1, 1, 0): -1.0, (1, 0, 0, 1): -1.0, (1, 0, 1, 0): -1.0,
    }


    def interaction_terms(N, twisted, G0, G1, tol=1e-13):
        """List of (mode1, mode2, mode3, mode4, coeff) for c+_1 c+_2 c_3 c_4, coeff includes 1/2 W."""
        s = (N - 1) / 2
        ms = {0: orbital_ms(N, False), 1: orbital_ms(N, twisted)}
        off = {0: 0, 1: N}
        cache = {}
        terms = {}
        for (al, alp, be, bep), Wv in W_TABLE.items():
            for i1, m1 in enumerate(ms[al]):
                for i2, m2 in enumerate(ms[be]):
                    for i3, m3 in enumerate(ms[bep]):
                        m4 = m1 + m2 - m3
                        # find orbital index of m4 in flavour alp
                        j = m4 - ms[alp][0]
                        i4 = int(round(j))
                        if abs(j - i4) > 1e-9 or not (0 <= i4 < len(ms[alp])):
                            continue
                        key = (m1, m2, m3, m4)
                        if key not in cache:
                            cache[key] = four_orbital(s, m1, m2, m3, m4)
                        Id, Il = cache[key]
                        v = 0.5 * Wv * (G0 * Id + G1 * Il)
                        if abs(v) < tol:
                            continue
                        k = (off[al] + i1, off[be] + i2, off[bep] + i3, off[alp] + i4)
                        terms[k] = terms.get(k, 0.0) + v
        return [(k[0], k[1], k[2], k[3], v) for k, v in terms.items() if abs(v) > tol]


    def build_H(basis, terms, h):
        st = basis.states
        col = np.arange(basis.dim, dtype=np.int32)
        acc = _Accum((basis.dim, basis.dim))
        for (k1, k2, k3, k4, v) in terms:
            new, sgn, alive = apply_ladder_vec(st, [("d", k1), ("d", k2), ("c", k3), ("c", k4)])
            if not alive.any():
                continue
            idx, found = basis.lookup(new, alive)
            if found.any():
                acc.add(idx[found], col[found], v * sgn[found])
        # field: -h (n_+ - n_-): diagonal
        occ_p = np.zeros(basis.dim)
        occ_m = np.zeros(basis.dim)
        for a in range(basis.Np):
            occ_p += (st >> np.int64(a)) & 1
        for b in range(basis.Nm):
            occ_m += (st >> np.int64(basis.Np + b)) & 1
        acc.add(col, col, -h * (occ_p - occ_m))
        return acc.result().tocsr()


    # ----------------------------------------------------------------------------------------------
    # numba builder (column by column, duplicates merged in place -> CSC with no duplicate entries)
    # ----------------------------------------------------------------------------------------------
    import numba as nb


    @nb.njit(cache=True)
    def _popc(x):
        c = 0
        while x:
            x &= x - 1
            c += 1
        return c


    @nb.njit(cache=True)
    def _bsearch(arr, x):
        a, b = 0, len(arr)
        while a < b:
            m = (a + b) >> 1
            if arr[m] < x:
                a = m + 1
            else:
                b = m
        if a < len(arr) and arr[a] == x:
            return a
        return -1


    @nb.njit(cache=True)
    def _build_csc(states, nmodes, start, K1, K2, K3, K4, VV, diag):
        n = len(states)
        indptr = np.zeros(n + 1, np.int64)
        cap = n * 64
        rows = np.empty(cap, np.int32)
        vals = np.empty(cap, np.float64)
        nn = 0
        occ = np.empty(nmodes, np.int64)
        bufr = np.empty(1 << 16, np.int64)
        bufv = np.empty(1 << 16, np.float64)
        for i in range(n):
            st = states[i]
            no = 0
            for k in range(nmodes):
                if (st >> k) & 1:
                    occ[no] = k
                    no += 1
            nb_ = 0
            bufr[nb_] = i
            bufv[nb_] = diag[i]
            nb_ += 1
            for a in range(no):
                k3 = occ[a]
                for b in range(no):
                    if a == b:
                        continue
                    k4 = occ[b]
                    p = k3 * nmodes + k4
                    for t in range(start[p], start[p + 1]):
                        k1, k2 = K1[t], K2[t]
                        s1 = st
                        sg = 1
                        if _popc(s1 & ((np.int64(1) << k4) - 1)) & 1:
                            sg = -sg
                        s1 ^= np.int64(1) << k4
                        if _popc(s1 & ((np.int64(1) << k3) - 1)) & 1:
                            sg = -sg
                        s1 ^= np.int64(1) << k3
                        if (s1 >> k2) & 1:
                            continue
                        if _popc(s1 & ((np.int64(1) << k2) - 1)) & 1:
                            sg = -sg
                        s1 |= np.int64(1) << k2
                        if (s1 >> k1) & 1:
                            continue
                        if _popc(s1 & ((np.int64(1) << k1) - 1)) & 1:
                            sg = -sg
                        s1 |= np.int64(1) << k1
                        j = _bsearch(states, s1)
                        if j < 0:
                            continue
                        bufr[nb_] = j
                        bufv[nb_] = VV[t] * sg
                        nb_ += 1
            # merge duplicates: sort buffer by row
            order = np.argsort(bufr[:nb_])
            last = -1
            for q in range(nb_):
                r = bufr[order[q]]
                v = bufv[order[q]]
                if r == last:
                    vals[nn - 1] += v
                else:
                    if nn == len(rows):
                        rows = np.concatenate((rows, np.empty(len(rows), np.int32)))
                        vals = np.concatenate((vals, np.empty(len(vals), np.float64)))
                    rows[nn] = r
                    vals[nn] = v
                    nn += 1
                    last = r
            indptr[i + 1] = nn
        return indptr, rows[:nn], vals[:nn]


    def build_H_fast(basis, terms, h):
        nmodes = basis.Np + basis.Nm
        T = np.array([(t[2], t[3], t[0], t[1]) for t in terms], dtype=np.int64)   # (k3, k4, k1, k2)
        V = np.array([t[4] for t in terms])
        order = np.lexsort((T[:, 3], T[:, 2], T[:, 1], T[:, 0]))
        T, V = T[order], V[order]
        key = T[:, 0] * nmodes + T[:, 1]
        start = np.searchsorted(key, np.arange(nmodes * nmodes + 1)).astype(np.int64)
        st = basis.states
        occ_p = np.zeros(basis.dim)
        occ_m = np.zeros(basis.dim)
        for a in range(basis.Np):
            occ_p += (st >> np.int64(a)) & 1
        for b in range(basis.Nm):
            occ_m += (st >> np.int64(basis.Np + b)) & 1
        diag = -h * (occ_p - occ_m)
        indptr, rows, vals = _build_csc(st, nmodes, start, T[:, 2].copy(), T[:, 3].copy(),
                                        T[:, 0].copy(), T[:, 1].copy(), V, diag)
        return sp.csc_matrix((vals, rows, indptr), shape=(basis.dim, basis.dim))
    return namespace(locals(), globals())


@section
def onmodel():
    """O(N) fuzzy-sphere models with a monodromy flux tube (Wilson-Fisher and free scalar).

Bulk models: Guo, Zhou, Wei, He, arXiv:2512.02234.  Flavours psi_0 (O(N) singlet) and psi_1..psi_N
(O(N) vector), filling N_e = N_orb = 2s+1, sphere radius R^2 = N_orb:

  WF     H = int d^2x [ n_tot^2 - U sum_a V_a lap V_a + h n_00 ],          V_a = psi_0^+ psi_a + h.c.
  Gauss  H = int d^2x [ n_tot^2 + U sum_{a<b} w_ab lap w_ab + (h/R^2) n_00 ], w_ab = i(psi_a^+ psi_b - h.c.)

with n_tot = sum_a psi_a^+ psi_a.  Here h multiplies psi_0^+ psi_0.  The source defines n_00 = 2 psi_0^+ psi_0
(its Eq. 3), but its published (U_1, h_1) are numerically our (U, h) with ordering=True: at (0.264, -0.096) this
code reproduces every O(3) entry of Table IV of Yang et al. arXiv:2609.03289 (which uses that bulk) to four
decimals at N=7, 8, with the pole field V_a(pole) = (c^+_{s,a} c_{s,0} + h.c.)/(4 pi N).  Normal ordering or
h = 2 h_1 do not (spectator_pinning/YANG_CONTROL.txt, 2026-10-22).  On the unit sphere a delta interaction g0
becomes G0 = g0/R^2 and a Laplacian one g1 becomes G1 = g1/R^4.  Products of bilinears are kept as
written (not normal ordered), so the ordering produces a one-body term; it is m-independent in the bulk
but not with the flux, and is kept exactly, as for the spin-1 model in o2twist.py.

Defect: a list of `pairs` (a, b) of vector components is diagonalised into psi_pm = (psi_a -+ i psi_b)/sqrt2
with charges +-1 under the rotation in the (a, b) plane.  `twist[p]` = 1 puts that rotation's charge into
the monodromy, so a flavour of total twisted charge q gets AB flux q*alpha and orbitals
m in (-s + {q alpha} + Z) cap [-s, s].  Every operator of twisted charge Q picks up exp(2 pi i Q alpha).
Conserved: N_e, each pair charge Q_p, L_z = K + alpha*Q_tw, and Z2 parities of unpaired vector components.

[research file: twist/onmodel.py]
    """
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    _twist = globals()['twist'](); four_orbital, _build_csc = _twist.four_orbital, _twist._build_csc   # was: from twist import four_orbital, _build_csc


    # ------------------------------------------------------------------------------------------ flavours
    class Flavours:
        """Charge basis psi'_k with psi_alpha = sum_k U[alpha, k] psi'_k (alpha = 0 singlet, 1..Nv vector)."""

        def __init__(self, Nv, pairs=(), twist=None):
            self.Nv, self.pairs = Nv, list(pairs)
            self.twist = list(twist) if twist is not None else [1] * len(self.pairs)
            F = Nv + 1
            U = np.zeros((F, F), complex)
            names, qpair, unpaired = ['0'], [[0] * len(self.pairs)], []
            U[0, 0] = 1
            col = 1
            used = set(x for p in self.pairs for x in p)
            for ip, (a, b) in enumerate(self.pairs):
                for sgn in (+1, -1):                      # psi'_{+-} = (psi_a -+ i psi_b)/sqrt2
                    U[a, col] = 1 / np.sqrt(2)
                    U[b, col] = sgn * 1j / np.sqrt(2)
                    q = [0] * len(self.pairs); q[ip] = sgn
                    qpair.append(q); names.append(f"{a}{b}{'+' if sgn > 0 else '-'}")
                    col += 1
            for a in range(1, Nv + 1):
                if a not in used:
                    U[a, col] = 1; qpair.append([0] * len(self.pairs)); names.append(str(a))
                    unpaired.append(col); col += 1
            self.U, self.F, self.names = U, F, names
            self.qpair = np.array(qpair, int).reshape(F, len(self.pairs))
            self.qtw = self.qpair @ np.array(self.twist, int) if self.pairs else np.zeros(F, int)
            self.unpaired = unpaired                      # flavours carrying a Z2 parity label

        def rot(self, A):
            return self.U.conj().T @ A @ self.U


    def orbitals(nm, alpha, q):
        s = (nm - 1) / 2
        fr = (q * alpha) % 1.0
        if abs(fr) < 1e-12 or abs(fr - 1) < 1e-12:
            return [-s + j for j in range(nm)], 0
        return [-s + fr + j for j in range(nm - 1)], (1 if q < 0 else 0)   # second: K offset (see Basis)


    def channels(model, Nv, nm, U, h, G=None):
        """[(A, G0, G1)] for int int (psi^+ A psi)(x) [G0 delta + G1 lap delta] (psi^+ A psi)(x') on the unit
        sphere (Cartesian flavour basis), and the one-body coefficient mu0 of psi_0^+ psi_0.

        'wf', 'gauss': Guo et al. (U, h as in their Table 1).  'dey': the spin-1 XY model of 2604.18705 with
        psi_0 = S^z = 0 state, (G0, G1) = G from twist.couplings_for(nm, 4, 1) and h = D; used only as a
        regression test against o2twist.py (its D (n_1 + n_2) = D (N_e - n_0) is applied as -D on psi_0, so
        absolute energies differ from o2twist by the constant D*N_e)."""
        F = Nv + 1
        R2 = float(nm)
        E = lambda a, b: np.eye(F)[:, [a]] @ np.eye(F)[[b], :]
        ch = [(np.eye(F), 1.0 / R2, 0.0)]
        if model == 'wf':
            ch += [(E(0, a) + E(a, 0), 0.0, -U / R2**2) for a in range(1, F)]
            mu0 = h          # h on psi_0^+ psi_0; the source's h_1 n_00 is literally 2 h_1 psi_0^+ psi_0 (unresolved, see docstring)
        elif model == 'gauss':
            ch += [(1j * (E(a, b) - E(b, a)), 0.0, U / R2**2) for a in range(F) for b in range(a + 1, F)]
            mu0 = h / R2
        elif model == 'rotor':
            # O(3) quantum-rotor model of Dey, Herviou, Mudry, Lauchli (arXiv:2510.09755): u H_Hub - v H_Heis + h H_trans.
            # Both two-body terms use the same pseudopotentials (V0, V1) = (6.5, 1.0) (G = couplings_for(nm, 6.5, 1)).
            # Their rotor matrix M_R = (3/4pi) n_i.n_j with n^a = A_a/sqrt3, A_a = E(0,a) + E(a,0), i.e. (1/4pi) sum A_a A_a.
            # U = v/u (1.4 there); h multiplies psi_0^+ psi_0, equal to -h_their n_p up to a constant and a normalization.
            # NOT VALIDATED (2026-10-20): M_R matches the paper's eq. (6) exactly, but the spectrum does not. At N = 6-7,
            # tuned to Delta_phi, T comes out at 2.35-2.63 (theirs 2.97 at N = 10-12) for every H_Heis/H_Hub
            # normalization tried (x 4pi, 8pi, 12pi), so the relative normalization or the pseudopotential convention
            # (couplings_for vs their eq. 7) still differs. Do not use for physics until it reproduces their Table I.
            assert Nv == 3
            if G is None:
                _twist = globals()['twist'](); couplings_for = _twist.couplings_for   # was: from twist import couplings_for
                G = couplings_for(nm, 6.5, 1.0)[:2]
            G0, G1 = G
            ch = [(np.eye(F), G0, G1)] + [(E(0, a) + E(a, 0), -U * G0 / (4 * np.pi), -U * G1 / (4 * np.pi))
                                           for a in range(1, F)]
            mu0 = h
        elif model == 'dey':
            assert Nv == 2
            G0, G1 = G
            # spin-1 in the Cartesian basis (x, y, z) = (psi_1, psi_2, psi_0): (S^k)_{ij} = -i eps_{kij}
            idx = {'x': 1, 'y': 2, 'z': 0}
            def S(k):
                M = np.zeros((3, 3), complex)
                for i in 'xyz':
                    for j in 'xyz':
                        e = {('x','y','z'): 1, ('y','z','x'): 1, ('z','x','y'): 1,
                             ('x','z','y'): -1, ('z','y','x'): -1, ('y','x','z'): -1}.get((k, i, j), 0)
                        M[idx[i], idx[j]] = -1j * e
                return M
            ch = [(np.eye(F), G0, G1), (S('x'), -0.5 * G0, -0.5 * G1), (S('y'), -0.5 * G0, -0.5 * G1)]
            mu0 = -h
        else:
            raise ValueError(model)
        return ch, mu0


    # ------------------------------------------------------------------------------------------ terms
    def build_terms(model, Nv, nm, alpha, U, h, pairs=(), twist=None, G=None, ordering=True, tol=1e-13):
        """Two-body terms (k1,k2,k3,k4,v) for c+_k1 c+_k2 c_k3 c_k4 and one-body diagonal mu[k]; modes are
        numbered flavour by flavour in the charge basis.  Returns (fl, orbs, koff, two, mu)."""
        fl = Flavours(Nv, pairs, twist)
        s = (nm - 1) / 2
        orbs, koff = zip(*[orbitals(nm, alpha, fl.qtw[k]) for k in range(fl.F)])
        off = np.concatenate([[0], np.cumsum([len(o) for o in orbs])])
        chans, mu0 = channels(model, Nv, nm, U, h, G)
        cache = {}

        def I(m1, m2, m3, m4):
            key = (round(m1, 9), round(m2, 9), round(m3, 9), round(m4, 9))
            if key not in cache:
                cache[key] = four_orbital(s, m1, m2, m3, m4)
            return cache[key]

        index = [{round(m, 9): i for i, m in enumerate(o)} for o in orbs]
        two, one = {}, {}
        for A0, G0, G1 in chans:
            A = fl.rot(A0)
            A[np.abs(A) < 1e-14] = 0
            nz = [(a, b) for a in range(fl.F) for b in range(fl.F) if A[a, b] != 0]
            for (a, b) in nz:
                for (c, d) in nz:
                    w = A[a, b] * A[c, d]
                    for i1, m1 in enumerate(orbs[a]):
                        for i2, m2 in enumerate(orbs[c]):
                            for i3, m3 in enumerate(orbs[d]):
                                i4 = index[b].get(round(m1 + m2 - m3, 9))
                                if i4 is None:
                                    continue
                                Id, Il = I(m1, m2, m3, m1 + m2 - m3)
                                v = w * (G0 * Id + G1 * Il)
                                if abs(v) < tol:
                                    continue
                                key = (off[a] + i1, off[c] + i2, off[d] + i3, off[b] + i4)
                                two[key] = two.get(key, 0) + v
                # ordering term: (c+_{m1 a} c_{m4 b})(c+_{m2 b} c_{m3 d}) -> delta_{m4 m2} c+_{m1 a} c_{m1 d}
                for (c, d) in nz:
                    if c != b or not ordering:
                        continue
                    w = A[a, b] * A[b, d]
                    for i1, m1 in enumerate(orbs[a]):
                        i3 = index[d].get(round(m1, 9))
                        if i3 is None:
                            continue
                        v = w * sum(G0 * I(m1, m2, m1, m2)[0] + G1 * I(m1, m2, m1, m2)[1] for m2 in orbs[b])
                        key = (off[a] + i1, off[d] + i3)
                        one[key] = one.get(key, 0) + v
        for i in range(len(orbs[0])):                    # psi_0 is never rotated: mode i of flavour 0
            one[(i, i)] = one.get((i, i), 0) + mu0
        vals = np.array(list(two.values()) + list(one.values()))
        assert np.abs(vals.imag).max() < 1e-10, "complex Hamiltonian"
        offd = [abs(v) for (k, l), v in one.items() if k != l]
        assert not offd or max(offd) < 1e-10, "off-diagonal one-body term"
        two = [(k[0], k[1], k[2], k[3], v.real) for k, v in two.items() if abs(v) > tol]
        mu = np.zeros(off[-1])
        for (k, l), v in one.items():
            if k == l:
                mu[k] += v.real
        return fl, orbs, koff, two, mu


    # ------------------------------------------------------------------------------------------ ED basis
    class Basis:
        """Fock states with N_e electrons, pair charges Qp, K = L_z - alpha*Q_tw, and Z2 parities of the
        unpaired flavours (+1/-1 each).  Modes ordered flavour by flavour as in build_terms."""

        def __init__(self, fl, orbs, koff, Ne, Qp, K, par=(), nm=None, mods=None, Lz=None, mscale=None):
            """With Lz and mscale given, sectors are labelled by the exact L_z (needed when twisted flavours have
            different fractional orbital offsets, e.g. Z_3 fluxes 1/3, 2/3): t sums round(mscale*(m+s))."""
            nf = [len(o) for o in orbs]
            off = np.concatenate([[0], np.cumsum(nf)]).astype(int)
            nm = nm or max(nf)                            # orbitals of the untwisted problem (sets s)
            s = (nm - 1) / 2
            if Lz is not None:
                target = int(round(mscale * (Lz + s * Ne)))
            else:
                target = K + int(round(s * Ne))           # sum over occupied modes of (j + koff_f)
            npair = len(fl.pairs)
            # groups per flavour: (count, sum j + koff*count) -> states (shifted into place)
            groups = []
            for f in range(fl.F):
                g = {}
                n = nf[f]
                mvals = [int(round(mscale * (orbs[f][j] + s))) for j in range(n)] if Lz is not None else None
                for S in range(1 << n):
                    c = bin(S).count('1')
                    if Lz is not None:
                        t = sum(mvals[j] for j in range(n) if S >> j & 1)
                    else:
                        t = sum(j for j in range(n) if S >> j & 1) + koff[f] * c
                    g.setdefault((c, t), []).append(S << int(off[f]))
                groups.append({k: np.array(v, np.int64) for k, v in g.items()})
            # merge flavour by flavour; key = (count, t, pair charges..., parities...)
            par_idx = {f: i for i, f in enumerate(fl.unpaired)}
            cur = {(0, 0) + (0,) * npair + (0,) * len(fl.unpaired): np.zeros(1, np.int64)}
            remaining = [sum(nf[g] for g in range(f + 1, fl.F)) for f in range(fl.F)]
            for f in range(fl.F):
                new = {}
                for key, arr in cur.items():
                    c0, t0 = key[0], key[1]
                    for (c, t), S in groups[f].items():
                        cc = c0 + c
                        if cc > Ne or Ne - cc > remaining[f]:
                            continue
                        q = list(key[2:2 + npair])
                        for p in range(npair):
                            q[p] += c * fl.qpair[f, p]
                            if mods and mods[p]:
                                q[p] %= mods[p]
                        pr = list(key[2 + npair:])
                        if f in par_idx:
                            pr[par_idx[f]] = (pr[par_idx[f]] + c) % 2
                        nk = (cc, t0 + t) + tuple(q) + tuple(pr)
                        blk = (arr[:, None] | S[None, :]).ravel()
                        new.setdefault(nk, []).append(blk)
                cur = {k: np.concatenate(v) for k, v in new.items()}
            Qw = [q % mods[i] if (mods and mods[i]) else q for i, q in enumerate(Qp)]
            want = (Ne, target) + tuple(Qw) + tuple((0 if p > 0 else 1) for p in par)
            self.states = np.sort(cur.get(want, np.zeros(0, np.int64)))
            self.dim = len(self.states)
            self.nmodes = int(off[-1])


    def build_H(basis, two, mu):
        nm = basis.nmodes
        T = np.array([(t[2], t[3], t[0], t[1]) for t in two], dtype=np.int64)     # (k3, k4, k1, k2)
        Vv = np.array([t[4] for t in two])
        order = np.lexsort((T[:, 3], T[:, 2], T[:, 1], T[:, 0]))
        T, Vv = T[order], Vv[order]
        key = T[:, 0] * nm + T[:, 1]
        start = np.searchsorted(key, np.arange(nm * nm + 1)).astype(np.int64)
        st = basis.states
        diag = np.zeros(basis.dim)
        for k in range(nm):
            if mu[k] != 0:
                diag += mu[k] * ((st >> np.int64(k)) & 1)
        indptr, rows, vals = _build_csc(st, nm, start, T[:, 2].copy(), T[:, 3].copy(),
                                        T[:, 0].copy(), T[:, 1].copy(), Vv, diag)
        return sp.csc_matrix((vals, rows, indptr), shape=(basis.dim, basis.dim))


    def lowest(H, k=4):
        if H.shape[0] <= 2500:
            return np.linalg.eigvalsh(H.toarray())[:k]
        return np.sort(sla.eigsh(H, k=min(k, H.shape[0] - 2), which='SA', tol=1e-10)[0])
    return namespace(locals(), globals())
