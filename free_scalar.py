"""The free complex scalar: the exact control of the method.

The model is the Gaussian member of the fuzzy-sphere O(N) family of Guo et al. (config o2gauss: flavours psi_0,
psi_+, psi_-, U = 0.148), tuned per size so that Delta_phi = 1/2. Every OPE coefficient of the free theory is known
in closed form (exact: Wick counting on the Fock space of the free field), so the reconstruction error of each scheme
is measured, not estimated. o2core builds sectors (N_e, L_z, Q) and the charge conjugation; o2build is the low-memory
Hamiltonian of the N = 11 runs; tune_hc fixes h_c; hspec diagonalises H; drec3 builds the cap modular Hamiltonians
and the trial space; analyze3 reads off dimensions, fidelities and OPE ratios for schemes C, G against H; admix
replaces one state at a time; fm_free adds scheme F. DMRG: fs_mps (mps_on with the free-scalar SPEC) and
fs_mps_analyze check the MPS route against ED.

Steps: exact [Dmax]; tune_hc N lo hi [grid]; hspec N [nev0 nevq]; drec3 N [channels floors];
analyze3 N [tag] [--json]; admix N [tag]; es_counts3 N...; compare N:tag ...; make_tables (prints tables.md);
fm_free N [floors]; fs_mps tune|run|lcheck ...; fs_mps_analyze N tag [--floor f] [--ed tag]; mps_plugin (self-check).
Quantum environment (numba, TeNPy). The hspec files are large (N = 10: 175 MB, N = 11: 0.95 GB) and are not
stored; hspec regenerates them.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzzy                                                    # noqa: E402
import bootstrap                                                # noqa: E402,F401
import dmrg                                                     # noqa: E402,F401
from fuzzy import store, section, namespace                     # noqa: E402,F401


# ====================================================================================================
# Sections
# ====================================================================================================


@section
def exact():
    """Exact spectrum of the free complex scalar on S^2 x R, resolved by (Q, L, C).

Single-particle modes: a (charge +1, from phi) and b (charge -1, from phi^*), each with Delta = n + 1/2 and spin n
(n = 0, 1, ...; equations of motion imposed).  States = bosonic Fock space; energies are exact scaling dimensions.
C swaps a <-> b; on Q = 0 states its eigenvalues follow from the number of swap-invariant multisets (the microscopic
C maps n^{v+} -> n^{v-}, i.e. phi -> phi^* with + sign, and the vacuum is C-even).

Exact OPE data (normalisation <phi(x) phi^*(0)> = 1/|x|, S = |phi|^2, P = phi^2/sqrt2, both unit-normalised; spinning
coefficients in the convention of fs/ope.py and the Ising letter, f^HHZ = f^std / 2^{l/2}, with f^std the coefficient
of ((z.x13) x23^2 - (z.x23) x13^2)^l):
  f_{phi phi* S} = 1, f_{phi phi P*} = sqrt2, f_{SSS} = 2, f_{P P* S} = 2,
  f_{phi phi* J} = 1/2 (|J| unit-normalised, C_J = 2 for J = i(phi* d phi - d phi* phi)), f_{P P* J} = 1,
  f_{O O* T} = Delta_O sqrt(3/2) / (2 sqrt(C_T/C_T^real scalar)) with C_T = 2 x real scalar:
  f_{phi phi* T} = 0.21651, f_{SST} = f_{PP*T} = 0.43301.
usage: python exact.py [Dmax]

[research file: eb_drec/examples/free_scalar/exact.py]
    """
    import sys, itertools
    from collections import Counter
    import numpy as np

    S32 = np.sqrt(1.5)
    OPE_EXACT = {
        "f_pps":     1.0,                          # <phi|n^{v+}_00|S>/<phi|n^{v+}_00|0>
        "f_pps[n0]": 1.0,                          # (<phi|n0|phi>-<0|n0|0>)/<0|n0|S>
        "f_sss":     2.0,                          # (<S|n0|S>-<0|n0|0>)/<0|n0|S>
        "f_ppP":     np.sqrt(2.0),                 # <P|n^{v+}_00|phi>/<phi|n^{v+}_00|0>
        "f_PPs":     2.0,                          # (<P|n0|P>-<0|n0|0>)/<0|n0|S>
        "f_ppJ":     0.5,                          # sqrt(3/2) <phi|n^{v+}_10|J>/<phi|n^{v+}_00|0>
        "f_ppT":     0.5 * S32 / (2 * np.sqrt(2)), # sqrt(15/8) <phi|n^{v+}_20|T>/<phi|n^{v+}_00|0>
        "f_ssT":     1.0 * S32 / (2 * np.sqrt(2)), # sqrt(15/8) <S|n0_20|T>/<0|n0_00|S>
    }


    def modes(Dmax):
        out = []
        for n in range(int(Dmax)):
            if n + 0.5 > Dmax:
                break
            for m in range(-n, n + 1):
                for q in (1, -1):
                    out.append((n, m, q))
        return out


    def fock(Dmax=4.0):
        """Counter over (Q, Lz, D2 = 2 Delta) of (total count, C-trace) for multisets with Delta <= Dmax."""
        md = modes(Dmax)
        tot, ctr = Counter(), Counter()

        def rec(i, cur, D2):
            if i == len(md):
                Q = sum(md[j][2] for j in cur); Lz = sum(md[j][1] for j in cur)
                tot[(Q, Lz, D2)] += 1
                if Q == 0:
                    sw = sorted(md.index((md[j][0], md[j][1], -md[j][2])) for j in cur)
                    if sw == sorted(cur):
                        ctr[(Lz, D2)] += 1
                return
            n = md[i][0]; d2 = 2 * n + 1
            k = 0
            while D2 + k * d2 <= 2 * Dmax:
                rec(i + 1, cur + [i] * k, D2 + k * d2)
                k += 1
        rec(0, [], 0)
        return tot, ctr


    def table(Dmax=4.0, Qmax=3):
        """{(Q, L, C): sorted list of Delta} (C = 0 for Q != 0)."""
        tot, ctr = fock(Dmax)
        out = {}
        D2s = sorted(set(k[2] for k in tot))
        for Q in range(0, Qmax + 1):
            for D2 in D2s:
                Lmax = max([k[1] for k in tot if k[0] == Q and k[2] == D2], default=-1)
                for L in range(0, Lmax + 1):
                    nL = tot[(Q, L, D2)] - tot[(Q, L + 1, D2)]
                    if nL <= 0:
                        continue
                    if Q == 0:
                        cL = ctr[(L, D2)] - ctr[(L + 1, D2)]
                        npl, nmi = (nL + cL) // 2, (nL - cL) // 2
                        out.setdefault((0, L, 1), []).extend([D2 / 2] * npl)
                        out.setdefault((0, L, -1), []).extend([D2 / 2] * nmi)
                    else:
                        out.setdefault((Q, L, 0), []).extend([D2 / 2] * nL)
        return {k: sorted(v) for k, v in out.items() if v}

    def main():
        Dmax = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
        t = table(Dmax)
        for k in sorted(t):
            print(k, t[k])
        print({k: round(v, 5) for k, v in OPE_EXACT.items()})

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o2core():
    """Three-flavour fuzzy sphere for the GZWH O(2) models (psi_0, psi_+, psi_-), orbital-major modes.

Mode k = 3a + f, orbital a = m + s, flavour f = 0 (psi_0, charge 0), 1 (psi_+, charge +1), 2 (psi_-, charge -1);
psi_pm = (psi_1 -+ i psi_2)/sqrt2 as in twist/onmodel.Flavours with pairs=[(1, 2)].  With this ordering the
cap A = top l orbitals is the top 3l bits, so the Schmidt split carries no extra Jordan-Wigner sign (as in the
two-flavour eb_drec code).  A state is an int64 bitmask, modes created in ascending order.

Sectors: N_e, M = sum_a a n_a (L_z = M - s N_e), Q = n_+ - n_-.  Charge conjugation C: psi_+ <-> psi_- (the
reflection psi_2 -> -psi_2), sign (-1)^{# orbitals holding both psi_+ and psi_-}; it maps Q -> -Q.

The Hamiltonian terms come unchanged from twist/onmodel.build_terms (flavour-major there) and are relabelled.

[research file: eb_drec/examples/free_scalar/o2core.py]
    """
    import os, sys
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/o2core.py')))
    FS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    sys.path.insert(0, FS); sys.path.insert(0, os.path.join(FS, "twist"))
    _fs_fockfast = fuzzy; apply_ladder_vec, popcount, ONE = _fs_fockfast.apply_ladder_vec, _fs_fockfast.popcount, _fs_fockfast.ONE   # was: from fs.fockfast import apply_ladder_vec, popcount, ONE
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    F = 3
    QF = np.array([0, 1, -1])
    # 8 occupation patterns of one orbital: (bits, count, charge)
    PAT = [(p, bin(p).count("1"), sum(QF[f] for f in range(F) if p >> f & 1)) for p in range(8)]


    def mode(a, f):
        return F * a + f


    def enumerate_sector(N, ne, M, Q):
        """All masks over 3N modes with ne particles, sum_a a n_a = M and charge Q (sorted)."""
        cur = {(0, 0, 0): np.zeros(1, np.int64)}
        for a in range(N):
            rem = N - 1 - a
            nxt = {}
            for (n, m, q), arr in cur.items():
                for p, dn, dq in PAT:
                    n2, m2, q2 = n + dn, m + a * dn, q + dq
                    need = ne - n2
                    if need < 0 or need > 3 * rem or m2 > M or abs(Q - q2) > need:
                        continue
                    # min / max M reachable by placing `need` particles in orbitals a+1..N-1 (3 per orbital)
                    lo = hi = 0; left = need
                    for b in range(a + 1, N):
                        t = min(3, left); lo += t * b; left -= t
                    left = need
                    for b in range(N - 1, a, -1):
                        t = min(3, left); hi += t * b; left -= t
                    if not (lo <= M - m2 <= hi):
                        continue
                    blk = arr | (np.int64(p) << np.int64(3 * a))
                    nxt.setdefault((n2, m2, q2), []).append(blk)
            cur = {k: np.concatenate(v) for k, v in nxt.items()}
        return np.sort(cur.get((ne, M, Q), np.zeros(0, np.int64)))


    class Basis3:
        def __init__(self, N, ne, M, Q):
            self.N, self.norb, self.s = N, N, (N - 1) / 2
            self.nmode = self.nmodes = F * N
            self.ne, self.M, self.Q = ne, M, Q
            self.states = enumerate_sector(N, ne, M, Q)
            self.dim = len(self.states)

        @property
        def lz(self):
            return self.M - self.s * self.ne

        def lookup(self, masks, valid=None):
            pos = np.searchsorted(self.states, masks)
            pc = np.clip(pos, 0, max(self.dim - 1, 0))
            found = (pos < self.dim) & (self.states[pc] == masks)
            if valid is not None:
                found &= valid
            return pc, found

        def __repr__(self):
            return f"Basis3(N={self.N}, ne={self.ne}, Lz={self.lz:g}, Q={self.Q}, dim={self.dim})"


    _cache = {}


    def sector(N, dm=0, Q=0):
        """Basis at half... at filling N_e = N, L_z = dm, charge Q (cached)."""
        key = (N, dm, Q)
        if key not in _cache:
            _cache[key] = Basis3(N, N, N * (N - 1) // 2 + dm, Q)
        return _cache[key]


    # ------------------------------------------------------------------------------------------ Hamiltonian
    def gauss_terms(N, U=0.148, h=0.0, model="gauss"):
        """onmodel terms relabelled to orbital-major modes.  Returns (two, mu)."""
        OM = fuzzy.onmodel()   # was: import onmodel as OM
        fl, orbs, koff, two, mu = OM.build_terms(model, 2, N, 0.0, U, h, pairs=[(1, 2)], twist=[1])
        assert fl.names == ["0", "12+", "12-"] and all(len(o) == N for o in orbs)
        rl = lambda k: F * (k % N) + k // N
        two3 = [(rl(a), rl(b), rl(c), rl(d), v) for (a, b, c, d, v) in two]
        mu3 = np.zeros(F * N)
        for k in range(F * N):
            mu3[rl(k)] = mu[k]
        return two3, mu3


    def h_onebody(N, U=0.148, model="gauss"):
        """d mu / d h (the psi_0 chemical-potential pattern), orbital-major."""
        _, m0 = gauss_terms(N, U, 0.0, model); _, m1 = gauss_terms(N, U, 1.0, model)
        return m1 - m0


    def build_H(basis, two, mu):
        OM = fuzzy.onmodel()   # was: import onmodel as OM
        return OM.build_H(basis, two, mu)


    # ------------------------------------------------------------------------------------------ operators
    def bilinear(bfrom, bto, pairs):
        """sum coef c^dag_{a1 f1} c_{a2 f2} from bfrom to bto (CSR, real)."""
        st = bfrom.states
        col = np.arange(bfrom.dim, dtype=np.int64)
        R, Cc, V = [], [], []
        for (a1, f1, a2, f2, coef) in pairs:
            if coef == 0.0:
                continue
            new, sgn, alive = apply_ladder_vec(st, [("d", mode(a1, f1)), ("c", mode(a2, f2))])
            if not alive.any():
                continue
            idx, found = bto.lookup(new, alive)
            if not found.any():
                continue
            R.append(idx[found]); Cc.append(col[found]); V.append(coef * sgn[found].astype(float))
        if not R:
            return sp.csr_matrix((bto.dim, bfrom.dim))
        M = sp.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), shape=(bto.dim, bfrom.dim))
        return M.tocsr()


    def density_mode(bfrom, bto, l, mm, A):
        """n^A_{l,m} = sum c^dag_{m1 f} A_{f g} c_{m2 g} x (projected Y_lm form factor), same normalisation as
        fs.opsfast.build_density_mode_fast (n_00 = total number for A = 1; n_lm = sqrt(4pi) int Y*_lm n)."""
        s = bfrom.s; N = bfrom.norb
        Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0)
        A = np.asarray(A, float)
        pairs = []
        for a1 in range(N):
            m1 = a1 - s
            for a2 in range(N):
                m2 = a2 - s
                if abs((m1 - m2) - mm) > 1e-9:
                    continue
                c = Nsl * ((-1.0) ** (s - m1)) * np.sqrt(2 * l + 1) * w3j(s, s, l, m1, -m2, -mm)
                if abs(c) < 1e-14:
                    continue
                for f in range(F):
                    for g in range(F):
                        if A[f, g] != 0.0:
                            pairs.append((a1, f, a2, g, c * A[f, g]))
        return bilinear(bfrom, bto, pairs)


    def jplus(bfrom, bto):
        s = bfrom.s
        pairs = [(a + 1, f, a, f, float(np.sqrt((s - (a - s)) * (s + (a - s) + 1)))) for a in range(bfrom.norb - 1) for f in range(F)]
        return bilinear(bfrom, bto, pairs)


    def jminus(bfrom, bto):
        s = bfrom.s
        pairs = [(a - 1, f, a, f, float(np.sqrt((s + (a - s)) * (s - (a - s) + 1)))) for a in range(1, bfrom.norb) for f in range(F)]
        return bilinear(bfrom, bto, pairs)


    _PLUS = np.int64(sum(1 << (3 * a + 1) for a in range(21)))
    _MINUS = np.int64(sum(1 << (3 * a + 2) for a in range(21)))


    def cconj(bfrom, bto):
        """Charge conjugation psi_+ <-> psi_- from sector Q to sector -Q (same N_e, M)."""
        st = bfrom.states
        p = st & _PLUS; mn = st & _MINUS
        new = (st & ~(_PLUS | _MINUS)) | (p << ONE) | (mn >> ONE)
        both = popcount((p << ONE) & mn)
        sgn = (1 - 2 * (both & 1)).astype(float)
        idx, found = bto.lookup(new)
        assert found.all(), "C image left the sector"
        return sp.csr_matrix((sgn, (idx, np.arange(bfrom.dim))), shape=(bto.dim, bfrom.dim))


    # flavour matrices in the charge basis (rows/cols f = 0, +, -); E(f, g) = c^dag_f c_g changes Q by q_f - q_g
    def E(f, g):
        M = np.zeros((3, 3)); M[f, g] = 1.0; return M


    CHANNELS = {   # name: (matrix, charge)
        "1": (np.eye(3), 0),                       # total density
        "n0": (E(0, 0), 0),                        # psi_0 density (|phi|^2 channel; h couples here)
        "jz": (E(1, 1) - E(2, 2), 0),              # U(1) charge density
        "v+": (E(1, 0) + E(0, 2), 1),              # (V_1 + i V_2)/sqrt2: order parameter phi (GZWH V_a)
        "w+": (E(1, 0) - E(0, 2), 1),              # SO(3)-generator partner, charge +1
        "v-": (E(0, 1) + E(2, 0), -1),
        "w-": (E(0, 1) - E(2, 0), -1),
        "p+": (E(1, 2), 2),                        # charge +2
        "p-": (E(2, 1), -2),
    }


    # ------------------------------------------------------------------------------------------ caps
    def a_keys(lA):
        """Block key of each local cap configuration a (3 lA bits, orbitals s-lA+1..s): (n_A, m_A, Q_A)."""
        a = np.arange(8 ** lA, dtype=np.int64)
        nA = popcount(a)
        mA = np.zeros_like(a); qA = np.zeros_like(a)
        for j in range(lA):
            for f in range(F):
                bit = (a >> np.int64(3 * j + f)) & ONE
                mA += j * bit; qA += QF[f] * bit
        return nA * 1000000 + mA * 1000 + (qA + 500)


    def block_index(states, N, lA, keys_a):
        shift = np.int64(3 * (N - lA))
        A = states >> shift; B = states & np.int64((1 << int(shift)) - 1)
        kk = keys_a[A]
        order = np.argsort(kk, kind="stable")
        ks, starts = np.unique(kk[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        out = {}
        for k, s0, s1 in zip(ks, starts, ends):
            idx = order[s0:s1]
            alist = np.nonzero(keys_a == k)[0]
            ia = np.searchsorted(alist, A[idx])
            ub, ib = np.unique(B[idx], return_inverse=True)
            assert len(idx) == len(alist) * len(ub), "block is not a full product"
            out[int(k)] = (idx, ia, ib, len(alist), len(ub))
        return out


    def cap_K_blocks(psi, bidx, floor=1e-14):
        Kb, rho_w = {}, []
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            w, U = np.linalg.eigh(Psi @ Psi.T)
            rho_w.append(w); Kb[k] = (U, w)
        tr = sum(w.sum() for w in rho_w)
        out = {}
        for k, (U, w) in Kb.items():
            ww = np.clip(w / tr, floor, None)
            out[k] = (U * (-np.log(ww))) @ U.T
        allw = np.concatenate(rho_w) / tr
        S = float(-(allw[allw > 1e-300] * np.log(allw[allw > 1e-300])).sum())
        return out, S


    def gram_K(V, bidx, Kb, floor=1e-14):
        """<v_i| K_A (x) 1 |v_j> for the columns of V (states of one sector).  Blocks absent from |0> get
        K = -log(floor) (they have rho = 0)."""
        n = V.shape[1]
        G = np.zeros((n, n))
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            if k in Kb:
                KV = (Kb[k] @ Vb.reshape(dA, dB * n)).reshape(dA, dB, n)
            else:
                KV = -np.log(floor) * Vb
            G += np.tensordot(Vb, KV, axes=([0, 1], [0, 1]))
        return G


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)
    return namespace(locals(), globals())


@section
def o2build():
    """Low-memory Hamiltonian for N = 11: lower triangle in column chunks, applied as a symmetric LinearOperator.

Same two-body algorithm and Jordan-Wigner signs as twist.twist._build_csc (copied, restricted to rows >= column,
column range [c0, c1)); the full matrix is never assembled, so the peak is about half of the explicit CSC.
Checked against o2core.build_H at N = 8 (test()).

[research file: eb_drec/examples/free_scalar/o2build.py]
    """
    import numpy as np
    import numba as nb
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla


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
    def _cols_lower(states, nmodes, start, K1, K2, K3, K4, VV, diag, c0, c1):
        n = c1 - c0
        indptr = np.zeros(n + 1, np.int64)
        cap = n * 96
        rows = np.empty(cap, np.int32)
        vals = np.empty(cap, np.float64)
        nn = 0
        occ = np.empty(nmodes, np.int64)
        bufr = np.empty(1 << 16, np.int64)
        bufv = np.empty(1 << 16, np.float64)
        for ii in range(n):
            i = c0 + ii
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
                        if s1 < st:                       # states sorted: row index j < i  <=>  s1 < st
                            continue
                        j = _bsearch(states, s1)
                        if j < 0:
                            continue
                        bufr[nb_] = j
                        bufv[nb_] = VV[t] * sg
                        nb_ += 1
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
            indptr[ii + 1] = nn
        return indptr, rows[:nn].copy(), vals[:nn].copy()


    class SymOp(sla.LinearOperator):
        """H = L + L^T - diag(L) from lower-triangular column chunks; optional extra diagonal (h * n_h)."""

        def __init__(self, n, chunks, dgl):
            self.chunks, self.n, self.dgl = chunks, n, dgl
            self.extra = np.zeros(n)
            super().__init__(np.float64, (n, n))

        def with_diag(self, d):
            op = SymOp(self.n, self.chunks, self.dgl); op.extra = np.asarray(d, float); return op

        def _matvec(self, x):
            x = np.asarray(x).ravel()
            y = np.zeros(self.n)
            for c0, c1, M in self.chunks:
                y += M @ x[c0:c1]
                y[c0:c1] += M.T @ x
            return y - self.dgl * x + self.extra * x

        def _rmatvec(self, x):
            return self._matvec(x)

        @property
        def nbytes(self):
            return sum(M.data.nbytes + M.indices.nbytes + M.indptr.nbytes for _, _, M in self.chunks)


    def build_H_lowmem(basis, two, mu, nchunk=16):
        nm = basis.nmodes
        T = np.array([(t[2], t[3], t[0], t[1]) for t in two], dtype=np.int64)
        Vv = np.array([t[4] for t in two])
        order = np.lexsort((T[:, 3], T[:, 2], T[:, 1], T[:, 0]))
        T, Vv = T[order], Vv[order]
        key = T[:, 0] * nm + T[:, 1]
        start = np.searchsorted(key, np.arange(nm * nm + 1)).astype(np.int64)
        st = basis.states; n = basis.dim
        diag = np.zeros(n)
        for k in range(nm):
            if mu[k] != 0:
                diag += mu[k] * ((st >> np.int64(k)) & 1)
        edges = np.linspace(0, n, nchunk + 1).astype(int)
        chunks = []; dgl = np.zeros(n)
        for c0, c1 in zip(edges[:-1], edges[1:]):
            ip, r, v = _cols_lower(st, nm, start, T[:, 2].copy(), T[:, 3].copy(), T[:, 0].copy(), T[:, 1].copy(), Vv, diag, c0, c1)
            M = sp.csc_matrix((v, r, ip), shape=(n, c1 - c0))
            # diagonal entries of this column block
            cols = np.arange(c1 - c0)
            dgl[c0:c1] = np.asarray(M[c0 + cols, cols]).ravel()
            chunks.append((c0, c1, M))
        return SymOp(n, chunks, dgl)


    def test(N=8):
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/o2build.py'))))
        C = globals()['o2core']()   # was: import o2core as C
        two, mu = C.gauss_terms(N, 0.148, -0.0677)
        for Q in (0, 1):
            b = C.sector(N, 0, Q); H = C.build_H(b, two, mu); Hl = build_H_lowmem(b, two, mu, nchunk=5)
            x = np.random.default_rng(0).standard_normal(b.dim)
            print(N, Q, "matvec diff", np.abs(H @ x - Hl @ x).max(), "bytes", Hl.nbytes / 1e6, "MB vs", (H.data.nbytes + H.indices.nbytes) / 1e6)
            e1 = sla.eigsh(H, k=3, which="SA")[0]; e2 = sla.eigsh(Hl, k=3, which="SA")[0]
            print("   eig diff", np.abs(np.sort(e1) - np.sort(e2)).max())

    def main():
        test()

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def tune_hc():
    """Tune h so that (E_phi - E_0)/(E_dphi - E_0) = 1/3 (Delta_phi = 1/2), as twist/run_on_defect.py does for o2gauss.

Uses the orbital-major o2core sectors (identical spectra to onmodel, checked to 1e-15).  Secant/brentq on a bracket.
usage: python -B tune_hc.py N h_lo h_hi [grid]   -> data/hc_N{N}.json  (grid: low-memory, one sector at a time)

[research file: eb_drec/examples/free_scalar/tune_hc.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    from scipy.optimize import brentq
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/tune_hc.py'))); sys.path.insert(0, HERE)
    C = globals()['o2core']()   # was: import o2core as C

    U = 0.148


    def main():
        N = int(sys.argv[1]); lo, hi = float(sys.argv[2]), float(sys.argv[3]); t0 = time.time()
        two, _ = C.gauss_terms(N, U, 0.0); dmu = C.h_onebody(N, U)
        _, mu0 = C.gauss_terms(N, U, 0.0)
        secs = {"vac": (0, 0), "phi": (0, 1), "dphi": (1, 1)}          # (L_z, Q)
        H0, nh, v0 = {}, {}, {}
        for k, (dm, q) in secs.items():
            b = C.sector(N, dm, q); H0[k] = C.build_H(b, two, mu0)
            nh[k] = sum(dmu[i] * ((b.states >> np.int64(i)) & 1) for i in range(len(dmu)) if dmu[i] != 0).astype(float)
            print(f"  {k}: dim {b.dim}, nnz {H0[k].nnz}  [{time.time()-t0:.0f}s]", flush=True)
        rng = np.random.default_rng(0)
        def E(h, k):
            Hk = H0[k] + sp.diags(h * nh[k])
            x0 = v0.get(k, rng.standard_normal(Hk.shape[0]))
            e, v = sla.eigsh(Hk, k=1, which="SA", tol=1e-12, v0=x0)
            v0[k] = v[:, 0]; return e[0]
        tgt = 0.5 / 1.5
        hist = []
        def f(h):
            r = (E(h, "phi") - E(h, "vac")) / (E(h, "dphi") - E(h, "vac")) - tgt
            hist.append((h, r)); print(f"  h={h:.7f}: ratio-1/3 = {r:+.3e}  [{time.time()-t0:.0f}s]", flush=True); return r
        hc = brentq(f, lo, hi, xtol=1e-8)
        json.dump({"N": N, "h_c": hc, "U": U, "hist": hist}, open(os.path.join(HERE, "data", f"hc_N{N}.json"), "w"), indent=1)
        print(f"N={N}: h_c = {hc:.8f}  [{time.time()-t0:.0f}s]")




    def grid_main(N, hs):
        """Low-memory variant (N >= 11): one sector at a time, E(h) on a grid, cubic interpolation of the ratio."""
        OB = globals()['o2build']()   # was: import o2build as OB
        from scipy.interpolate import CubicSpline
        t0 = time.time()
        two, mu0 = C.gauss_terms(N, U, 0.0); dmu = C.h_onebody(N, U)
        secs = {"vac": (0, 0), "phi": (0, 1), "dphi": (1, 1)}
        En = {}
        for k, (dm, q) in secs.items():
            b = C.sector(N, dm, q); H0 = OB.build_H_lowmem(b, two, mu0)
            nh = sum(dmu[i] * ((b.states >> np.int64(i)) & 1) for i in range(len(dmu)) if dmu[i] != 0).astype(float)
            print(f"  {k}: dim {b.dim}, lower-triangle {H0.nbytes/1e9:.2f} GB  [{time.time()-t0:.0f}s]", flush=True)
            v0 = np.random.default_rng(0).standard_normal(b.dim); En[k] = []
            for h in hs:
                e, v = sla.eigsh(H0.with_diag(h * nh), k=1, which="SA", tol=1e-12, v0=v0); v0 = v[:, 0]
                En[k].append(float(e[0]))
                print(f"    h={h:.6f}: E={e[0]:.10f}  [{time.time()-t0:.0f}s]", flush=True)
            del H0
        r = (np.array(En["phi"]) - np.array(En["vac"])) / (np.array(En["dphi"]) - np.array(En["vac"])) - 1 / 3
        cs = CubicSpline(hs, r); hc = brentq(cs, hs[0], hs[-1], xtol=1e-10)
        json.dump({"N": N, "h_c": hc, "U": U, "grid": list(hs), "E": En, "ratio-1/3": list(r)},
                  open(os.path.join(HERE, "data", f"hc_N{N}.json"), "w"), indent=1)
        print(f"N={N}: h_c = {hc:.8f} (grid)  [{time.time()-t0:.0f}s]")

    def _run():
        if len(sys.argv) > 4 and sys.argv[4] == "grid":
            grid_main(int(sys.argv[1]), np.linspace(float(sys.argv[2]), float(sys.argv[3]), 5))
        else:
            main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def hspec():
    """H spectrum of the GZWH Gauss (free complex scalar) model, labelled by (Q, L, C), at L_z = 0.

h_c from twist/on_results/o2gauss_N{N}.json (tuned there so that Delta_phi/Delta_dphi = 1/3).
usage: python -B hspec.py N [nev0=40] [nevq=24]   -> data/hspec_N{N}.npz (energies, labels, vectors of Q=0,1,2)

[research file: eb_drec/examples/free_scalar/hspec.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse.linalg as sla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/hspec.py'))); sys.path.insert(0, HERE)
    C = globals()['o2core']()   # was: import o2core as C

    U = 0.148


    def hc_of(N):
        p = os.path.join(C.FS, "twist", "on_results", f"o2gauss_N{N}.json")
        if os.path.exists(p):
            return json.load(open(p))["h_c"]
        p2 = os.path.join(HERE, "data", f"hc_N{N}.json")
        return json.load(open(p2))["h_c"]


    def eig(H, k):
        if H.shape[0] <= 4000 and hasattr(H, "toarray"):
            e, v = np.linalg.eigh(H.toarray()); return e[:k], v[:, :k]
        rng = np.random.default_rng(1); v0 = rng.standard_normal(H.shape[0])
        e, v = sla.eigsh(H, k=k, which="SA", tol=1e-11, v0=v0, ncv=max(2 * k + 1, 40))
        o = np.argsort(e); return e[o], v[:, o]


    def labels(N, Q, vecs, E):
        """L from |J+ v|^2 (degenerate blocks rediagonalised), C for Q = 0."""
        b0, b1 = C.sector(N, 0, Q), C.sector(N, 1, Q)
        Jp = C.jplus(b0, b1)
        Cm = C.cconj(b0, b0) if Q == 0 else None
        # rediagonalise J^2 (and C) inside near-degenerate energy clusters
        i = 0; n = len(E)
        while i < n:
            j = i + 1
            while j < n and abs(E[j] - E[j - 1]) < 1e-7:
                j += 1
            if j - i > 1:
                X = vecs[:, i:j]; A = (Jp @ X).T @ (Jp @ X)
                if Cm is not None:
                    A = A + 0.37 * X.T @ (Cm @ X)
                w, W = np.linalg.eigh(A); vecs[:, i:j] = X @ W
            i = j
        j2 = np.sum((Jp @ vecs) ** 2, axis=0)
        L = np.rint((-1 + np.sqrt(1 + 4 * j2)) / 2).astype(int)
        res = np.abs(j2 - L * (L + 1)).max()
        c = np.einsum("ij,ij->j", vecs, Cm @ vecs) if Cm is not None else np.zeros(len(E))
        return L, np.rint(c).astype(int), res, (np.abs(np.abs(c) - 1).max() if Cm is not None else 0.0)


    def main():
        N = int(sys.argv[1]); nev0 = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        nevq = int(sys.argv[3]) if len(sys.argv) > 3 else 24
        hc = hc_of(N); t0 = time.time()
        two, mu = C.gauss_terms(N, U, hc)
        out = {"N": N, "h_c": hc, "U": U}
        for Q, k in ((0, nev0), (1, nevq), (2, nevq)):
            b = C.sector(N, 0, Q)
            if b.dim > 600_000:                                     # N = 11: lower-triangle operator (o2build)
                OB = globals()['o2build']()   # was: import o2build as OB
                H = OB.build_H_lowmem(b, two, mu)
            else:
                H = C.build_H(b, two, mu)
            E, V = eig(H, k); del H
            L, Cc, rL, rC = labels(N, Q, V, E)
            out[f"E{Q}"], out[f"L{Q}"], out[f"C{Q}"] = E, L, Cc
            out[f"V{Q}"] = V
            print(f"N={N} Q={Q} dim={b.dim}: {k} levels, ell residual {rL:.1e}, C residual {rC:.1e}  [{time.time()-t0:.0f}s]", flush=True)
        E0 = out["E0"][0]; assert out["L0"][0] == 0
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        np.savez(os.path.join(HERE, "data", f"hspec_N{N}.npz"), **{k: v for k, v in out.items()})
        # print raw gaps per sector
        for Q in (0, 1, 2):
            for l in (0, 1, 2):
                for c in ((1, -1) if Q == 0 else (0,)):
                    sel = [(e - E0) for e, ll, cc in zip(out[f"E{Q}"], out[f"L{Q}"], out[f"C{Q}"]) if ll == l and cc == c]
                    print(f"  Q={Q} L={l} C={c:+d}: " + " ".join(f"{x:.5f}" for x in sel[:8]))
        print(f"C(vacuum) = {out['C0'][0]}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def drec3():
    """Entanglement-reconstructed dilatation operator for the GZWH Gauss (free complex scalar) model, from |0> only.

Generalises eb_drec/ope_gs.py + gs_scale.py to three flavours and O(2):
  * trial space B: |0>, n^A_{L0}|0> (all nine flavour matrices of o2core.CHANNELS with the right charge) and
    sum_m <l1 m; l2 -m|L 0> n^A_{l1 m} n^B_{l2 -m}|0> with A, B in `chans2`, l1, l2, L <= 2, total charge Q in Qs;
    orthonormalised per (L, Q, C) [C only at Q = 0], Gram eigenvalues > 1e-10 x max kept.
  * caps: K_l = -log rho_l of the top-l orbitals (all flavours), blocks (n_A, m_A, Q_A), floor p_min;
    rotation average over all 2L+1 components (M = -2..2 generated with J_+ and J_-; no particle-hole here).
  * hemisphere dipole Lambda = k=1, q=0 component of K_{N/2} (Wigner-Eckart, as ope_desc.dipole_blocks).
H eigenvectors (hspec.py) are loaded only for the comparison: their coordinates in B, the probe matrix elements and
the hemisphere dipole between them.
usage: python -B drec3.py N [chans2=n0,v+,v-,p+,p-] [floors=1e-14[,1e-12,...]]   -> data/drec3_N{N}_{tag}.npz

[research file: eb_drec/examples/free_scalar/drec3.py]
    """
    import os, sys, time, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/drec3.py'))); sys.path.insert(0, HERE)
    C = globals()['o2core']()   # was: import o2core as C
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    from sympy.physics.quantum.cg import CG

    CH = C.CHANNELS
    DEFAULT2 = "n0,v+,v-,p+,p-"
    QS = (0, 1, 2)
    PROBES = [("v+", 0, 0, 1), ("v+", 1, 0, 1), ("v+", 2, 0, 1), ("v+", 0, 1, 2), ("n0", 0, 0, 0), ("n0", 0, 1, 1),
              ("n0", 0, 2, 2), ("n0", 2, 0, 0), ("p+", 0, 0, 2), ("p+", 2, 0, 2), ("n0", 1, 0, 0)]   # (chan, l, Qfrom, Qto)


    def log(m):
        print(m, flush=True)


    def build_trial(N, psi0, chans2, Lmax=2, l2max=2, cut=1e-10):
        b00 = C.sector(N, 0, 0)
        Cm = C.cconj(b00, b00)
        blocks = {}

        def add(v, L, Q):
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return
            if Q == 0:
                for c in (1, -1):
                    u = (v + c * (Cm @ v)) / 2
                    if np.linalg.norm(u) > 1e-8 * nv:
                        blocks.setdefault((L, 0, c), []).append(u / np.linalg.norm(u))
            else:
                blocks.setdefault((L, Q, 0), []).append(v / nv)

        add(psi0, 0, 0)
        for name, (A, q) in CH.items():
            if q not in QS:
                continue
            for L in range(Lmax + 1):
                add(C.density_mode(b00, C.sector(N, 0, q), L, 0, A) @ psi0, L, q)
        chans = [(a, l) for l in range(l2max + 1) for a in chans2 if not (a in ("1", "jz") and l == 0)]
        inner = {}
        for (b, l2) in chans:
            qb = CH[b][1]
            for m in range(-l2, l2 + 1):
                inner[(b, l2, -m)] = C.density_mode(b00, C.sector(N, -m, qb), l2, -m, CH[b][0]) @ psi0
        for ia, (a, l1) in enumerate(chans):
            qa = CH[a][1]
            tb = {}                                       # (b, l2, L) -> sum_m CG n^a_{l1 m} n^b_{l2 -m}|0>, in place
            for m in range(-l1, l1 + 1):
                ops = {}
                for (b, l2) in chans[ia:]:
                    qb = CH[b][1]
                    if abs(m) > l2 or (qa + qb) not in QS:
                        continue
                    for L in range(abs(l1 - l2), min(l1 + l2, Lmax) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) < 1e-14:
                            continue
                        if qb not in ops:
                            ops[qb] = C.density_mode(C.sector(N, -m, qb), C.sector(N, 0, qa + qb), l1, m, CH[a][0])
                        key = (b, l2, L)
                        v = cg * (ops[qb] @ inner[(b, l2, -m)])
                        if key in tb:
                            tb[key] += v
                        else:
                            tb[key] = v
                del ops
            for (b, l2, L) in list(tb):                   # complete for this (a, l1): orthogonalise into blocks now
                add(tb.pop((b, l2, L)), L, qa + CH[b][1])
        del inner
        out = {}
        for Q in QS:
            b0, b1 = C.sector(N, 0, Q), C.sector(N, 1, Q)
            Jp = C.jplus(b0, b1)
            Vs, Ls, Cs = [], [], []
            for key in sorted(k for k in blocks if k[1] == Q):
                X = np.array(blocks[key]).T
                w, U = np.linalg.eigh(X.T @ X)
                k = w > cut * w.max()
                Y = X @ (U[:, k] / np.sqrt(w[k]))
                ell2 = np.sum((Jp @ Y) ** 2, axis=0)
                assert np.allclose(ell2, key[0] * (key[0] + 1), atol=1e-6), (key, ell2[:5])
                Vs.append(Y); Ls += [key[0]] * Y.shape[1]; Cs += [key[2]] * Y.shape[1]
                log(f"  block L={key[0]} Q={Q} C={key[2]:+d}: {Y.shape[1]} (from {X.shape[1]})")
            out[Q] = (np.hstack(Vs), np.array(Ls), np.array(Cs))
        return out


    def components(N, Q, V, L, Ms=(0, 1, 2, -1, -2)):
        """Generator of (M, indices with L >= |M|, vectors of the M component) built from the M = 0 columns with J_+-
        ladders; only two component sets are held at a time."""
        yield 0, np.arange(V.shape[1]), V
        for sgn in (1, -1):
            ix = np.arange(V.shape[1]); Vm = V
            for k in (1, 2):
                if sgn * k not in Ms:
                    break
                keep = np.nonzero(L[ix] >= k)[0]
                if len(keep) == 0:
                    break
                Mfrom, Mto = sgn * (k - 1), sgn * k
                op = C.jplus(C.sector(N, Mfrom, Q), C.sector(N, Mto, Q)) if sgn > 0 else \
                    C.jminus(C.sector(N, Mfrom, Q), C.sector(N, Mto, Q))
                Ls = L[ix[keep]]
                # |L, M+-1> = J_+- |L, M> / sqrt(L(L+1) - M(M+-1))
                Vm = (op @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - Mfrom * (Mfrom + sgn))[None, :]
                ix = ix[keep]; del op
                yield Mto, ix, Vm


    def kbar_and_dipole(N, Q, comp, L, Kb, caps, hemi, floor):
        n = len(L)
        tot = {c: np.zeros((n, n)) for c in caps}
        G1 = {}
        for M, ix, Vm in comp:
            for c in caps:
                bi = C.block_index(C.sector(N, M, Q).states, N, c, C.a_keys(c))
                Gm = C.gram_K(Vm, bi, Kb[c], floor)
                tot[c][np.ix_(ix, ix)] += Gm
                if c == hemi and abs(M) <= 1:
                    G1[M] = (ix, Gm)
        same = L[:, None] == L[None, :]
        kb = {c: (lambda t: (t + t.T) / 2)(tot[c] * same / (2 * L[:, None] + 1)) for c in caps}
        # hemisphere k=1 dipole (M=0 component) between |L_i - L_j| = 1
        cgf = lambda j1, m1, j2, m2, J, Mm: float(CG(j1, m1, j2, m2, J, Mm).doit())
        A21 = np.array([[cgf(1, Mm, k, 0, 2, Mm) for k in (1, 2, 3)] for Mm in (-1, 0, 1)]); A21i = np.linalg.inv(A21)
        c21 = cgf(1, 0, 1, 0, 2, 0)
        Lam = np.zeros((n, n))
        ix0, G0 = G1[0]; pos = {M: {g: k for k, g in enumerate(G1[M][0])} for M in (-1, 0, 1)}
        for i in range(n):
            for j in range(n):
                if L[i] == 1 and L[j] == 0:
                    Lam[i, j] = Lam[j, i] = 0.5 * (G0[i, j] + G0[j, i])
                elif L[i] == 2 and L[j] == 1:
                    e = np.array([G1[M][1][pos[M][i], pos[M][j]] for M in (-1, 0, 1)])
                    Lam[i, j] = Lam[j, i] = c21 * (A21i @ e)[0]
        return kb, Lam


    def main():
        N = int(sys.argv[1])
        chans2 = (sys.argv[2] if len(sys.argv) > 2 else DEFAULT2).split(",")
        floors = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1e-14").split(",")]
        base = "std" if ",".join(chans2) == DEFAULT2 else "ch" + "".join(chans2).replace("+", "p").replace("-", "m").replace(",", "")
        t0 = time.time()
        Hs = dict(np.load(os.path.join(HERE, "data", f"hspec_N{N}.npz")))     # load once (lazy npz re-reads)
        psi0 = Hs["V0"][:, 0].copy()
        log(f"N={N} chans2={chans2} floors={floors}: dims " + str({Q: C.sector(N, 0, Q).dim for Q in QS}))
        TB = build_trial(N, psi0, chans2)
        log(f"  trial space {sum(TB[Q][0].shape[1] for Q in QS)} ({time.time()-t0:.0f}s)")
        h = N // 2
        caps = sorted(set([h - 3, h - 2, h - 1, h, max(1, N // 5), max(1, 2 * N // 5)]) - {0})
        b00 = C.sector(N, 0, 0)
        common = {}
        for (ch, l, qf, qt) in PROBES:                     # probe matrices: B-B, H-H, H-B (floor independent)
            op = C.density_mode(C.sector(N, 0, qf), C.sector(N, 0, qt), l, 0, CH[ch][0])
            Vf, Vt = TB[qf][0], TB[qt][0]; Hf, Ht = Hs[f"V{qf}"], Hs[f"V{qt}"]
            OVf, OHf = op @ Vf, op @ Hf
            k = f"{ch}{l}_{qf}{qt}"
            common["BB_" + k] = Vt.T @ OVf; common["HH_" + k] = Ht.T @ OHf
            common["HB_" + k] = Ht.T @ OVf; common["BH_" + k] = Vt.T @ OHf
            del op, OVf, OHf
        for Q in QS:
            V, L, Cl = TB[Q]
            common[f"L{Q}"] = L; common[f"C{Q}"] = Cl; common[f"XH{Q}"] = V.T @ Hs[f"V{Q}"]
        for floor in floors:
            tag = base + ("" if floor == 1e-14 else f"_f{floor:g}")
            Kb, SA = {}, {}
            for c in caps:
                Kb[c], SA[c] = C.cap_K_blocks(psi0, C.block_index(b00.states, N, c, C.a_keys(c)), floor)
            log(f"  floor {floor:g}: cap K built for {caps} ({time.time()-t0:.0f}s)")
            out = dict(common, N=N, caps=np.array(caps), SA=np.array([SA[c] for c in caps]), h_c=Hs["h_c"], floor=floor)
            for Q in QS:
                V, L, Cl = TB[Q]
                kb, Lam = kbar_and_dipole(N, Q, components(N, Q, V, L), L, Kb, caps, h, floor)
                for c in caps:
                    out[f"kb{Q}_{c}"] = kb[c]
                out[f"Lam{Q}"] = Lam
                if Q == 0:        # hemisphere dipole between H eigenvectors (for the generator-selected T of H)
                    VH, LH = Hs["V0"], Hs["L0"]
                    _, out["LamH0"] = kbar_and_dipole(N, 0, components(N, 0, VH, LH, Ms=(0, 1, -1)), LH, Kb, [h], h, floor)
                log(f"  Q={Q}: n={V.shape[1]} kbar + dipole done ({time.time()-t0:.0f}s)")
            path = os.path.join(HERE, "data", f"drec3_N{N}_{tag}.npz")
            np.savez(path, **out)
            log(f"done {time.time()-t0:.0f}s -> {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def analyze3():
    """Spectrum, OPE ratios and fidelities: H eigenstates vs D_rec (schemes C, G) for the free complex scalar.

Reads data/hspec_N{N}.npz and data/drec3_N{N}_{tag}.npz.  Everything here is cheap (matrices of size |B|).
States: 0, S = |phi|^2, J, dS, T (lowest (Q,L,C) = (0,2,+)), dJ, phi, dphi, P = phi^2, dP.
T_proj: lowest D_rec state in the (0,2,+) sector orthogonal to d = P_(0,2,+) Lambda |dS_rec> (hemisphere dipole);
T_gen (H): the vector of span{lowest two (0,2,+) H states} orthogonal to P_span Lambda |dS_H>.
usage: python -B analyze3.py N [tag=std] [--json]

[research file: eb_drec/examples/free_scalar/analyze3.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/analyze3.py'))); sys.path.insert(0, HERE)
    C = globals()['o2core']()   # was: import o2core as C
    _exact = globals()['exact'](); OPE_EXACT, table = _exact.OPE_EXACT, _exact.table   # was: from exact import OPE_EXACT, table

    S15, S32 = np.sqrt(15 / 8), np.sqrt(1.5)
    SCHEMES = {"C": ("V", "dA", "C"), "G": ("V", "dA", "G")}
    EXACT = table(4.0)
    SEC = {"0": (0, 0, 1, 0), "S": (0, 0, 1, 1), "J": (0, 1, -1, 0), "dS": (0, 1, 1, 0), "T": (0, 2, 1, 0),
           "T2": (0, 2, 1, 1), "dJ": (0, 2, -1, 0), "phi": (1, 0, 0, 0), "dphi": (1, 1, 0, 0), "phi3": (1, 0, 0, 1),
           "P": (2, 0, 0, 0), "dP": (2, 1, 0, 0), "S2": (0, 0, 1, 2)}
    DEX = {"0": 0, "S": 1, "J": 2, "dS": 2, "T": 3, "T2": 3, "dJ": 3, "phi": 0.5, "dphi": 1.5, "phi3": 1.5, "P": 1, "dP": 2, "S2": 2}


    def load(N, tag="std"):
        Hz = np.load(os.path.join(HERE, "data", f"hspec_N{N}.npz"))     # eigenvectors not needed here (lazy npz)
        H = {k: Hz[k] for k in Hz.files if not k.startswith("V")}
        R = dict(np.load(os.path.join(HERE, "data", f"drec3_N{N}_{tag}.npz")))
        return H, R


    def rec_eig(R, N, caps, conds):
        w = C.lam(caps, N, conds)
        ev, vec, lab = {}, {}, {}
        for Q in (0, 1, 2):
            D = sum(wi * R[f"kb{Q}_{c}"] for c, wi in zip(caps, w))
            L, Cl = R[f"L{Q}"], R[f"C{Q}"]
            n = len(L); e = np.zeros(n); U = np.zeros((n, n))
            for key in set(zip(L.tolist(), Cl.tolist())):
                ii = np.nonzero((L == key[0]) & (Cl == key[1]))[0]
                ee, uu = np.linalg.eigh(D[np.ix_(ii, ii)]); e[ii] = ee; U[np.ix_(ii, ii)] = uu
            ev[Q], vec[Q], lab[Q] = e, U, (L, Cl)
            ev[f"D{Q}"] = D
        return ev, vec, lab, w


    def pick(E, L, Cl, l, c, k):
        idx = [i for i in np.argsort(E) if L[i] == l and Cl[i] == c]
        return idx[k] if k < len(idx) else None


    def states_rec(ev, vec, lab):
        out = {}
        for name, (Q, l, c, k) in SEC.items():
            i = pick(ev[Q], *lab[Q], l, c, k)
            out[name] = (Q, vec[Q][:, i], ev[Q][i]) if i is not None else None
        return out


    def states_H(H):
        out = {}
        for name, (Q, l, c, k) in SEC.items():
            i = pick(H[f"E{Q}"], H[f"L{Q}"], H[f"C{Q}"], l, c, k)
            out[name] = (Q, i, H[f"E{Q}"][i]) if i is not None else None
        return out


    def ope(me):
        """me(a, probe, b) -> <a|probe|b>; probe keys like 'v+0_01'.  Magnitudes of the eight ratios."""
        r = {}
        vac = me("phi", "v+0_01", "0")
        r["f_pps"] = me("phi", "v+0_01", "S") / vac
        den = me("0", "n00_00", "S")
        r["f_pps[n0]"] = (me("phi", "n00_11", "phi") - me("0", "n00_00", "0")) / den
        r["f_sss"] = (me("S", "n00_00", "S") - me("0", "n00_00", "0")) / den
        r["f_ppP"] = me("P", "v+0_12", "phi") / vac
        r["f_PPs"] = (me("P", "n00_22", "P") - me("0", "n00_00", "0")) / den
        r["f_ppJ"] = S32 * me("phi", "v+1_01", "J") / vac
        r["f_ppT"] = S15 * me("phi", "v+2_01", "T") / vac
        r["f_ssT"] = S15 * me("S", "n02_00", "T") / den
        return {k: abs(v) for k, v in r.items()}


    def analyse(N, tag="std", verbose=True):
        H, R = load(N, tag)
        h = N // 2; caps = (h - 2, h - 1, h)
        E0 = H["E0"][0]
        sH = states_H(H)
        res = {"N": N, "tag": tag, "h_c": float(H["h_c"]), "basis": {Q: int(len(R[f"L{Q}"])) for Q in (0, 1, 2)}}
        # --- H ---
        gH = {k: float(v[2] - E0) for k, v in sH.items() if v is not None}
        res["H"] = {"gap": gH}
        def meH(a, probe, b, sub=None):
            sub = sub or {}
            qa, qb = sH[a][0], sH[b][0]
            key = probe
            M = R["HH_" + key]
            if a in sub or b in sub:
                raise KeyError
            return float(M[sH[a][1], sH[b][1]])
        res["H"]["ope"] = ope(meH)
        # capture of H states by B
        res["capture"] = {k: float(np.sum(R[f"XH{v[0]}"][:, v[1]] ** 2)) for k, v in sH.items() if v is not None}
        # generator-selected T of H.  d_H = P_(0,2,+) Lambda_H |dS_H> over all computed (0,2,+) H states (the H analogue
        # of the reconstructed d).  T_gen = lowest H state in span{computed (0,2,+) H states} orthogonal to d_H (the H
        # analogue of T_proj); T_gen2 = the same inside the span of the lowest two (0,2,+) H states only.
        LamH = R["LamH0"]; iT, iT2, idS = sH["T"][1], sH["T2"][1], sH["dS"][1]
        EHv = H["E0"]; m2 = (H["L0"] == 2) & (H["C0"] == 1); i2 = np.nonzero(m2)[0]
        dH = np.where(m2, LamH[:, idS], 0.0); dH /= np.linalg.norm(dH)
        Qp = np.eye(len(i2)) - np.outer(dH[i2], dH[i2]); U_, sv, _ = np.linalg.svd(Qp); Cb = U_[:, sv > 0.5]
        e_, W_ = np.linalg.eigh(Cb.T @ np.diag(EHv[i2] - E0) @ Cb)
        tH = np.zeros(len(EHv)); tH[i2] = Cb @ W_[:, 0]
        d2 = LamH[[iT, iT2], idS]; d2 = d2 / np.linalg.norm(d2)
        tH2 = np.zeros(len(EHv)); tH2[[iT, iT2]] = [-d2[1], d2[0]]
        def meHv(tv):
            def f(a, probe, b):
                M = R["HH_" + probe]
                va = np.zeros(M.shape[0]); vb = np.zeros(M.shape[1])
                if a == "T": va[:] = tv
                else: va[sH[a][1]] = 1
                if b == "T": vb[:] = tv
                else: vb[sH[b][1]] = 1
                return float(va @ M @ vb)
            return f
        res["H"]["ope_Tgen"] = {k: v for k, v in ope(meHv(tH)).items() if k in ("f_ppT", "f_ssT")}
        res["H"]["ope_Tgen2"] = {k: v for k, v in ope(meHv(tH2)).items() if k in ("f_ppT", "f_ssT")}
        res["H"]["Tgen_weights"] = {"T_H": float(tH[iT] ** 2), "T2_H": float(tH[iT2] ** 2)}
        res["H"]["Tgen_mix"] = float(tH2[iT2] ** 2)
        res["H"]["gap"]["Tgen"] = float(e_[0]); res["H"]["gap"]["Tgen2"] = float(tH2 @ ((EHv - E0) * tH2))
        res["H"]["F_Tgen_Tgen2"] = float((tH @ tH2) ** 2)
        dHB = R["XH0"] @ dH                                     # coordinates of d_H in B
        tco = None
        res["H"]["w_dH_in_TH"] = float(dH[iT] ** 2); res["H"]["w_dH_in_T2H"] = float(dH[iT2] ** 2)
        # --- reconstruction ---
        for sc, conds in SCHEMES.items():
            ev, vec, lab, w = rec_eig(R, N, caps, conds)
            sR = states_rec(ev, vec, lab)
            e0 = sR["0"][2]
            out = {"w": list(map(float, w)), "sum_abs_w": float(np.abs(w).sum()), "caps": list(caps)}
            out["gap"] = {k: float(v[2] - e0) for k, v in sR.items() if v is not None}
            # fidelities with H states
            fid = {}
            for k, v in sR.items():
                if v is None or sH.get(k) is None or v[0] != sH[k][0]:
                    continue
                fid[k] = float((R[f"XH{v[0]}"][:, sH[k][1]] @ v[1]) ** 2)
            out["fid"] = fid
            def me_r(a, probe, b, st=sR, vac0=False):
                va = st[a][1]; vb = st[b][1]
                if vac0 and a == "0": va = R["XH0"][:, 0]
                if vac0 and b == "0": vb = R["XH0"][:, 0]
                return float(va @ R["BB_" + probe] @ vb)
            out["ope"] = ope(me_r)
            out["ope_vac0"] = ope(lambda a, p, b: me_r(a, p, b, vac0=True))
            out["fid"]["0_vs_input"] = float((R["XH0"][:, 0] @ sR["0"][1]) ** 2)
            # descendant projection of T with the hemisphere dipole
            L0, C0 = lab[0]; D0 = ev["D0"]; Lam = R["Lam0"]
            iiT = np.nonzero((L0 == 2) & (C0 == 1))[0]
            dv = (Lam @ sR["dS"][1])[iiT]; frac = float(dv @ dv / np.sum((Lam @ sR["dS"][1])[L0 == 2] ** 2))
            dv /= np.linalg.norm(dv)
            Qp = np.eye(len(iiT)) - np.outer(dv, dv); U_, sv, _ = np.linalg.svd(Qp); Cb = U_[:, sv > 0.5]
            ee, WW = np.linalg.eigh(Cb.T @ D0[np.ix_(iiT, iiT)] @ Cb)
            tvec = np.zeros(len(L0)); tvec[iiT] = Cb @ WW[:, 0]
            sP = dict(sR); sP["T"] = (0, tvec, ee[0] + 0)
            out["ope_Tproj"] = {k: v for k, v in ope(lambda a, p, b: me_r(a, p, b, st=sP)).items() if k in ("f_ppT", "f_ssT")}
            out["fid"]["Tproj_vs_TH"] = float((R["XH0"][:, iT] @ tvec) ** 2)
            out["fid"]["Tproj_vs_T2H"] = float((R["XH0"][:, iT2] @ tvec) ** 2)
            tg = R["XH0"] @ tH
            out["fid"]["Tproj_vs_TgenH"] = float((tg @ tvec) ** 2)
            out["fid"]["Trec_vs_TgenH"] = float((tg @ sR["T"][1]) ** 2)
            out["fid"]["d_vs_T2H"] = float((R["XH0"][:, iT2][iiT] @ dv) ** 2)
            out["d_frac_in_C+"] = frac
            out["gap"]["Tproj"] = float(ee[0] - e0)
            out["fid"]["w_dH_in_Trec"] = float((dHB @ sR["T"][1]) ** 2)
            out["fid"]["w_dH_in_Tproj"] = float((dHB @ tvec) ** 2)
            res[sc] = out
        if verbose:
            report(res)
        return res


    def report(res):
        N = res["N"]
        print(f"=== N={N} tag={res['tag']}  basis {res['basis']}  h_c={res['h_c']:.6f}")
        cols = [("H", res["H"]["gap"]), ("C", res["C"]["gap"]), ("G", res["G"]["gap"])]
        for cal in ("J", "T"):
            print(f"  spectrum calibrated on {cal} (= {DEX[cal]}):   exact | H | rec C | rec G")
            for k in SEC:
                if k == "0": continue
                row = [f"{DEX[k]:5.2f}"]
                for _, g in cols:
                    row.append(f"{DEX[cal] * g[k] / g[cal]:7.4f}" if k in g else "   -   ")
                print(f"    {k:5s} " + " ".join(row))
        print("  fidelities |<H|rec>|^2 (C, G):")
        for k in res["C"]["fid"]:
            print(f"    {k:15s} {res['C']['fid'][k]:.5f} {res['G']['fid'].get(k, float('nan')):.5f}")
        print("  OPE:     exact      H     rec C    rec G   (vac0: C G)")
        for k in OPE_EXACT:
            print(f"    {k:10s} {OPE_EXACT[k]:7.4f} {res['H']['ope'][k]:7.4f} {res['C']['ope'][k]:7.4f} {res['G']['ope'][k]:7.4f}"
                  f"   {res['C']['ope_vac0'][k]:7.4f} {res['G']['ope_vac0'][k]:7.4f}")
        print(f"  T-projected: H_gen f_ppT {res['H']['ope_Tgen']['f_ppT']:.4f} f_ssT {res['H']['ope_Tgen']['f_ssT']:.4f} (T2 weight {res['H']['Tgen_mix']:.3f});"
              f" rec C {res['C']['ope_Tproj']['f_ppT']:.4f} {res['C']['ope_Tproj']['f_ssT']:.4f}; rec G {res['G']['ope_Tproj']['f_ppT']:.4f} {res['G']['ope_Tproj']['f_ssT']:.4f}")
        print(f"  sum|w|: C {res['C']['sum_abs_w']:.2f}  G {res['G']['sum_abs_w']:.2f};  capture by B: " +
              " ".join(f"{k}:{v:.4f}" for k, v in res["capture"].items()))

    def main():
        N = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "std"
        r = analyse(N, tag)
        if "--json" in sys.argv:
            json.dump(r, open(os.path.join(HERE, "data", f"analysis_N{N}_{tag}.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def admix():
    """Admixture decomposition of the reconstructed states in the H eigenbasis, and single-state replacements in the
OPE ratios (the Ising 'audit A' test: are the D_rec - H differences first-order admixtures of nearby states?).

For a reconstructed state a: c_i = <H_i|a_rec> over the H eigenstates of its (Q, L, C) sector.  For a ratio R, the
first-order prediction of replacing one state a by a_rec is  dR_1 = sum_{i != a} (c_i / c_a) dR/d(admixture of H_i),
evaluated with H-H matrix elements; 'rest' is the weight of a_rec outside the computed H states.
usage: python -B admix.py N [tag=std]

[research file: eb_drec/examples/free_scalar/admix.py]
    """
    import sys, os, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/admix.py'))); sys.path.insert(0, HERE)
    A = globals()['analyze3']()   # was: import analyze3 as A

    S32, S15 = np.sqrt(1.5), np.sqrt(15 / 8)
    # ratio: (prefactor, numerator (a, probe, b), denominator (a, probe, b))
    RATIOS = {"f_pps": (1, ("phi", "v+0_01", "S"), ("phi", "v+0_01", "0")),
              "f_ppP": (1, ("P", "v+0_12", "phi"), ("phi", "v+0_01", "0")),
              "f_ppJ": (S32, ("phi", "v+1_01", "J"), ("phi", "v+0_01", "0"))}


    def run(N, tag="std", out=None):
        H, R = A.load(N, tag); h = N // 2; caps = (h - 2, h - 1, h)
        sH = A.states_H(H); E0 = H["E0"][0]; gJ = H["E0"][sH["J"][1]] - E0
        res = {}
        for sc in ("C", "G"):
            ev, vec, lab, w = A.rec_eig(R, N, caps, A.SCHEMES[sc]); sR = A.states_rec(ev, vec, lab)
            coef = {}
            print(f"=== N={N} scheme {sc}: admixtures |c_i|^2 of H states (J-calibrated H energies)")
            for k in ("0", "S", "phi", "P", "J", "dS", "dphi"):
                Q = sR[k][0]; X = R[f"XH{Q}"]; c = X.T @ sR[k][1]
                same = (H[f"L{Q}"] == A.SEC[k][1]) & (H[f"C{Q}"] == A.SEC[k][2])
                c = c * same; coef[k] = c
                main = sH[k][1]; order = [i for i in np.argsort(-c ** 2) if i != main][:3]
                rest = 1 - np.sum(c ** 2)
                print(f"  {k:5s} main {c[main]**2:.5f}; " + ", ".join(f"H@{2*(H[f'E{Q}'][i]-E0)/gJ:.3f}: {c[i]**2:.5f}" for i in order)
                      + f"; outside computed H states {rest:.5f}")
            # matrix elements with any mix of H / rec states
            def vecs(name, rec, side_Q):
                Q = sR[name][0]
                if rec:
                    return ("B", sR[name][1])
                v = np.zeros(len(H[f"E{Q}"])); v[sH[name][1]] = 1; return ("H", v)
            def me(a, probe, b, recset):
                ta, va = vecs(a, a in recset, None); tb, vb = vecs(b, b in recset, None)
                M = R[f"{ta}{tb}_" + probe]
                return float(va @ M @ vb)
            rr = {}
            for name, (pf, num, den) in RATIOS.items():
                states = sorted(set([num[0], num[2], den[0], den[2]]))
                val = lambda rs: abs(pf * me(*num, rs) / me(*den, rs))
                fH, fR = val(set()), val(set(states))
                single = {s: val({s}) for s in states}
                # first-order prediction for replacing each single state (H-H matrix elements)
                pred = {}
                for s in states:
                    c = coef[s]; m = sH[s][1]; d = 0.0
                    for i in np.nonzero(c)[0]:
                        if i == m: continue
                        def me_i(a, probe, b):
                            Qa, Qb = sR[a][0], sR[b][0]
                            va = np.zeros(len(H[f"E{Qa}"])); vb = np.zeros(len(H[f"E{Qb}"]))
                            va[i if a == s else sH[a][1]] = 1; vb[i if b == s else sH[b][1]] = 1
                            return float(va @ R["HH_" + probe] @ vb)
                        dn = me_i(*num) if s in (num[0], num[2]) else 0.0
                        dd = me_i(*den) if s in (den[0], den[2]) else 0.0
                        n0, d0 = me(*num, set()), me(*den, set())
                        d += (c[i] / c[m]) * (dn / d0 - n0 * dd / d0 ** 2)
                    pred[s] = abs(pf) * d * np.sign(me(*num, set()) / me(*den, set()))
                rr[name] = dict(H=fH, rec=fR, single=single, first_order=pred)
                print(f"  {name}: H {fH:.4f}  all-rec {fR:.4f} ({100*(fR/fH-1):+.2f}%);  replace one: " +
                      ", ".join(f"{s}->{100*(single[s]/fH-1):+.2f}% (1st order {100*pred[s]/fH:+.2f}%)" for s in states))
            res[sc] = {"ratios": rr, "weights": {k: float(coef[k][sH[k][1]] ** 2) for k in coef}}
        if out:
            json.dump(res, open(out, "w"), indent=1)
        return res

    def main():
        N = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else "std"
        run(N, tag, os.path.join(HERE, "data", f"admix_N{N}_{tag}.json"))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def es_counts3():
    """Cap Schmidt spectrum of the ED ground state of the GZWH Gauss model, which sets the MPS bond dimension per cut.

The cut after the top l orbitals is a bond of the orbital-ordered MPS, so the number of rho_A eigenvalues above t is
the chi needed there at truncation t. Blocks are labelled (n_A, m_A, Q_A); the vacuum is lowest in hspec's Q=0 list.
usage: python -B es_counts3.py N [N ...]   -> prints a table and writes data/es_counts.json

[research file: eb_drec/examples/free_scalar/es_counts3.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/es_counts3.py'))); sys.path.insert(0, HERE)
    C = globals()['o2core']()   # was: import o2core as C

    TH = (1e-6, 1e-8, 1e-10, 1e-12)


    def counts(N):
        st = C.sector(N, 0, 0).states
        with np.load(os.path.join(HERE, "data", f"hspec_N{N}.npz")) as z:
            assert np.argmin(z["E0"]) == 0
            psi = np.array(z["V0"][:, 0])
        rows = []
        for lA in range(1, N // 2 + 1):
            bi = C.block_index(st, N, lA, C.a_keys(lA)); w = []; dmax = 0
            for k, (idx, ia, ib, dA, dB) in bi.items():
                Pm = np.zeros((dA, dB)); Pm[ia, ib] = psi[idx]
                w.append(np.linalg.eigvalsh(Pm @ Pm.T)); dmax = max(dmax, min(dA, dB))
            w = np.sort(np.concatenate(w))[::-1]; w /= w.sum(); wp = w[w > 1e-300]
            rows.append(dict(l=lA, n=[int(np.sum(w > t)) for t in TH], rank=int(len(w)), block_max=int(dmax),
                             disc=[float(w[w <= t].sum()) for t in TH], S=float(-(wp * np.log(wp)).sum())))
        return rows

    def main():
        out = {}
        p = os.path.join(HERE, "data", "es_counts.json")
        if os.path.exists(p):
            out = json.load(open(p))
        for N in map(int, sys.argv[1:]):
            r = counts(N); out[str(N)] = r
            print(f"N={N}: l | #w > " + ", ".join(f"{t:.0e}" for t in TH) + " | rank | S | discarded below 1e-10, 1e-12")
            for x in r:
                print(f"  {x['l']:2d} | " + " ".join(f"{c:7d}" for c in x["n"]) +
                      f" | {x['rank']:7d} | {x['S']:.4f} | {x['disc'][2]:.1e} {x['disc'][3]:.1e}", flush=True)
            json.dump(out, open(p, "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def compare():
    """Compact comparison of analysis runs: python -B compare.py N:tag [N:tag ...]

[research file: eb_drec/examples/free_scalar/compare.py]
    """
    import sys, numpy as np
    sys.path.insert(0, '.')
    A = globals()['analyze3']()   # was: import analyze3 as A
    _exact = globals()['exact'](); OPE_EXACT = _exact.OPE_EXACT   # was: from exact import OPE_EXACT
    KS = ["S", "phi", "dphi", "phi3", "P", "dS", "T", "dJ", "S2"]
    OK = list(OPE_EXACT)

    def main():
        runs = [a.split(":") for a in sys.argv[1:]]
        for sc in ("C", "G"):
            print(f"--- scheme {sc} (J-calibrated dimensions; OPE magnitudes; Tp = descendant-projected T)")
            print(f"{'run':22s} " + " ".join(f"{k:>6s}" for k in KS) + " | " + " ".join(f"{k[2:]:>8s}" for k in OK) + "   ppTp   ssTp  sum|w|")
            for N, tag in runs:
                r = A.analyse(int(N), tag, verbose=False); g = r[sc]["gap"]; o = r[sc]["ope"]
                print(f"{N+':'+tag:22s} " + " ".join(f"{2*g[k]/g['J']:6.3f}" for k in KS) + " | " +
                      " ".join(f"{o[k]:8.4f}" for k in OK) + f" {r[sc]['ope_Tproj']['f_ppT']:6.4f} {r[sc]['ope_Tproj']['f_ssT']:6.4f} {r[sc]['sum_abs_w']:6.2f}")
            print(f"{'H':22s} " + " ".join(f"{2*r['H']['gap'][k]/r['H']['gap']['J']:6.3f}" for k in KS) + " | " +
                  " ".join(f"{r['H']['ope'][k]:8.4f}" for k in OK) + f" {r['H']['ope_Tgen']['f_ppT']:6.4f} {r['H']['ope_Tgen']['f_ssT']:6.4f}")
            print(f"{'fid':22s} " + " ".join(f"{r[sc]['fid'].get(k, np.nan):6.3f}" for k in KS))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def make_tables():
    """Markdown tables for RESULTS.md from the analysis (python -B make_tables.py > tables.md).

[research file: eb_drec/examples/free_scalar/make_tables.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/make_tables.py'))); sys.path.insert(0, HERE)
    A = globals()['analyze3'](); X = globals()['admix']()   # was: import analyze3 as A, admix as X
    _exact = globals()['exact'](); OPE_EXACT = _exact.OPE_EXACT   # was: from exact import OPE_EXACT
    C = globals()['o2core']()   # was: import o2core as C

    def main():
        have = lambda N, tag="std": os.path.exists(os.path.join(HERE, "data", f"drec3_N{N}_{tag}.npz"))
        EVEN = [N for N in (8, 10) if have(N)]
        ODD = [N for N in (7, 9, 11) if have(N)]
        R = {N: A.analyse(N, verbose=False) for N in sorted(set(EVEN + ODD + [6]))}

        ROWS = [("phi", "φ", 0.5), ("S", "S = \\|φ\\|²", 1), ("P", "P = φ²", 1), ("dphi", "∂φ", 1.5), ("phi3", "φ\\|φ\\|²", 1.5),
                ("dS", "∂S", 2), ("dP", "∂P", 2), ("S2", "\\|φ\\|⁴", 2), ("dJ", "∂J", 3), ("Tgen|Tproj", "T (projected)", 3),
                ("T", "lowest (0,2,+)", 3)]
        OROWS = [("f_pps", "f_{φφ*S}  [v⁺ probe]"), ("f_ppP", "f_{φφP*}  [v⁺]"), ("f_ppJ", "f_{φφ*J}  [v⁺, l=1]"),
                 ("f_pps[n0]", "f_{φφ*S}  [n₀ diagonal]"), ("f_sss", "f_{SSS}  [n₀ diagonal]"), ("f_PPs", "f_{PP*S}  [n₀ diagonal]"),
                 ("f_ppT", "f_{φφ*T}  [v⁺, l=2], T projected"), ("f_ssT", "f_{SST}  [n₀, l=2], T projected"),
                 ("f_ppT_raw", "f_{φφ*T}, lowest (0,2,+)"), ("f_ssT_raw", "f_{SST}, lowest (0,2,+)")]


        def gapJ(g, k):
            if k == "Tgen|Tproj":
                k = "Tgen" if "Tgen" in g else "Tproj"
            return 2 * g[k] / g["J"] if k in g else float("nan")


        def ope_of(r, col, k):
            if col == "H":
                if k in ("f_ppT", "f_ssT"): return r["H"]["ope_Tgen"][k]
                if k.endswith("_raw"): return r["H"]["ope"][k[:-4]]
                return r["H"]["ope"][k]
            if k in ("f_ppT", "f_ssT"): return r[col]["ope_Tproj"][k]
            if k.endswith("_raw"): return r[col]["ope"][k[:-4]]
            return r[col]["ope"][k]


        def spectrum(Ns, title):
            print(f"\n**{title}** (J calibrated to Δ_J = 2; T row: generator-selected T for H, descendant-projected T_proj for D_rec)\n")
            print("| state | exact | " + " | ".join(f"H N={N} | C N={N} | G N={N}" for N in Ns) + " |")
            print("|---|---|" + "---|" * (3 * len(Ns)))
            for k, name, ex in ROWS:
                cells = []
                for N in Ns:
                    r = R[N]
                    cells += [f"{gapJ(r['H']['gap'], k):.3f}", f"{gapJ(r['C']['gap'], k):.3f}", f"{gapJ(r['G']['gap'], k):.3f}"]
                print(f"| {name} | {ex} | " + " | ".join(cells) + " |")


        def opetab(Ns, title):
            print(f"\n**{title}** (magnitudes; exact = free complex scalar, conventions of exact.py)\n")
            print("| ratio | exact | " + " | ".join(f"H N={N} | C N={N} | G N={N}" for N in Ns) + " |")
            print("|---|---|" + "---|" * (3 * len(Ns)))
            for k, name in OROWS:
                ex = OPE_EXACT[k.replace("_raw", "")]
                cells = []
                for N in Ns:
                    r = R[N]; h = ope_of(r, "H", k)
                    cells += [f"{h:.4f}"] + [f"{ope_of(r, sc, k):.4f} ({100*(ope_of(r, sc, k)/h-1):+.1f}%)" for sc in "CG"]
                print(f"| {name} | {ex:.4f} | " + " | ".join(cells) + " |")


        def fidtab(Ns):
            print("\n**Fidelities |⟨α_H|α_rec⟩|²** (T: projected T_proj vs generator-selected T_gen of H)\n")
            keys = [("0", "vacuum (rec vs H)"), ("phi", "φ"), ("S", "S"), ("P", "P"), ("J", "J"), ("dphi", "∂φ"), ("dS", "∂S"),
                    ("dP", "∂P"), ("dJ", "∂J"), ("phi3", "φ\\|φ\\|²"), ("S2", "\\|φ\\|⁴"), ("Tproj_vs_TgenH", "T_proj vs T_gen"),
                    ("Trec_vs_TgenH", "lowest (0,2,+) rec vs T_gen")]
            print("| state | " + " | ".join(f"C N={N} | G N={N}" for N in Ns) + " |")
            print("|---|" + "---|" * (2 * len(Ns)))
            for k, name in keys:
                print(f"| {name} | " + " | ".join(f"{R[N][sc]['fid'][k]:.4f}" for N in Ns for sc in "CG") + " |")


        def checks():
            print("\n**Checks at fixed N** (scheme G unless stated; OPE magnitudes; T projected)\n")
            ks = ["f_pps", "f_ppP", "f_ppJ", "f_pps[n0]", "f_sss", "f_ppT", "f_ssT"]
            print("| N | variant | " + " | ".join(ks) + " | Δ_S | Δ_\\|φ\\|⁴ | F_S | F_T |")
            print("|---|---|" + "---|" * (len(ks) + 4))
            for N in EVEN + [N for N in (11,) if have(N)]:
                for tag, name in (("std", "default (p_min 1e-14, 5 two-body channels)"), ("std_f1e-08", "p_min = 1e-8"),
                                  ("std_f1e-10", "p_min = 1e-10"), ("std_f1e-12", "p_min = 1e-12"),
                                  ("std_f1e-16", "p_min = 1e-16"), ("ch1n0jzvpwpvmwmpppm", "all 9 two-body channels")):
                    if not have(N, tag): continue
                    for sc in ("G", "C"):
                        r = A.analyse(N, tag, verbose=False)
                        o = {k: ope_of(r, sc, k) for k in ks}
                        print(f"| {N} | {name}, scheme {sc} | " + " | ".join(f"{o[k]:.4f}" for k in ks) +
                              f" | {gapJ(r[sc]['gap'], 'S'):.3f} | {gapJ(r[sc]['gap'], 'S2'):.3f} | {r[sc]['fid']['S']:.4f} | {r[sc]['fid']['Tproj_vs_TgenH']:.3f} |")


        def vac0(Ns):
            print("\n**Input |0⟩ vs reconstructed vacuum** in the ratios (scheme: rec vacuum → input vacuum)\n")
            ks = ["f_pps", "f_pps[n0]", "f_sss", "f_ppP", "f_ppJ"]
            print("| N | scheme | " + " | ".join(ks) + " |")
            print("|---|---|" + "---|" * len(ks))
            for N in Ns:
                for sc in "CG":
                    r = R[N]
                    print(f"| {N} | {sc} | " + " | ".join(f"{r[sc]['ope'][k]:.4f} → {r[sc]['ope_vac0'][k]:.4f}" for k in ks) + " |")


        def cond(Ns):
            print("\n**Weights and conditioning** (caps (N/2−2, N/2−1, N/2) for even N, (⌊N/2⌋−2, ⌊N/2⌋−1, ⌊N/2⌋) for odd N)\n")
            print("| N | caps | w (C) | Σ\\|w\\| (C) | w (G) | Σ\\|w\\| (G) | trial space (Q=0,1,2) |")
            print("|---|---|---|---|---|---|---|")
            for N in sorted(R):
                r = R[N]
                print(f"| {N} | {tuple(r['C']['caps'])} | {', '.join(f'{x:.2f}' for x in r['C']['w'])} | {r['C']['sum_abs_w']:.2f} | "
                      f"{', '.join(f'{x:.2f}' for x in r['G']['w'])} | {r['G']['sum_abs_w']:.2f} | {r['basis'][0]}, {r['basis'][1]}, {r['basis'][2]} |")


        def admixtab(Ns):
            print("\n**Single-state replacements** (change of the ratio when only that state is reconstructed; first-order "
                  "prediction from H–H matrix elements in brackets)\n")
            print("| N | scheme | ratio | all rec vs H | " + "replace 0 | replace φ | replace S / P / J |")
            print("|---|---|---|---|---|---|---|")
            import io, contextlib
            for N in Ns:
                with contextlib.redirect_stdout(io.StringIO()):
                    ad = X.run(N)
                for sc in "CG":
                    for name, (pf, num, den) in X.RATIOS.items():
                        d = ad[sc]["ratios"][name]; fH = d["H"]
                        third = [s for s in d["single"] if s not in ("0", "phi")][0]
                        cell = lambda s: f"{100*(d['single'][s]/fH-1):+.2f}% ({100*d['first_order'][s]/fH:+.2f}%)"
                        print(f"| {N} | {sc} | {name} | {100*(d['rec']/fH-1):+.2f}% | {cell('0')} | {cell('phi')} | {third}: {cell(third)} |")


        def model():
            print("\n**Model and sizes**\n")
            print("| N | dim (Q=0, L_z=0) | dim (Q=1) | dim (Q=2) | h_c |")
            print("|---|---|---|---|---|")
            for N in sorted(R):
                print(f"| {N} | {C.sector(N,0,0).dim} | {C.sector(N,0,1).dim} | {C.sector(N,0,2).dim} | {R[N]['h_c']:.6f} |")


        if True:
            model()
            cond(sorted(R))
            spectrum(EVEN, "Spectrum, even N")
            if ODD: spectrum(ODD, "Spectrum, odd N")
            opetab(EVEN, "OPE ratios, even N")
            if ODD: opetab(ODD, "OPE ratios, odd N")
            fidtab(EVEN + ODD)
            checks()
            vac0(EVEN + [N for N in (11,) if N in R])
            admixtab(EVEN + [N for N in (11,) if N in R])

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_free():
    """Scheme F (full modular Hamiltonian) for the free complex scalar of the Letter (Gauss model, exact diagonalization).

Uses the production run of examples/free_scalar: H eigenvectors data/hspec_N{N}.npz and D_rec data
data/drec3_N{N}_std.npz (trial space, Kbar of caps <= N/2, probes, hemisphere dipole Lam of cap floor(N/2)).
  * |0> = hspec V0[:, 0]; the trial space is rebuilt with drec3.build_trial (same channels, same cut), and its labels
    are checked against the stored ones;
  * caps l_F and N - l_F in low-rank form (fm_drec.cap_lowrank / gram_lowrank), rotation-averaged with the same
    M = -2..2 ladders (drec3.components); the rebuilt Kbar_{l_F} is compared with the stored one (coordinates check);
  * scheme F: D = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F), Vhat = -2 pi cot theta, l_F = N/2 - 1 (even N),
    (N-1)/2 (odd N);
  * analysis: analyze3.analyse with F added as a third scheme (same states, probes and descendant projection with
    the stored dipole of cap floor(N/2), as in the Letter); C and G are recomputed and compared with production.
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_free.py N [floors=1e-14]
       -> full_modular/data/fm_free_N{N}.json

[research file: eb_drec/full_modular/fm_free.py]
    """
    import os, sys, json, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_free.py')))
    EB = os.path.dirname(HERE)
    FSD = os.path.join(EB, "examples", "free_scalar")
    sys.path.insert(0, FSD)
    C = globals()['o2core']()   # was: import o2core as C
    D3 = globals()['drec3']()   # was: import drec3 as D3
    A = globals()['analyze3']()   # was: import analyze3 as A
    sys.path.insert(0, HERE)
    _fm_drec = bootstrap.fm_drec(); cap_lowrank, gram_lowrank, geo_hat = _fm_drec.cap_lowrank, _fm_drec.gram_lowrank, _fm_drec.geo_hat   # was: from fm_drec import cap_lowrank, gram_lowrank, geo_hat


    def rss():
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


    def main():
        N = int(sys.argv[1]); h = N // 2
        floors = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1e-14").split(",")]
        lF = h - 1 if N % 2 == 0 else h; cF = N - lF
        t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:7.1f}s {rss():5.2f}GB] {m}", flush=True)
        Hs = np.load(os.path.join(FSD, "data", f"hspec_N{N}.npz"))
        psi0 = Hs["V0"][:, 0].copy(); del Hs
        St = dict(np.load(os.path.join(FSD, "data", f"drec3_N{N}_std.npz")))
        assert float(St.get("floor", 1e-14)) == 1e-14 and lF in St["caps"].tolist(), "production file lacks the cap l_F"
        TB = D3.build_trial(N, psi0, D3.DEFAULT2.split(","))
        for Q in D3.QS:
            assert (TB[Q][1] == St[f"L{Q}"]).all() and (TB[Q][2] == St[f"C{Q}"]).all(), f"trial labels differ, Q={Q}"
        log(f"N={N}: trial space " + " ".join(f"Q{Q}:{TB[Q][0].shape[1]}" for Q in D3.QS) + f", caps l_F={lF}, N-l_F={cF}")
        b00 = C.sector(N, 0, 0)
        LR = {(c, f): cap_lowrank(psi0, C.block_index(b00.states, N, c, C.a_keys(c)), f) for c in (lF, cF) for f in floors}
        log("caps in low-rank form")
        kb, kw = {}, {}
        for Q in D3.QS:
            V, L, Cl = TB[Q]; n = len(L)
            tot = {k: np.zeros((n, n)) for k in LR}; ker = {f: np.zeros((n, n)) for f in floors}
            for M, ix, Vm in D3.components(N, Q, V, L):
                for c in (lF, cF):
                    bi = C.block_index(C.sector(N, M, Q).states, N, c, C.a_keys(c))
                    for f in floors:
                        GK, GKer = gram_lowrank(Vm, bi, *LR[(c, f)])
                        tot[(c, f)][np.ix_(ix, ix)] += GK
                        if c == cF:
                            ker[f][np.ix_(ix, ix)] += GKer
            same = L[:, None] == L[None, :]
            for k, t in tot.items():
                t = t * same / (2 * L[:, None] + 1); kb[k + (Q,)] = (t + t.T) / 2
            for f, t in ker.items():
                t = t * same / (2 * L[:, None] + 1); kw[(f, Q)] = (t + t.T) / 2
            log(f"Q={Q}: n={n} done")
        chk = max(float(np.abs(kb[(lF, 1e-14, Q)] - St[f"kb{Q}_{lF}"]).max() / np.abs(St[f"kb{Q}_{lF}"]).max())
                  for Q in D3.QS) if 1e-14 in floors else None
        log(f"rebuilt Kbar_{lF} (low rank) vs stored dense: max relative deviation {chk:.1e}")
        assert chk is None or chk < 1e-6, "trial coordinates differ from the stored run"
        Vh = geo_hat(lF, N)["V"]
        prod = A.analyse(N, "std", verbose=False)                 # production (C, G) for the check, before patching
        # F as a third scheme of analyze3: weights (1/Vh, -1/Vh) on caps (l_F, N - l_F)
        lam0, rec0, load0 = C.lam, A.rec_eig, A.load
        C.lam = lambda caps, n, conds: np.array([1 / Vh, -1 / Vh]) if tuple(conds) == ("F",) else lam0(caps, n, conds)
        A.rec_eig = lambda R, n, caps, conds: rec0(R, n, (lF, cF) if tuple(conds) == ("F",) else caps, conds)
        A.SCHEMES = dict(A.SCHEMES, F=("F",))
        res = {"N": N, "lF": lF, "cF": cF, "Vhat": Vh, "check_kbar_lF": chk}
        for f in floors:
            def load(n, tag="std", f=f):
                H, R = load0(n, tag)
                for Q in D3.QS:
                    R[f"kb{Q}_{lF}"] = kb[(lF, f, Q)] if f != 1e-14 else R[f"kb{Q}_{lF}"]
                    R[f"kb{Q}_{cF}"] = kb[(cF, f, Q)]
                return H, R
            A.load = load
            r = A.analyse(N, "std", verbose=False)
            # vacuum residual of Khat in the trial space and kernel weights of the selected F states
            _, R = load(N)
            Dq = {Q: (R[f"kb{Q}_{lF}"] - R[f"kb{Q}_{cF}"]) / Vh for Q in D3.QS}
            u0 = R["XH0"][:, 0]
            r["F"]["vac_residual"] = float(np.linalg.norm(Dq[0] @ u0) / np.linalg.norm(Dq[0], 2))
            if f == 1e-14:
                r["check_CG_vs_production"] = max(abs(r[s][k][x] - prod[s][k][x]) for s in ("C", "G")
                                                  for k in ("ope", "ope_Tproj") for x in prod[s][k])
            keep = ("H", "C", "G", "F", "capture", "check_CG_vs_production") if f == 1e-14 else ("F",)
            res[f"{f:g}"] = {k: r[k] for k in keep}             # C, G only at the production floor 1e-14
            log(f"floor {f:g}: F vacuum residual {r['F']['vac_residual']:.1e}"
                + (f", C/G vs production {r['check_CG_vs_production']:.1e}" if "check_CG_vs_production" in r else ""))
        C.lam, A.rec_eig, A.load = lam0, rec0, load0
        path = os.path.join(HERE, "data", f"fm_free_N{N}.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        keys = ["f_pps", "f_ppP", "f_ppJ"]
        r = res["1e-14"] if "1e-14" in res else res[f"{floors[0]:g}"]
        print(f"\nfree scalar N={N}, scheme F caps ({lF}, {cF}), Vhat {Vh:.3f}")
        print(f"{'':10s} " + " ".join(f"{k:>8s}" for k in keys + ["f_ppT*", "f_ssT*"]) + "   (* projected T)")
        print(f"{'H':10s} " + " ".join(f"{r['H']['ope'][k]:8.4f}" for k in keys)
              + f" {r['H']['ope_Tgen']['f_ppT']:8.4f} {r['H']['ope_Tgen']['f_ssT']:8.4f}")
        for s in ("C", "G", "F"):
            print(f"{s:10s} " + " ".join(f"{r[s]['ope'][k]:8.4f}" for k in keys)
                  + f" {r[s]['ope_Tproj']['f_ppT']:8.4f} {r[s]['ope_Tproj']['f_ssT']:8.4f}"
                  + "   fid " + " ".join(f"{k}:{r[s]['fid'][k]:.4f}" for k in ("0", "phi", "S", "P", "J") if k in r[s]['fid'])
                  + f" Tproj/Tgen:{r[s]['fid']['Tproj_vs_TgenH']:.4f}")
        log(f"-> {os.path.relpath(path, EB)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def mps_plugin():
    """Plug-in of the free complex scalar (GZWH Gauss model) for the O(N)-general DMRG module ../mps_on.py.

mps_on.py did not exist on 2026-12-08, so this file fixes the model data only, as plain Python, without a module
interface. Everything below was used in the ED runs of RESULTS.md and is checked by `python -B mps_plugin.py`.

Model.   twist/onmodel config "o2gauss": Nv = 2 (psi_0, psi_+, psi_-, pairs=[(1, 2)]), alpha = 0, U = 0.148,
         N_e = N_orb = N, one field h on the psi_0 density, tuned per N.
Charges. N_e, L_z (M = sum_a a n_a, L_z = M - s N_e), Q = n_+ - n_-.  C (psi_+ <-> psi_-, sign (-1)^{# orbitals
         holding both}) is an on-site unitary per orbital, so <C> is a bond-dimension-1 MPO.
Order.   C.gauss_terms returns orbital-major modes k = 3a + f; onmodel.build_terms is flavour-major.  A cap of the
         top l orbitals is a bond of the orbital-ordered MPS (no extra Jordan-Wigner sign).

[research file: eb_drec/examples/free_scalar/mps_plugin.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/mps_plugin.py'))); sys.path.insert(0, HERE)

    MODEL = dict(config="o2gauss", model="gauss", Nv=2, pairs=[(1, 2)], twist=[1], alpha=0.0, U=0.148)

    # ---------------------------------------------------------------- critical point
    # h_c from (E_phi - E_0)/(E_dphi - E_0) = 1/3 (Delta_phi = 1/2), with each energy the LOWEST state of its sector,
    # so three DMRG ground states per h:  vac (L_z, Q) = (0, 0),  phi (0, 1),  dphi (1, 1).  See tune_hc.py.
    HC_SECTORS = {"vac": (0, 0), "phi": (0, 1), "dphi": (1, 1)}
    HC_TARGET = 1.0 / 3.0
    HC = {6: -0.06854843110798178, 7: -0.06858111636928858, 8: -0.06771969511195207, 9: -0.06753913887474575,
          10: -0.06706969069685276, 11: -0.0668704571657845}       # N <= 10 from twist/on_results, N = 11 data/hc_N11.json


    def hc_criterion(E):
        """E = {'vac': E0, 'phi': E_phi, 'dphi': E_dphi}; zero at h_c."""
        return (E["phi"] - E["vac"]) / (E["dphi"] - E["vac"]) - HC_TARGET


    def hc_guess(N):
        """Known h_c, or a linear fit in 1/N over N = 8-11 (even-odd scatter about 1e-4) as a starting bracket centre."""
        if N in HC:
            return HC[N], None
        Ns = np.array([8, 9, 10, 11]); a, b = np.polyfit(1.0 / Ns, [HC[n] for n in Ns], 1)
        g = a / N + b
        return g, (g - 1.5e-3, g + 1.5e-3)


    def terms(N, h, order="orbital"):
        """(two, mu): two-body list (k1, k2, k3, k4, V) and one-body mu, as in the ED (o2core / onmodel)."""
        if order == "orbital":
            C = globals()['o2core']()   # was: import o2core as C
            return C.gauss_terms(N, MODEL["U"], h)
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "twist"))
        OM = fuzzy.onmodel()   # was: import onmodel as OM
        fl, orbs, koff, two, mu = OM.build_terms("gauss", 2, N, 0.0, MODEL["U"], h, pairs=[(1, 2)], twist=[1])
        return two, mu


    # ---------------------------------------------------------------- H-side target states
    # name: (Q, L, C, rank in the (Q, L_z = L) sector counted from 0).  The rank is the same at N = 10 and 11 (ED), so
    # the H side needs at most 3 states per sector, 13 states in all.  C is not conserved by the DMRG: separate J (C=-)
    # from dS (C=+) by <C>.  T and T2 (= d^2 S) are exactly degenerate in the free theory: select T with the hemisphere
    # dipole generator, as analyze3.py does ("T_gen").
    # Ranks count BOTH C values.  Use the patched mps_on.py start (a superposition of product states), not a single product
    # state: that one is C-even, so J (C-odd, rank 1 of (0, 1)) is reached only through noise.  The random-unitary start in
    # potts3/potts_mps.py was a no-op; do not use it.  Gate 1 must check that J is found.
    # L = 0 labels: the lowest C-odd neutral scalar is at Delta ~ 4.0 (ED N = 10, 11), so C cannot mislabel an L = 0 target,
    # and no matrix-element C test exists (jz_00 = Q kills |0>); read <C> directly.  The risk is L: |phi|^4 (1.48 -> 1.67)
    # climbs toward dS/J (1.9, 2.0), so pick S2 as the lowest L = 0 state above S, checking L by ||J+ psi||^2, not by rank.
    TARGETS = {"0": (0, 0, 1, 0), "S": (0, 0, 1, 1), "S2": (0, 0, 1, 2),
               "dS": (0, 1, 1, 0), "J": (0, 1, -1, 1),
               "T": (0, 2, 1, 0), "T2": (0, 2, 1, 1), "dJ": (0, 2, -1, 2),
               "phi": (1, 0, 0, 0), "phi3": (1, 0, 0, 1), "dphi": (1, 1, 0, 0),
               "P": (2, 0, 0, 0), "dP": (2, 1, 0, 0)}
    DMRG_STATES = {(0, 0): 3, (0, 1): 2, (0, 2): 3, (1, 0): 2, (1, 1): 1, (2, 0): 1, (2, 1): 1}   # (Q, L_z): n_states

    # ---------------------------------------------------------------- D_rec side (as drec3.py / analyze3.py)
    TRIAL = dict(one_body="all nine flavour matrices of o2core.CHANNELS", two_body=("n0", "v+", "v-", "p+", "p-"),
                 Lmax=2, l2max=2, gram_cut=1e-10, sectors=(0, 1, 2), rotation_average="all 2L+1 components, J+ and J-")
    CAPS = lambda N: (N // 2 - 2, N // 2 - 1, N // 2)       # odd N: floor(N/2); the largest cap is then not a hemisphere
    FLOOR = 1e-14                                            # p_min; 1e-12 and 1e-16 change ratios <= 0.05% (G) at N = 11
    SCHEMES = {"C": "sum w V = 1, sum w |dA| = 0, sum w C = 0", "G": "sum w V = 1, sum w |dA| = 0, sum w G = 0"}
    CALIBRATE = ("J", 2.0)                                   # T is degenerate with d^2 S; calibrate on the current

    # ---------------------------------------------------------------- OPE estimators (fs/ope.py, Hu-He-Zhu convention)
    # probes: v+ = E(+,0) + E(0,-) (phi), n0 = E(0,0), p+ = E(+,-); f = f_std / 2^{l/2}; estimator prefactor
    # sqrt((2l+1)!)/(2^l l!).  Exact values in exact.OPE_EXACT; the ratios are analyze3.ope(...).
    PROBES = {"v+": "phi", "n0": "|phi|^2 diagonal", "p+": "phi^2"}
    RATIOS = ("f_pps", "f_ppP", "f_ppJ", "f_pps[n0]", "f_sss", "f_PPs", "f_ppT", "f_ssT")


    # ---------------------------------------------------------------- bond dimension (es_counts3.py, ED ground state)
    def chi_table():
        """Middle-cut counts at N <= 11 and a constant-factor extrapolation (upper estimate: the two-step factor has
        been falling with N) to N = 12-14, per truncation threshold 1e-8, 1e-10, 1e-12."""
        d = json.load(open(os.path.join(HERE, "data", "es_counts.json")))
        mid = {int(N): r[-1]["n"][1:] for N, r in d.items()}       # thresholds 1e-8, 1e-10, 1e-12
        out = dict(mid)
        for N in (12, 13, 14):
            f = [mid[N - 2 if N - 2 in mid else N - 4][j] / mid[N - 4 if N - 2 in mid else N - 6][j] for j in range(3)]
            base = out[N - 2]
            out[N] = [int(round(base[j] * f[j], -2)) for j in range(3)]
        return out

    def main():
        C = globals()['o2core']()   # was: import o2core as C
        two_o, mu_o = terms(8, HC[8]); two_f, mu_f = terms(8, HC[8], "flavour")
        assert len(two_o) == len(two_f) and np.isclose(np.sort(mu_o), np.sort(mu_f)).all()
        for N in (12, 13, 14):
            print(f"N={N}: h_c guess {hc_guess(N)[0]:.5f}, bracket {hc_guess(N)[1]}")
        print("middle-cut chi at 1e-8, 1e-10, 1e-12:", chi_table())

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fs_mps():
    """Free complex scalar (GZWH Gauss) through ../mps_on.py: its SPEC, a larger chi for the ground state, an L check.

The trial space, Gram ranks and probes are those of SPEC['o2wf'] (same flavours, same five two-body channels; the ED
block ranks of drec3.py are identical).  Changes: the h_c target Delta_phi = 1/2 (ratio 1/3) and the 13 H states of
mps_plugin.TARGETS (index k counts both C values; J is C-odd, rank 1 of (Q, M) = (0, 1)).

Ground-state chi: the D_rec error is set by the ground-state truncation (O(2) gate), so `run` gives the vacuum search
chi_gs and every other DMRG state chi.  The pickles live in data/mps_N{N}_chi{chi}/ (chi = the other states).

usage: python -B fs_mps.py tune N chi h_guess        -> data/mps_hc_N{N}.json
       python -B fs_mps.py run N chi_gs chi [chi_b]  -> data/fsdrec_N{N}_mps{chi}[_b{chi_b}].npz, then the L check
       python -B fs_mps.py lcheck N chi [chi_b]      -> ||J+ psi||^2 of every H state in its own (q, M) sector

[research file: eb_drec/examples/free_scalar/fs_mps.py]
    """
    import os, sys, json, pickle
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/fs_mps.py'))); EX = os.path.dirname(HERE)
    sys.path.insert(0, EX); sys.path.insert(0, HERE)
    MO = dmrg.mps_on()   # was: import mps_on as MO

    CFG = "o2gauss"


    def spec():
        sp = MO._o2_spec()
        sp["hstates"] = [("0", (0,), 0, 0, 0, 1), ("S", (0,), 0, 1, 0, 1), ("S2", (0,), 0, 2, 0, 1),
                         ("dS", (0,), 1, 0, 1, 1), ("J", (0,), 1, 1, 1, -1),
                         ("T", (0,), 2, 0, 2, 1), ("T2", (0,), 2, 1, 2, 1), ("dJ", (0,), 2, 2, 2, -1),
                         ("phi", (1,), 0, 0, 0, 0), ("phi3", (1,), 0, 1, 0, 0), ("dphi", (1,), 1, 0, 1, 0),
                         ("P", (2,), 0, 0, 0, 0), ("dP", (2,), 1, 0, 1, 0)]
        sp["criterion"] = lambda E: (E["phi"] - E["0"]) / (E["dphi"] - E["0"]) - 1.0 / 3.0
        return sp


    MO.SPEC[CFG] = spec
    assert MO.CFGS[CFG]["U"] == 0.148 and MO.CFGS[CFG]["model"] == "gauss" and MO.CFGS[CFG]["folder"] == "free_scalar"

    CHI_GS = {"v": None}
    _orig = MO.Chain.dmrg


    def _dmrg(self, occ, chi, ortho=(), init=None, **kw):
        """The vacuum search (no orthogonality, no start state) gets CHI_GS; everything else keeps chi."""
        if CHI_GS["v"] and not ortho and init is None:
            chi = CHI_GS["v"]
        return _orig(self, occ, chi, ortho=ortho, init=init, **kw)


    MO.Chain.dmrg = _dmrg


    def lcheck(N, chi, chi_b):
        """||J+ psi||^2 for each H state in its DMRG sector (M = L): zero if the state has the L that SPEC assumes."""
        hc, _ = MO.h_crit(CFG, N); ch = MO.Chain(CFG, N, hc); Jp = ch.ladder_mpo(+1)
        sd = os.path.join(HERE, "data", f"mps_N{N}_chi{chi}"); out = {}
        for (name, q, M, k, L, Cexp) in spec()["hstates"]:
            E, psi, tr, sw = pickle.load(open(os.path.join(sd, f"H_q{'_'.join(map(str, q))}_M{M}_k{k}.pkl"), "rb"))
            w = MO.apply(Jp, psi, chi_b); n2 = float(MO.ov(w, w)) / float(MO.ov(psi, psi))
            out[name] = n2; MO.log(f"L check {name} (q={q}, M={M}, k={k}, L={L}): ||J+ psi||^2 = {n2:.2e}")
        bad = {k: v for k, v in out.items() if v > 1e-6}
        json.dump(dict(N=N, chi=chi, Jplus2=out, bad=bad), open(os.path.join(HERE, "data", f"mps_lcheck_N{N}_chi{chi}.json"), "w"), indent=1)
        if bad:
            raise RuntimeError(f"L check failed (a state of higher L sits at that index): {bad}")

    def main():
        cmd, N = sys.argv[1], int(sys.argv[2])
        if cmd == "tune":
            MO.tune(CFG, N, int(sys.argv[3]), float(sys.argv[4]))
        elif cmd == "run":
            chi_gs, chi = int(sys.argv[3]), int(sys.argv[4]); chi_b = int(sys.argv[5]) if len(sys.argv) > 5 else chi
            CHI_GS["v"] = chi_gs; MO.log(f"fs_mps: ground-state chi {chi_gs}, other states {chi}, trial vectors {chi_b}")
            MO.run(CFG, N, chi, chi_b)
            CHI_GS["v"] = None; lcheck(N, chi, chi_b)
        elif cmd == "lcheck":
            chi = int(sys.argv[3]); lcheck(N, chi, int(sys.argv[4]) if len(sys.argv) > 4 else chi)
        else:
            raise SystemExit(__doc__)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fs_mps_analyze():
    """MPS (mps_on.py via fs_mps.py) against ED for the free scalar, in the conventions of analyze3.py.

Same observables as the ED tables: spectrum calibrated on J (Delta_J = 2), fidelities |<H|rec>|^2, and the eight OPE
ratios of analyze3.ope (T = lowest (0,2,+) state: the descendant projection needs the hemisphere dipole, which mps_on
does not compute).  The ED side is analyze3.analyse(N, ed_tag) at the same floor.
usage: python -B fs_mps_analyze.py N mps_tag [--floor 1e-10] [--ed ed_tag]    e.g.  10 mps1500 --floor 1e-10 --ed std_f1e-10

[research file: eb_drec/examples/free_scalar/fs_mps_analyze.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/free_scalar/fs_mps_analyze.py'))); sys.path.insert(0, HERE)
    A = globals()['analyze3']()   # was: import analyze3 as A

    PMAP = {"v+0_01": "P1_00", "v+1_01": "P1_10", "v+2_01": "P1_20", "v+0_12": "P1_00_12",
            "n00_00": "S0_00", "n02_00": "S0_20", "n00_11": "S0_00_11", "n00_22": "S0_00_22"}
    SPEC_KEYS = ["S", "P", "phi", "dphi", "phi3", "dS", "dP", "S2", "dJ", "T", "T2"]
    FID_KEYS = ["0", "S", "P", "J", "phi", "dphi", "dS", "dP", "dJ", "phi3", "S2", "T"]
    OPE_KEYS = ["f_pps", "f_ppP", "f_ppJ", "f_pps[n0]", "f_sss", "f_PPs", "f_ppT", "f_ssT"]


    def analyse_mps(N, tag, floor):
        B = dict(np.load(os.path.join(HERE, "data", f"fsdrec_N{N}_{tag}.npz"), allow_pickle=True))
        h = N // 2; caps = (h - 2, h - 1, h)
        R = {}
        for Q in (0, 1, 2):
            R[f"L{Q}"], R[f"C{Q}"] = B[f"L_Q{Q}"], B[f"C_Q{Q}"]
            for c in caps:
                R[f"kb{Q}_{c}"] = B[f"kbar_{c}_{floor:g}_Q{Q}"]
        names = {Q: list(B[f"names_Q{Q}"]) for Q in (0, 1, 2)}
        sH = {nm: (Q, names[Q].index(nm), float(B[f"eH_Q{Q}"][names[Q].index(nm)])) for Q in (0, 1, 2) for nm in names[Q]}
        E0 = sH["0"][2]
        res = {"N": N, "tag": tag, "floor": floor, "h_c": float(B["h_c"]), "chi": int(B["chi"]), "chi_b": int(B["chi_b"])}
        meH = lambda a, p, b: float(B["pH_" + PMAP[p]][sH[a][1], sH[b][1]])
        res["H"] = {"gap": {k: v[2] - E0 for k, v in sH.items()}, "ope": A.ope(meH),
                    "capture": {k: float(np.sum(B[f"ovH_Q{v[0]}"][:, v[1]] ** 2)) for k, v in sH.items()}}
        for sc, conds in A.SCHEMES.items():
            ev, vec, lab, w = A.rec_eig(R, N, caps, conds); sR = A.states_rec(ev, vec, lab); e0 = sR["0"][2]
            out = {"w": list(map(float, w)), "sum_abs_w": float(np.abs(w).sum()),
                   "gap": {k: float(v[2] - e0) for k, v in sR.items() if v is not None}, "fid": {}}
            for k, v in sR.items():
                if v is not None and k in sH and v[0] == sH[k][0]:
                    out["fid"][k] = float((B[f"ovH_Q{v[0]}"][:, sH[k][1]] @ v[1]) ** 2)
            out["ope"] = A.ope(lambda a, p, b: float(sR[a][1] @ B["pB_" + PMAP[p]] @ sR[b][1]))
            res[sc] = out
        res["trunc"] = json.loads(str(B["trunc"])); res["gram_gaps"] = json.loads(str(B["gram_gaps"]))
        return res


    def calJ(g):
        return {k: 2 * v / g["J"] for k, v in g.items()}


    def rows(M, E):
        """(part, kind, key, ED, MPS, scale): scale = |D_rec - H| at the same N (ED) for the reconstructed entries."""
        out = []
        for part in ("H", "C", "G"):
            gm, ge = calJ(M[part]["gap"]), calJ(E[part]["gap"])
            for k in SPEC_KEYS:
                if k in gm and k in ge:
                    sc = abs(calJ(E[part]["gap"])[k] - calJ(E["H"]["gap"])[k]) if part != "H" else None
                    out.append((part, "Delta", k, ge[k], gm[k], sc))
            for k in OPE_KEYS:
                if part != "H" and (k.startswith("f_ppT") or k.startswith("f_ssT")):
                    pass
                sc = abs(E[part]["ope"][k] - E["H"]["ope"][k]) if part != "H" else None
                out.append((part, "OPE", k, E[part]["ope"][k], M[part]["ope"][k], sc))
            if part != "H":
                for k in FID_KEYS:
                    if k in M[part]["fid"] and k in E[part]["fid"]:
                        out.append((part, "fid", k, E[part]["fid"][k], M[part]["fid"][k], 1 - E[part]["fid"][k]))
        return out

    def main():
        N, tag = int(sys.argv[1]), sys.argv[2]
        fl = float(sys.argv[sys.argv.index("--floor") + 1]) if "--floor" in sys.argv else 1e-14
        M = analyse_mps(N, tag, fl)
        print(f"N={N} {tag} floor={fl:g} h_c={M['h_c']:.10f} chi={M['chi']} chi_b={M['chi_b']}")
        print("trunc " + " ".join(f"{k}:{v:.0e}" for k, v in M["trunc"].items()))
        if "--ed" in sys.argv:
            E = A.analyse(N, sys.argv[sys.argv.index("--ed") + 1], verbose=False)
            worst, worst_rel = 0.0, (0.0, None)
            print("| part | kind | key | ED | MPS | MPS − ED | share of its D_rec − H (1 − F) |\n|---|---|---|---|---|---|---|")
            for (p, kd, k, e, m, sc) in rows(M, E):
                d = m - e; worst = max(worst, abs(d))
                rel = abs(d) / sc if sc else None
                if rel is not None and rel > worst_rel[0]:
                    worst_rel = (rel, f"{p} {kd} {k}")
                print(f"| {p} | {kd} | {k} | {e:.6f} | {m:.6f} | {d:+.1e} | " + (f"{rel:.1%}" if rel is not None else "") + " |")
            print(f"max |MPS - ED| = {worst:.1e}; largest share of D_rec - H = {worst_rel[0]:.1%} ({worst_rel[1]})")
            M["vs_ED"] = dict(ed_tag=sys.argv[sys.argv.index("--ed") + 1], max_abs=worst, max_share=worst_rel)
        json.dump(M, open(os.path.join(HERE, "data", f"mps_analysis_N{N}_{tag}_f{fl:g}.json"), "w"), indent=1, default=float)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


STEPS = {'mps_on': dmrg.mps_on,
         'exact': exact,
         'o2build': o2build,
         'tune_hc': tune_hc,
         'hspec': hspec,
         'drec3': drec3,
         'analyze3': analyze3,
         'admix': admix,
         'es_counts3': es_counts3,
         'compare': compare,
         'make_tables': make_tables,
         'fm_free': fm_free,
         'mps_plugin': mps_plugin,
         'fs_mps': fs_mps,
         'fs_mps_analyze': fs_mps_analyze}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
