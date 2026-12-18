"""The 3d O(2) Wilson-Fisher CFT: OPE coefficients of the order parameter, current and stress tensor from the
ground state.

The model is the O(2) member of the fuzzy-sphere O(N) family of Guo et al. (config o2wf: three flavours in the charge
basis, U = 0.270), tuned to its critical point at each size (h_c from the defect project's on_results). The steps
build the cap modular Hamiltonians and the trial space of density modes in the charge sectors Q = 0, 1, 2
(o2_drec), reconstruct D_rec in schemes C, G and F, and evaluate the estimators f_pps, f_ppt, f_ppJ, f_ppT, f_sss,
f_ssT, ... in reconstructed and Hamiltonian states (o2_analyze, fm_o2). The projection removes d^2 s from the
reconstructed stress tensor (o2_tproj, fm_o2_desc). DMRG extends the sizes to N = 12 and 13 (mps_on, fm_on_mps,
o2_mps_analyze, fm_on_mps_analyse).

Steps: o2_tune N h1 h2 [n], o2_drec N [set], o2_tproj N, fm_o2 N, fm_o2_desc N, test_o2lib [N];
DMRG: mps_on o2wf N chi [chi_b], fm_on_mps o2wf N chi [chi_b], o2_mps_analyze ..., fm_on_mps_analyse ...;
tables: o2_tables, o2_results N..., o2_dmrg_tables. All in the quantum environment (numba, TeNPy).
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
def o2lib():
    """Three-flavour (O(2) Wilson-Fisher, Guo-Zhou-Wei-He 2512.02234) version of the eb_drec pipeline.

Flavours in the charge basis (as in twist/onmodel.Flavours with pairs=[(1,2)]):
  f = 0: psi_0 (O(2) singlet), f = 1: psi_+ = (psi_1 - i psi_2)/sqrt2 (Q = +1), f = 2: psi_- (Q = -1).
Modes are ORBITAL-MAJOR here, k = 3a + f with a = m + s, so a cap of the top l orbitals (all flavours) is
the top 3l bits, exactly as the two-flavour code's k = 2a + t.  The Hamiltonian terms come unchanged from
onmodel.build_terms (flavour-major k = N f + a) and are relabelled; the spectrum is checked against
onmodel.Basis in test_o2lib.py.

Conserved: N_e = N, L_z (M = sum_a a n_a), Q = n_+ - n_-, and at Q = 0 the reflection C: psi_+ <-> psi_-
(psi_2 -> -psi_2), with Fock sign (-1)^(# orbitals holding both + and -).
Density modes n^A_{l,m} use the fs/opsfast convention (same Nsl, same (-1)^(s-m1) sqrt(2l+1) 3j).
Run with ~/anaconda3/envs/quantum/bin/python (numba).

[research file: eb_drec/examples/o2_wf/o2lib.py]
    """
    import os, sys
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    import numba as nb

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o2_wf/o2lib.py')))
    FS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # fuzzy_sphere/
    for p in (FS, os.path.join(FS, "twist")):
        if p not in sys.path:
            sys.path.insert(0, p)
    OM = fuzzy.onmodel()   # was: import onmodel as OM
    _twist = fuzzy.twist(); _build_csc, _popc, _bsearch = _twist._build_csc, _twist._popc, _twist._bsearch   # was: from twist import _build_csc, _popc, _bsearch
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    F = 3
    QF = np.array([0, 1, -1])
    U_WF, DPHI = 0.270, 0.519088          # config o2wf of twist/run_on_defect.py
    FLOOR = float(os.environ.get("EB_FLOOR", "1e-14"))


    def E(a, b):
        m = np.zeros((F, F)); m[a, b] = 1.0
        return m


    # flavour matrices (charge basis); q = charge carried by psi^+ A psi
    FLAV = {
        "S0": (E(0, 0), 0),                        # psi_0^+ psi_0 (the h operator)
        "Sv": (E(1, 1) + E(2, 2), 0),              # vector density
        "Jc": (E(1, 1) - E(2, 2), 0),              # charge density (C-odd)
        "P1": (E(1, 0) + E(0, 2), 1),              # (V_1 + i V_2)/sqrt2: order-parameter density, T-even
        "R1": (E(1, 0) - E(0, 2), 1),              # charge-1 part of i(psi_0^+ psi_a - h.c.), T-odd
        "P1m": (E(0, 1) + E(2, 0), -1),
        "R1m": (E(0, 1) - E(2, 0), -1),
        "T2": (E(1, 2), 2),                        # charge-2 tensor
        "T2m": (E(2, 1), -2),
    }
    CMAP = {"S0": ("S0", 1), "Sv": ("Sv", 1), "Jc": ("Jc", -1), "P1": ("P1m", 1), "R1": ("R1m", -1),
            "P1m": ("P1", 1), "R1m": ("R1", -1), "T2": ("T2m", 1), "T2m": ("T2", 1)}   # C A C = sign * A'


    def mode(a, f):
        return 3 * a + f


    # ------------------------------------------------------------------------------------------ basis
    class Sector:
        def __init__(self, N, Q, Lz):
            self.N, self.Q, self.Lz = N, Q, Lz
            self.s = (N - 1) / 2
            Mt = Lz + N * (N - 1) // 2
            h = N // 2
            lo = self._half(0, h)
            hi = self._half(h, N)
            out = []
            for (c, m, q), lv in lo.items():
                hv = hi.get((N - c, Mt - m, Q - q))
                if hv is None:
                    continue
                out.append(((hv[:, None] << np.int64(3 * h)) | lv[None, :]).ravel())
            self.states = np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)
            self.dim = len(self.states)
            self.nmodes = 3 * N

        @staticmethod
        def _half(a0, a1):
            n = a1 - a0
            x = np.arange(1 << (3 * n), dtype=np.int64)
            c = np.zeros_like(x); m = np.zeros_like(x); q = np.zeros_like(x)
            for j in range(n):
                for f in range(3):
                    b = (x >> np.int64(3 * j + f)) & 1
                    c += b; m += (a0 + j) * b; q += QF[f] * b
            key = (c * 4096 + m) * 256 + (q + 128)
            order = np.argsort(key, kind="stable")
            ks, st = np.unique(key[order], return_index=True)
            en = np.append(st[1:], len(order))
            out = {}
            for k, s0, s1 in zip(ks, st, en):
                kk = int(k); qq = kk % 256 - 128; kk //= 256
                out[(kk // 4096, kk % 4096, qq)] = x[order[s0:s1]]
            return out


    # ------------------------------------------------------------------------------------------ operators
    @nb.njit(cache=True)
    def _bil_count(st_from, st_to, kc, ka):
        nn = 0
        for i in range(len(st_from)):
            st = st_from[i]
            for t in range(len(kc)):
                a = ka[t]; c = kc[t]
                if not (st >> a) & 1:
                    continue
                s1 = st ^ (np.int64(1) << a)
                if (s1 >> c) & 1:
                    continue
                s1 |= np.int64(1) << c
                if _bsearch(st_to, s1) >= 0:
                    nn += 1
        return nn


    @nb.njit(cache=True)
    def _bil_fill(st_from, st_to, kc, ka, cf, nn):
        rows = np.empty(nn, np.int64); cols = np.empty(nn, np.int64); vals = np.empty(nn, np.float64)
        p = 0
        for i in range(len(st_from)):
            st = st_from[i]
            for t in range(len(kc)):
                a = ka[t]; c = kc[t]
                if not (st >> a) & 1:
                    continue
                sg = 1.0
                if _popc(st & ((np.int64(1) << a) - 1)) & 1:
                    sg = -sg
                s1 = st ^ (np.int64(1) << a)
                if (s1 >> c) & 1:
                    continue
                if _popc(s1 & ((np.int64(1) << c) - 1)) & 1:
                    sg = -sg
                s1 |= np.int64(1) << c
                j = _bsearch(st_to, s1)
                if j < 0:
                    continue
                rows[p] = j; cols[p] = i; vals[p] = cf[t] * sg; p += 1
        return rows, cols, vals


    def bilinear(sf, stt, terms):
        """sum_t coef c^+_{kc} c_{ka} from sector sf to sector stt, as CSR."""
        if not terms:
            return sp.csr_matrix((stt.dim, sf.dim))
        kc = np.array([t[0] for t in terms], np.int64)
        ka = np.array([t[1] for t in terms], np.int64)
        cf = np.array([t[2] for t in terms], np.float64)
        nn = _bil_count(sf.states, stt.states, kc, ka)
        r, c, v = _bil_fill(sf.states, stt.states, kc, ka, cf, nn)
        return sp.csr_matrix((v, (r, c)), shape=(stt.dim, sf.dim))


    def jplus_terms(N):
        s = (N - 1) / 2
        return [(mode(a + 1, f), mode(a, f), float(np.sqrt((s - (a - s)) * (s + (a - s) + 1))))
                for a in range(N - 1) for f in range(F)]


    def jminus_terms(N):
        return [(t[1], t[0], t[2]) for t in jplus_terms(N)]


    def density_terms(N, l, mm, A):
        """n^A_{l,mm} in the fs/opsfast convention."""
        s = (N - 1) / 2
        Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0)
        out = []
        for a1 in range(N):
            m1 = a1 - s
            for a2 in range(N):
                m2 = a2 - s
                if abs((m1 - m2) - mm) > 1e-9:
                    continue
                c = Nsl * ((-1.0) ** round(s - m1)) * np.sqrt(2 * l + 1) * w3j(s, s, l, m1, -m2, -mm)
                if abs(c) < 1e-14:
                    continue
                for f in range(F):
                    for g in range(F):
                        if A[f, g] != 0.0:
                            out.append((mode(a1, f), mode(a2, g), c * A[f, g]))
        return out


    def C_op(sec):
        """psi_+ <-> psi_- on a Q = 0 sector."""
        st = sec.states
        p = np.zeros_like(st); m = np.zeros_like(st); both = np.zeros_like(st)
        for a in range(sec.N):
            bp = (st >> np.int64(3 * a + 1)) & 1; bm = (st >> np.int64(3 * a + 2)) & 1
            p |= bp << np.int64(3 * a + 2); m |= bm << np.int64(3 * a + 1); both += bp & bm
        new = (st & ~np.int64(sum(6 << (3 * a) for a in range(sec.N)))) | p | m
        idx = np.searchsorted(st, new)
        assert np.all(st[idx] == new), "C left the sector"
        sgn = 1.0 - 2.0 * (both & 1)
        return sp.csr_matrix((sgn, (idx, np.arange(sec.dim))), shape=(sec.dim, sec.dim))


    # ------------------------------------------------------------------------------------------ Hamiltonian
    def ham_terms(N, h, U=U_WF):
        """onmodel terms relabelled to orbital-major modes."""
        fl, orbs, koff, two, mu = OM.build_terms("wf", 2, N, 0.0, U, h, pairs=[(1, 2)], twist=[1])
        assert list(fl.qtw) == [0, 1, -1]
        rel = lambda k: 3 * (k % N) + k // N
        two_r = [(rel(t[0]), rel(t[1]), rel(t[2]), rel(t[3]), t[4]) for t in two]
        mu_r = np.zeros(3 * N)
        for k in range(3 * N):
            mu_r[rel(k)] = mu[k]
        return two_r, mu_r


    def build_H(sec, two, mu):
        nm = sec.nmodes
        T = np.array([(t[2], t[3], t[0], t[1]) for t in two], dtype=np.int64)
        Vv = np.array([t[4] for t in two])
        order = np.lexsort((T[:, 3], T[:, 2], T[:, 1], T[:, 0]))
        T, Vv = T[order], Vv[order]
        key = T[:, 0] * nm + T[:, 1]
        start = np.searchsorted(key, np.arange(nm * nm + 1)).astype(np.int64)
        st = sec.states
        diag = np.zeros(sec.dim)
        for k in range(nm):
            if mu[k] != 0:
                diag += mu[k] * ((st >> np.int64(k)) & 1)
        indptr, rows, vals = _build_csc(st, nm, start, T[:, 2].copy(), T[:, 3].copy(),
                                        T[:, 0].copy(), T[:, 1].copy(), Vv, diag)
        return sp.csc_matrix((vals, rows, indptr), shape=(sec.dim, sec.dim))


    @nb.njit(cache=True)
    def _col(st, i, nmodes, start, K1, K2, VV, dg, states, occ, br, bv):
        """Entries (row, value) of column i, sorted and merged; returns their number."""
        no = 0
        for k in range(nmodes):
            if (st >> k) & 1:
                occ[no] = k; no += 1
        nb_ = 0
        br[nb_] = i; bv[nb_] = dg; nb_ += 1
        for a in range(no):
            k3 = occ[a]
            for b in range(no):
                if a == b:
                    continue
                k4 = occ[b]
                p = k3 * nmodes + k4
                for t in range(start[p], start[p + 1]):
                    k1, k2 = K1[t], K2[t]
                    s1 = st; sg = 1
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
                    br[nb_] = j; bv[nb_] = VV[t] * sg; nb_ += 1
        order = np.argsort(br[:nb_])
        m = 0; last = -1
        for q in range(nb_):
            r = br[order[q]]; v = bv[order[q]]
            if r == last:
                bv[nb_ + m - 1] += v
            else:
                br[nb_ + m] = r; bv[nb_ + m] = v; m += 1; last = r
        for q in range(m):
            br[q] = br[nb_ + q]; bv[q] = bv[nb_ + q]
        return m


    @nb.njit(parallel=True, cache=True)
    def _h_pass(states, nmodes, start, K1, K2, VV, diag, indptr, rows, vals, fill, nchunk, bufsz):
        n = len(states)
        cnt = np.zeros(n, np.int64)
        for c in nb.prange(nchunk):
            occ = np.empty(nmodes, np.int64)
            br = np.empty(2 * bufsz, np.int64); bv = np.empty(2 * bufsz, np.float64)
            i0 = c * n // nchunk; i1 = (c + 1) * n // nchunk
            for i in range(i0, i1):
                m = _col(states[i], i, nmodes, start, K1, K2, VV, diag[i], states, occ, br, bv)
                if fill:
                    o = indptr[i]
                    for q in range(m):
                        rows[o + q] = br[q]; vals[o + q] = bv[q]
                else:
                    cnt[i] = m
        return cnt


    def build_H_par(sec, two, mu, nchunk=256, bufsz=1 << 16):
        """Same matrix as build_H, two passes with exact allocation (no buffer doubling), numba-parallel."""
        nm = sec.nmodes
        T = np.array([(t[2], t[3], t[0], t[1]) for t in two], dtype=np.int64)
        Vv = np.array([t[4] for t in two])
        order = np.lexsort((T[:, 3], T[:, 2], T[:, 1], T[:, 0]))
        T, Vv = T[order], Vv[order]
        key = T[:, 0] * nm + T[:, 1]
        start = np.searchsorted(key, np.arange(nm * nm + 1)).astype(np.int64)
        st = sec.states
        diag = np.zeros(sec.dim)
        for k in range(nm):
            if mu[k] != 0:
                diag += mu[k] * ((st >> np.int64(k)) & 1)
        K1, K2 = T[:, 2].copy(), T[:, 3].copy()
        dummy_i = np.zeros(1, np.int64); dummy_r = np.zeros(1, np.int32); dummy_v = np.zeros(1)
        cnt = _h_pass(st, nm, start, K1, K2, Vv, diag, dummy_i, dummy_r, dummy_v, False, nchunk, bufsz)
        indptr = np.zeros(sec.dim + 1, np.int64); indptr[1:] = np.cumsum(cnt); del cnt
        rows = np.empty(indptr[-1], np.int32); vals = np.empty(indptr[-1], np.float64)
        _h_pass(st, nm, start, K1, K2, Vv, diag, indptr, rows, vals, True, nchunk, bufsz)
        return sp.csc_matrix((vals, rows, indptr), shape=(sec.dim, sec.dim))


    def eig(H, k, tol=1e-11):
        if H.shape[0] <= 3000:
            e, v = np.linalg.eigh(H.toarray())
            return e[:k], v[:, :k]
        e, v = sla.eigsh(H, k=k, which="SA", tol=tol)
        o = np.argsort(e)
        return e[o], v[:, o]


    # ------------------------------------------------------------------------------------------ caps
    def a_keys(lA):
        a = np.arange(8 ** lA, dtype=np.int64)
        c = np.zeros_like(a); m = np.zeros_like(a); q = np.zeros_like(a)
        for j in range(lA):
            for f in range(3):
                b = (a >> np.int64(3 * j + f)) & 1
                c += b; m += j * b; q += QF[f] * b
        return (c * 1000 + m) * 1000 + (q + 500)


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


    def cap_K_blocks(psi, bidx, floor=None):
        floor = FLOOR if floor is None else floor
        raw, ws = {}, []
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            w, U = np.linalg.eigh(Psi @ Psi.T)
            raw[k] = (U, w); ws.append(w)
        tr = sum(w.sum() for w in ws)
        out = {}
        for k, (U, w) in raw.items():
            out[k] = (U * (-np.log(np.clip(w / tr, floor, None)))) @ U.T
        allw = np.concatenate(ws) / tr
        allw = allw[allw > 1e-300]
        return out, float(-(allw * np.log(allw)).sum()), np.sort(np.concatenate(ws) / tr)[::-1]


    def gram_K(V, bidx, Kb, floor=None):
        floor = FLOOR if floor is None else floor
        n = V.shape[1]
        G = np.zeros((n, n))
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            K = Kb[k] if k in Kb else -np.log(floor) * np.eye(dA)
            KV = (K @ Vb.reshape(dA, dB * n)).reshape(dA, dB, n)
            G += np.tensordot(Vb, KV, axes=([0, 1], [0, 1]))
        return G


    def gram_K_multi(V, bidx, Kbs, floors):
        """gram_K for several (Kb, floor) pairs with one block copy of V."""
        n = V.shape[1]
        Gs = [np.zeros((n, n)) for _ in Kbs]
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            Vf = Vb.reshape(dA, dB * n)
            for G, Kb, fl in zip(Gs, Kbs, floors):
                if k in Kb:
                    KV = Kb[k] @ Vf
                else:
                    KV = -np.log(fl) * Vf
                G += Vb.reshape(dA * dB, n).T @ KV.reshape(dA * dB, n)
        return Gs


    # ------------------------------------------------------------------------------------------ geometry
    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)
    return namespace(locals(), globals())


@section
def test_o2lib():
    """Checks of o2lib against twist/onmodel (the reference ED) and of the symmetry operators.
usage: python -B test_o2lib.py [N=6]

[research file: eb_drec/examples/o2_wf/test_o2lib.py]
    """
    import sys, json, os, numpy as np
    L = globals()['o2lib']()   # was: import o2lib as L
    OM = fuzzy.onmodel()   # was: import onmodel as OM

    def main():
        N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
        hc = json.load(open(os.path.join(L.FS, "twist", "on_results", f"o2wf_N{N}.json")))["h_c"]
        two, mu = L.ham_terms(N, hc)
        fl, orbs, koff, two0, mu0 = OM.build_terms("wf", 2, N, 0.0, L.U_WF, hc, pairs=[(1, 2)], twist=[1])
        for Q, K in ((0, 0), (1, 0), (1, 1), (2, 0), (0, 1)):
            sec = L.Sector(N, Q, K)
            b = OM.Basis(fl, orbs, koff, N, [Q], K, ())
            assert sec.dim == b.dim, (Q, K, sec.dim, b.dim)
            H = L.build_H(sec, two, mu)
            assert abs(H - H.T).max() < 1e-12
            e1 = L.eig(H, 6)[0]; e0 = OM.lowest(OM.build_H(b, two0, mu0), 6)
            print(f"Q={Q} K={K} dim={sec.dim}  max|dE| vs onmodel = {np.abs(e1 - e0).max():.1e}")
            assert np.abs(e1 - e0).max() < 1e-9
        # rotation and C
        s0, s1 = L.Sector(N, 0, 0), L.Sector(N, 0, 1)
        H0, H1 = L.build_H(s0, two, mu), L.build_H(s1, two, mu)
        Jp = L.bilinear(s0, s1, L.jplus_terms(N)); Jm = L.bilinear(s1, s0, L.jminus_terms(N))
        print("||J+ H - H J+|| =", abs(Jp @ H0 - H1 @ Jp).max(), " J- = J+^T:", abs(Jm - Jp.T).max())
        C = L.C_op(s0)
        print("||CH - HC|| =", abs(C @ H0 - H0 @ C).max(), " C^2 = 1:", abs(C @ C - np.eye(s0.dim)).max() if s0.dim < 3000 else "")
        # density modes: Hermitian conjugation n^{A}_{l,m}^+ = (-1)^m n^{A^T}_{l,-m} (charge basis, real A) up to sign
        for name in ("S0", "P1", "T2"):
            A, q = L.FLAV[name]
            sa, sb = L.Sector(N, 0, 0), L.Sector(N, q, 1)
            op = L.bilinear(sa, sb, L.density_terms(N, 2, 1, A))
            opd = L.bilinear(sb, sa, L.density_terms(N, 2, -1, A.T))
            r = abs(op.T - opd).max(), abs(op.T + opd).max()
            print(f"{name}: |n^+ - n'|, |n^+ + n'| =", r)
        # C on operators: C n^A C = sign n^{A'}
        sa = L.Sector(N, 0, 0); C0 = L.C_op(sa)
        for name in ("S0", "Jc", "Sv"):
            A, q = L.FLAV[name]; Ap, sg = L.CMAP[name]
            op = L.bilinear(sa, sa, L.density_terms(N, 1, 0, A)); op2 = L.bilinear(sa, sa, L.density_terms(N, 1, 0, L.FLAV[Ap][0]))
            print(f"C {name} C - sign {Ap}:", abs(C0 @ op @ C0 - sg * op2).max())
        # Rotation covariance: [J+, n_{l m}] = sqrt(l(l+1)-m(m+1)) n_{l,m+1}
        A = L.FLAV["S0"][0]
        sm, s0_, sp_ = L.Sector(N, 0, -1), L.Sector(N, 0, 0), L.Sector(N, 0, 1)
        n_m1 = L.bilinear(sm, s0_, L.density_terms(N, 2, 1, A))   # (0,-1)->(0,0): m=1
        n_0 = L.bilinear(sm, sp_, L.density_terms(N, 2, 2, A))    # m=2 maps -1 -> +1
        Jp_m = L.bilinear(sm, s0_, L.jplus_terms(N)); Jp_0 = L.bilinear(s0_, sp_, L.jplus_terms(N))
        n00 = L.bilinear(s0_, sp_, L.density_terms(N, 2, 1, A)); n_m1b = L.bilinear(sm, s0_, L.density_terms(N, 2, 1, A))
        comm = Jp_0 @ n_m1b - n00 @ Jp_m
        print("[J+, n_21] vs sqrt(6-6)=0 * n_22:", abs(comm).max(), "(expect 2: sqrt(l(l+1)-m(m+1)) = 2)", abs(comm - 2 * n_0).max())
        print("all checks passed")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o2_tune():
    """Tune h_c as twist/run_on_defect.py does: (E_phi - E_0)/(E_dphi - E_0) = Delta_phi/(1+Delta_phi), Delta_phi = 0.519088.
One sector in memory at a time: E(h) on a grid in [h1, h2], polynomial interpolation, root.
usage: python -B o2_tune.py N h1 h2 [npts=5]   -> data/hc_N{N}.json

[research file: eb_drec/examples/o2_wf/o2_tune.py]
    """
    import sys, os, json, time
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    from scipy.optimize import brentq
    L = globals()['o2lib']()   # was: import o2lib as L

    def main():
        N = int(sys.argv[1]); h1, h2 = float(sys.argv[2]), float(sys.argv[3])
        npts = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        hs = np.linspace(h1, h2, npts)
        t0 = time.time()
        two, mu0 = L.ham_terms(N, 0.0)
        _, mu1 = L.ham_terms(N, 1.0)
        dmu = mu1 - mu0
        E = {}
        for name, (Q, K) in {"vac": (0, 0), "phi": (1, 0), "dphi": (1, 1)}.items():
            sec = L.Sector(N, Q, K)
            H0 = L.build_H_par(sec, two, mu0)
            nd = sum(dmu[k] * ((sec.states >> np.int64(k)) & 1) for k in range(len(dmu)) if dmu[k] != 0).astype(float)
            v0 = None; E[name] = []
            for h in hs:
                op = sla.LinearOperator(H0.shape, matvec=lambda x, h=h: H0 @ x + (h * nd) * x, dtype=float)
                e, v = sla.eigsh(op, k=1, which="SA", tol=0, v0=v0)              # no copy of H0
                E[name].append(float(e[0])); v0 = v[:, 0]
            print(f"{name}: dim {sec.dim} nnz {H0.nnz:.2e}  [{time.time()-t0:.0f}s]", flush=True)
            del H0
        tgt = L.DPHI / (1 + L.DPHI)
        f = np.array([(p - v) / (d - v) for v, p, d in zip(E["vac"], E["phi"], E["dphi"])]) - tgt
        c = np.polyfit(hs, f, min(npts - 1, 4))
        hc = brentq(lambda h: np.polyval(c, h), h1, h2, xtol=1e-12)
        print("f(h) on grid:", np.round(f, 8), " h_c =", hc)
        out = os.path.join(L.HERE, "data", f"hc_N{N}.json")
        json.dump({"N": N, "h_c": hc, "grid": hs.tolist(), "f": f.tolist(), "E": E,
                   "note": "same condition as twist/run_on_defect.py (o2wf)"}, open(out, "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o2_drec():
    """Entanglement-reconstructed dilatation operator for the O(2) WF fuzzy sphere (GZWH, config o2wf).

Steps (all from the ground state |0> except the H block, which is stored for comparison only):
  1. |0> = lowest (L=0, Q=0, C=+) state of H at the tuned h_c (twist/on_results/o2wf_N*.json, read-only).
  2. Trial space B: |0>, n^A_{L0}|0> (all nine flavour bilinears, L <= 2), and
     sum_m <l1 m; l2 -m|L 0> n^A_{l1 m} n^B_{l2 -m}|0> (l1, l2, L <= 2) for unordered channel pairs with
     total charge Q = 0, 1, 2 (Q < 0 follows by C).  Orthonormalised per (L, Q, C), Gram cutoff 1e-10 x max.
  3. Rotation-averaged caps Kbar_l: K_l = -log rho_l of the top l orbitals (all three flavours), floored at
     p_min, averaged over the 2L+1 components (J_+ and J_- ladders from M = 0), per (L, Q, C) block.
  4. Probe matrices (density modes between the trial blocks) and the same matrices between H eigenstates.
usage: python -B o2_drec.py N [chans2=all|even] [nev0=24]   -> data/o2drec_N{N}_{chans2}.npz
  chans2: two-body flavour channels.  'all' = the nine bilinears; 'even' = the T-even, non-total-density
  ones (S0, P1, P1m, T2, T2m), the analogue of the Ising production {X, Z}.

[research file: eb_drec/examples/o2_wf/o2_drec.py]
    """
    import os, sys, time, json, resource
    import numpy as np
    L = globals()['o2lib']()   # was: import o2lib as L
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    FLOORS = (1e-10, 1e-12, 1e-14, 1e-16)
    TWO = {"all": ["S0", "Sv", "Jc", "P1", "R1", "P1m", "R1m", "T2", "T2m"],
           "even": ["S0", "P1", "P1m", "T2", "T2m"]}
    PROBES = [  # name, flavour, l, Q_from, Q_to
        ("P1_00", "P1", 0, 0, 1), ("P1_10", "P1", 1, 0, 1), ("P1_20", "P1", 2, 0, 1),
        ("R1_00", "R1", 0, 0, 1), ("P1_00_12", "P1", 0, 1, 2), ("P1_20_12", "P1", 2, 1, 2),
        ("S0_00", "S0", 0, 0, 0), ("S0_10", "S0", 1, 0, 0), ("S0_20", "S0", 2, 0, 0),
        ("Sv_00", "Sv", 0, 0, 0), ("Sv_20", "Sv", 2, 0, 0), ("Jc_10", "Jc", 1, 0, 0), ("Jc_20", "Jc", 2, 0, 0),
        ("S0_00_11", "S0", 0, 1, 1), ("S0_20_11", "S0", 2, 1, 1), ("Jc_10_11", "Jc", 1, 1, 1),
        ("S0_00_22", "S0", 0, 2, 2), ("T2_00", "T2", 0, 0, 2), ("T2_20", "T2", 2, 0, 2),
    ]


    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # macOS: bytes


    def main():
        N = int(sys.argv[1]); ch2 = sys.argv[2] if len(sys.argv) > 2 else "all"
        nev0 = int(sys.argv[3]) if len(sys.argv) > 3 else 24
        nev = {0: nev0, 1: max(12, nev0 // 2), 2: max(8, nev0 // 3)}
        t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:7.1f}s {rss():5.2f}GB] {m}", flush=True)
        own = os.path.join(L.HERE, "data", f"hc_N{N}.json")
        hc = json.load(open(own if os.path.exists(own) else
                            os.path.join(L.FS, "twist", "on_results", f"o2wf_N{N}.json")))["h_c"]
        two, mu = L.ham_terms(N, hc)
        sec = {}
        for Q in (0, 1, 2):
            for M in range(-2, 3):
                sec[(Q, M)] = L.Sector(N, Q, M)
        log(f"N={N} h_c={hc:.6f} dims " + " ".join(f"Q{Q}:{sec[(Q,0)].dim}" for Q in (0, 1, 2)))
        Jp0 = {Q: L.bilinear(sec[(Q, 0)], sec[(Q, 1)], L.jplus_terms(N)) for Q in (0, 1, 2)}
        C0 = L.C_op(sec[(0, 0)])

        # ---------------------------------------------------------------- H eigenstates (comparison only)
        eH, vH, LH, CH = {}, {}, {}, {}
        for Q in (0, 1, 2):
            H = L.build_H_par(sec[(Q, 0)], two, mu)
            if Q == 0 and H.shape[0] < 400000:                 # the check copies H twice; skip at N >= 11
                assert abs(C0 @ H - H @ C0).max() < 1e-10
            e, v = L.eig(H, nev[Q])
            ell2 = np.sum((Jp0[Q] @ v) ** 2, axis=0)
            LH[Q] = np.rint((-1 + np.sqrt(1 + 4 * ell2)) / 2).astype(int)
            res = np.abs(ell2 - LH[Q] * (LH[Q] + 1)).max()
            CH[Q] = np.rint(np.einsum("ij,ij->j", v, C0 @ v)).astype(int) if Q == 0 else np.zeros(len(e), int)
            eH[Q], vH[Q] = e, v
            log(f"H Q={Q}: {nev[Q]} states, nnz {H.nnz:.2e}, ell residual {res:.1e}")
            del H
        psi0 = vH[0][:, 0].copy()
        assert LH[0][0] == 0 and CH[0][0] == 1
        E0 = eH[0][0]

        # ---------------------------------------------------------------- trial space
        blocks = {}

        def add(v, Lb, Q):
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return
            if Q == 0:
                Cv = C0 @ v
                for c in (1, -1):
                    w = (v + c * Cv) / 2
                    if np.linalg.norm(w) > 1e-8 * nv:
                        blocks.setdefault((Lb, 0, c), []).append(w / np.linalg.norm(w))
            else:
                blocks.setdefault((Lb, Q, 0), []).append(v / nv)

        chans = [(a, l) for l in range(3) for a in TWO[ch2] if not (l == 0 and a in ("Sv", "Jc"))]
        pairs = []
        for i in range(len(chans)):
            for j in range(i, len(chans)):
                (a, l1), (b, l2) = chans[i], chans[j]
                qa, qb = L.FLAV[a][1], L.FLAV[b][1]
                if qa + qb not in (0, 1, 2):
                    continue
                if qa > qb:                                  # inner operator = larger charge (Q_inner >= 0)
                    (a, l1), (b, l2) = (b, l2), (a, l1)
                pairs.append((a, l1, b, l2))
        inner = {}
        for (a, l1, b, l2) in pairs:
            qb = L.FLAV[b][1]
            for m in range(-l2, l2 + 1):
                if (b, l2, -m) not in inner:
                    inner[(b, l2, -m)] = L.bilinear(sec[(0, 0)], sec[(qb, -m)],
                                                    L.density_terms(N, l2, -m, L.FLAV[b][0])) @ psi0
        log(f"{len(pairs)} two-body pairs, {len(inner)} inner vectors")
        V, Lab, Cab = {}, {}, {}
        for Q in (0, 1, 2):                                  # one charge at a time (memory)
            if Q == 0:
                add(psi0, 0, 0)
            for Lb in range(3):
                for name, (A, q) in L.FLAV.items():
                    if q == Q:
                        add(L.bilinear(sec[(0, 0)], sec[(q, 0)], L.density_terms(N, Lb, 0, A)) @ psi0, Lb, q)
            for (a, l1, b, l2) in pairs:
                qa, qb = L.FLAV[a][1], L.FLAV[b][1]
                if qa + qb != Q:
                    continue
                acc = {}
                for m in range(-l1, l1 + 1):
                    if abs(m) > l2:
                        continue
                    op = None
                    for Lb in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * Lb + 1) * w3j(l1, l2, Lb, m, -m, 0)
                        if abs(cg) < 1e-14:
                            continue
                        if op is None:
                            op = L.bilinear(sec[(qb, -m)], sec[(qa + qb, 0)], L.density_terms(N, l1, m, L.FLAV[a][0]))
                            x = op @ inner[(b, l2, -m)]
                        acc[Lb] = acc.get(Lb, 0) + cg * x
                for Lb, v in acc.items():
                    add(v, Lb, qa + qb)
            log(f"Q={Q} raw " + " ".join(f"{k}:{len(v)}" for k, v in sorted(blocks.items())))
            Vs, Ls, Cs = [], [], []
            for key in sorted(k for k in blocks if k[1] == Q):
                X = np.array(blocks.pop(key)).T
                w, U = np.linalg.eigh(X.T @ X)
                k = w > 1e-10 * w.max()
                Y = X @ (U[:, k] / np.sqrt(w[k]))
                del X
                ell2 = np.sum((Jp0[Q] @ Y) ** 2, axis=0)
                assert np.allclose(ell2, key[0] * (key[0] + 1), atol=1e-6), (key, ell2[:5])
                Vs.append(Y); Ls += [key[0]] * Y.shape[1]; Cs += [key[2]] * Y.shape[1]
                log(f"  block L={key[0]} Q={Q} C={key[2]:+d}: {Y.shape[1]} (Gram min/max {w[k].min()/w.max():.1e})")
            V[Q] = np.hstack(Vs); Lab[Q] = np.array(Ls); Cab[Q] = np.array(Cs)
        del inner
        nB = {Q: V[Q].shape[1] for Q in V}
        log(f"trial space sizes {nB}")

        # ---------------------------------------------------------------- caps
        caps = list(range(max(1, N // 2 - 3), N // 2 + 1))
        b00 = {l: L.block_index(sec[(0, 0)].states, N, l, L.a_keys(l)) for l in caps}
        Kb, SA, spec = {}, {}, {}
        for l in caps:
            for f in FLOORS:
                Kb[(l, f)], SA[l], spec[l] = L.cap_K_blocks(psi0, b00[l], f)
        log(f"caps {caps}: S = " + " ".join(f"{SA[l]:.4f}" for l in caps) +
            "; #rho eig < 1e-14: " + " ".join(str(int((spec[l] < 1e-14).sum())) for l in caps))
        tot = {(l, f, Q): np.zeros((nB[Q], nB[Q])) for l in caps for f in FLOORS for Q in V}
        for Q in (0, 1, 2):
            for direction in (+1, -1):
                ix = np.arange(nB[Q]); Vm = V[Q]
                for m in range(0, 3):
                    if m == 0 and direction == -1:
                        continue
                    M = direction * m
                    if m > 0:
                        keep = np.nonzero(Lab[Q][ix] >= m)[0]
                        Ls = Lab[Q][ix[keep]]
                        J = (L.bilinear(sec[(Q, M - 1)], sec[(Q, M)], L.jplus_terms(N)) if direction > 0 else
                             L.bilinear(sec[(Q, M + 1)], sec[(Q, M)], L.jminus_terms(N)))
                        mp = m - 1
                        Vm = (J @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - mp * (mp + 1))[None, :]
                        ix = ix[keep]
                    for l in caps:
                        bi = b00[l] if M == 0 and Q == 0 else L.block_index(sec[(Q, M)].states, N, l, L.a_keys(l))
                        Gs = L.gram_K_multi(Vm, bi, [Kb[(l, f)] for f in FLOORS], FLOORS)
                        for f, G in zip(FLOORS, Gs):
                            tot[(l, f, Q)][np.ix_(ix, ix)] += G
                log(f"  Q={Q} direction {direction:+d} done")
                del Vm
        out = dict(N=N, h_c=hc, E0=E0, caps=np.array(caps), floors=np.array(FLOORS), chans2=ch2)
        for Q in (0, 1, 2):
            same = (Lab[Q][:, None] == Lab[Q][None, :]) & (Cab[Q][:, None] == Cab[Q][None, :])
            for l in caps:
                for f in FLOORS:
                    t = tot[(l, f, Q)]
                    offC = np.abs(t * (Lab[Q][:, None] == Lab[Q][None, :]) * (~same)).max() if Q == 0 else 0.0
                    t = t * same / (2 * Lab[Q][:, None] + 1)
                    out[f"kbar_{l}_{f:g}_Q{Q}"] = (t + t.T) / 2
                    if f == 1e-14:
                        out[f"asym_{l}_Q{Q}"] = np.abs(t - t.T).max()
                        out[f"offC_{l}_Q{Q}"] = offC
            out[f"L_Q{Q}"] = Lab[Q]; out[f"C_Q{Q}"] = Cab[Q]
            out[f"eH_Q{Q}"] = eH[Q]; out[f"LH_Q{Q}"] = LH[Q]; out[f"CH_Q{Q}"] = CH[Q]
            out[f"ovH_Q{Q}"] = V[Q].T @ vH[Q]
            if os.environ.get("EB_HB", "1" if N <= 10 else "0") == "1":
                H = L.build_H_par(sec[(Q, 0)], two, mu)
                out[f"HB_Q{Q}"] = V[Q].T @ (H @ V[Q]); del H
        for l in caps:
            out[f"SA_{l}"] = SA[l]; out[f"rhospec_{l}"] = spec[l][:2000]
        out["u0"] = V[0].T @ psi0
        log("kbar done")
        # ---------------------------------------------------------------- probes
        for (name, fl, l, qf, qt) in PROBES:
            op = L.bilinear(sec[(qf, 0)], sec[(qt, 0)], L.density_terms(N, l, 0, L.FLAV[fl][0]))
            out[f"pB_{name}"] = V[qt].T @ (op @ V[qf])
            out[f"pH_{name}"] = vH[qt].T @ (op @ vH[qf])
        path = os.path.join(L.HERE, "data", f"o2drec_N{N}_{ch2}.npz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **out)
        log(f"saved {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def o2_analyze():
    """Spectrum and OPE ratios from the stored Kbar / probe matrices (o2_drec.py output), D_rec vs H.

OPE estimators (complex fields, unit-normalised states, density modes as in fs/opsfast):
  f_pps   = <phi|n^P1_00|s>/<phi|n^P1_00|0>                     (= lambda_phiphis of 1912.03324)
  f_pps[S0] = (<phi|n^S0_00|phi> - <0|n^S0_00|0>)/<0|n^S0_00|s>   (diagonal difference)
  f_sss   = (<s|n^S0_00|s> - <0|n^S0_00|0>)/<0|n^S0_00|s>         (diagonal difference)
  f_ppt   = <t|n^P1_00|phi>/<phi|n^P1_00|0>                      (= lambda_phiphit, free value sqrt2)
  f_tts   = (<t|n^S0_00|t> - <0|n^S0_00|0>)/<0|n^S0_00|s>         (diagonal difference; = lambda_tts)
  f_ppT   = sqrt(15/8) <phi|n^P1_20|T>/<phi|n^P1_00|0>            (Hu-He-Zhu convention, as Ising f_ssT)
  f_ssT   = sqrt(15/8) <s|n^S0_20|T>/<0|n^S0_00|s>
  f_ppJ   = sqrt(3) <phi|n^P1_10|J>/<phi|n^P1_00|0>               (state-normalised (eps.Z)^l structure;
                                                                   free complex scalar 1/sqrt2)
  f_pps'  = <phi|n^P1_00|s'>/<phi|n^P1_00|0>
Magnitudes are reported.  Two vacua: 'rec' (lowest D_rec state of (0,0,+)) and 'in' (input |0>, with the
other (0,0,+) states reconstructed orthogonal to it).
usage: python -B o2_analyze.py N [N ...] [--chans all] [--floor 1e-14] [--json out.json]

[research file: eb_drec/examples/o2_wf/o2_analyze.py]
    """
    import sys, os, json, argparse
    import numpy as np
    _o2lib = globals()['o2lib'](); geo, lam = _o2lib.geo, _o2lib.lam   # was: from o2lib import geo, lam

    S15, S3 = np.sqrt(15 / 8), np.sqrt(3)
    CT, CJ = 0.944056, 0.904395          # C_T/C_T^free, C_J/C_J^free (1912.03324 Eqs. 47-48), free = complex scalar
    DPHI, DS, DT = 0.519088, 1.51136, 1.23629
    REF_OPE = {"f_pps": 0.687126, "f_pps[S0]": 0.687126, "f_sss": 0.830914, "f_ppt": 1.213408, "f_tts": 1.25213,
               "f_ppT": DPHI * np.sqrt(3 / 8) / np.sqrt(2 * CT), "f_ssT": DS * np.sqrt(3 / 8) / np.sqrt(2 * CT),
               "f_ppJ": 1 / np.sqrt(2 * CJ), "f_pps'": None}
    # levels: name, (L, Q, C), index in that block (by energy), CFT value
    LEVELS = [("phi", (0, 1, 0), 0, DPHI), ("t", (0, 2, 0), 0, DT), ("s", (0, 0, 1), 1, DS),
              ("d phi", (1, 1, 0), 0, DPHI + 1), ("d t", (1, 2, 0), 0, DT + 1), ("d s", (1, 0, 1), 0, DS + 1),
              ("J", (1, 0, -1), 0, 2.0), ("d2 phi (L=0)", (0, 1, 0), 1, DPHI + 2), ("d2 phi (L=2)", (2, 1, 0), 0, DPHI + 2),
              ("T", (2, 0, 1), 0, 3.0), ("s'", (0, 0, 1), 2, 3.794), ("0- singlet", (0, 0, -1), 0, None)]


    def load(N, ch, floor):
        p = os.path.join(os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o2_wf/o2_analyze.py'))), "data", f"o2drec_N{N}_{ch}.npz")
        d = np.load(p, allow_pickle=True)
        B = {k: d[k] for k in d.files}
        B["floor"] = floor
        return B


    def blocks(B, Q):
        L, C = B[f"L_Q{Q}"], B[f"C_Q{Q}"]
        return {k: np.nonzero((L == k[0]) & (C == k[1]))[0] for k in set(zip(L.tolist(), C.tolist()))}


    def drec(B, caps, conds):
        N = int(B["N"]); w = lam(caps, N, conds)
        D = {Q: sum(wi * B[f"kbar_{l}_{B['floor']:g}_Q{Q}"] for l, wi in zip(caps, w)) for Q in (0, 1, 2)}
        return D, w


    def diag_blocks(D, B, u0=None):
        """{(L,Q,C): (evals, coeff vectors in the full trial coordinates of sector Q)}."""
        out = {}
        for Q in (0, 1, 2):
            n = D[Q].shape[0]
            for (Lb, Cb), ii in blocks(B, Q).items():
                M = D[Q][np.ix_(ii, ii)]
                if u0 is not None and (Lb, Q, Cb) == (0, 0, 1):
                    v0 = u0[ii] / np.linalg.norm(u0[ii])
                    Pp = np.eye(len(ii)) - np.outer(v0, v0)
                    w_, U_ = np.linalg.eigh(Pp)
                    Bc = U_[:, w_ > 0.5]
                    e, X = np.linalg.eigh(Bc.T @ M @ Bc)
                    X = Bc @ X
                    e = np.concatenate([[v0 @ M @ v0], e]); X = np.column_stack([v0, X])
                else:
                    e, X = np.linalg.eigh(M)
                full = np.zeros((n, X.shape[1])); full[ii] = X
                out[(Lb, Q, Cb)] = (e, full)
        return out


    def hstates(B):
        out = {}
        for Q in (0, 1, 2):
            e, L, C = B[f"eH_Q{Q}"], B[f"LH_Q{Q}"], B[f"CH_Q{Q}"]
            for k in set(zip(L.tolist(), C.tolist())):
                ii = np.nonzero((L == k[0]) & (C == k[1]))[0]
                ii = ii[np.argsort(e[ii])]
                out[(k[0], Q, k[1])] = (e[ii], ii)
        return out


    def ope(get, me):
        """get(name) -> (Q, vector); me(probe, a, b) -> <a|probe|b>."""
        r = {}
        p0 = me("P1_00", "phi", "0"); z0 = me("S0_00", "s", "0")
        d0 = me("S0_00", "0", "0")
        r["f_pps"] = me("P1_00", "phi", "s") / p0
        r["f_pps[S0]"] = (me("S0_00_11", "phi", "phi") - d0) / z0
        r["f_sss"] = (me("S0_00", "s", "s") - d0) / z0
        r["f_ppt"] = me("P1_00_12", "t", "phi") / p0
        r["f_tts"] = (me("S0_00_22", "t", "t") - d0) / z0
        r["f_ppT"] = S15 * me("P1_20", "phi", "T") / p0
        r["f_ssT"] = S15 * me("S0_20", "s", "T") / z0
        r["f_ppJ"] = S3 * me("P1_10", "phi", "J") / p0
        r["f_pps'"] = me("P1_00", "phi", "s'") / p0
        return {k: abs(v) for k, v in r.items()}


    NAMES = {"0": ((0, 0, 1), 0), "s": ((0, 0, 1), 1), "s'": ((0, 0, 1), 2), "phi": ((0, 1, 0), 0),
             "t": ((0, 2, 0), 0), "T": ((2, 0, 1), 0), "J": ((1, 0, -1), 0)}


    def analyse(B, caps, conds, vac="rec"):
        D, w = drec(B, caps, conds)
        st = diag_blocks(D, B, B["u0"] if vac == "in" else None)
        H = hstates(B)
        vec = lambda name: st[NAMES[name][0]][1][:, NAMES[name][1]]
        me = lambda p, a, b: float(vec(a) @ B[f"pB_{p}"] @ vec(b))
        res = {"w": w.tolist(), "sum|w|": float(np.abs(w).sum()), "ope": ope(vec, me)}
        # fidelities
        fid = {}
        for name, (blk, k) in NAMES.items():
            Q = blk[1]
            iH = H[blk][1][k]
            fid[name] = float((B[f"ovH_Q{Q}"][:, iH] @ vec(name)) ** 2)
        res["fid"] = fid
        # spectrum (T-calibrated, and raw D_rec units)
        e0 = st[(0, 0, 1)][0][0]; eT = st[(2, 0, 1)][0][0]
        spec, fl = {}, {}
        for (name, blk, k, ref) in LEVELS:
            if blk in st and len(st[blk][0]) > k:
                e = st[blk][0][k]
                spec[name] = 3 * (e - e0) / (eT - e0)
                iH = H[blk][1][k] if blk in H and len(H[blk][1]) > k else None
                if iH is not None:
                    fl[name] = float((B[f"ovH_Q{blk[1]}"][:, iH] @ st[blk][1][:, k]) ** 2)
        res["spec"] = spec; res["fid_lev"] = fl
        # two-state subspaces: (T, next L=2 singlet) and (s, s'): squared singular values of the overlap matrix
        pair = {}
        for nm, blk, ks in (("T,d2s", (2, 0, 1), (0, 1)), ("s,s'", (0, 0, 1), (1, 2))):
            Q = blk[1]
            O = np.array([[B[f"ovH_Q{Q}"][:, H[blk][1][i]] @ st[blk][1][:, j] for j in ks] for i in ks])
            pair[nm] = (np.linalg.svd(O, compute_uv=False) ** 2).tolist()
        res["pair"] = pair
        res["spec_J"] = {k: v * 2.0 / spec["J"] for k, v in spec.items()}
        res["raw_T"] = float(eT - e0); res["raw_phi"] = float(st[(0, 1, 0)][0][0] - e0)
        return res


    def analyse_H(B):
        H = hstates(B)
        vH = lambda name: (NAMES[name][0][1], H[NAMES[name][0]][1][NAMES[name][1]])
        idx = lambda name: H[NAMES[name][0]][1][NAMES[name][1]]
        me = lambda p, a, b: float(B[f"pH_{p}"][idx(a), idx(b)])
        e0 = H[(0, 0, 1)][0][0]; eT = H[(2, 0, 1)][0][0]
        spec = {}
        for (name, blk, k, ref) in LEVELS:
            if blk in H and len(H[blk][0]) > k:
                spec[name] = 3 * (H[blk][0][k] - e0) / (eT - e0)
        # H within the trial space (Rayleigh-Ritz): capture of the H eigenstates by B
        cap = {}
        for name, (blk, k) in NAMES.items():
            Q = blk[1]; iH = H[blk][1][k]
            cap[name] = float(np.sum(B[f"ovH_Q{Q}"][:, iH] ** 2))
        return {"ope": ope(None, me), "spec": spec, "capture": cap}


    def schemes(N):
        h = N // 2
        s = {"C": ((h - 2, h - 1, h), ("V", "dA", "C")), "G": ((h - 2, h - 1, h), ("V", "dA", "G"))}
        return s


    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("N", nargs="+", type=int); ap.add_argument("--chans", default="all")
        ap.add_argument("--floor", type=float, default=1e-14); ap.add_argument("--json", default=None)
        a = ap.parse_args()
        allres = {}
        for N in a.N:
            B = load(N, a.chans, a.floor)
            R = {"H": analyse_H(B)}
            for sname, (caps, conds) in schemes(N).items():
                for vac in ("rec", "in"):
                    R[f"{sname}_{vac}"] = analyse(B, caps, conds, vac)
            allres[N] = R
            print(f"\n=== N={N} chans={a.chans} floor={a.floor:g}  trial sizes "
                  + " ".join(str(len(B[f'L_Q{Q}'])) for Q in (0, 1, 2)))
            print(f"{'level':14s} {'CFT':>7s} {'H':>7s} {'C':>7s} {'G':>7s}   fid(C) fid(G)")
            for (name, blk, k, ref) in LEVELS:
                rs = ref if ref is not None else float("nan")
                row = [R["H"]["spec"].get(name, np.nan), R["C_rec"]["spec"].get(name, np.nan), R["G_rec"]["spec"].get(name, np.nan)]
                print(f"{name:14s} {rs:7.3f} " + " ".join(f"{x:7.3f}" for x in row)
                      + f"   {R['C_rec']['fid_lev'].get(name, np.nan):.4f} {R['G_rec']['fid_lev'].get(name, np.nan):.4f}")
            print(f"raw D_rec Delta_T (should be 3): C {R['C_rec']['raw_T']:.3f}  G {R['G_rec']['raw_T']:.3f};"
                  f"  sum|w| C {R['C_rec']['sum|w|']:.1f} G {R['G_rec']['sum|w|']:.1f}")
            print(f"{'ratio':10s} {'boot':>7s} {'H':>7s} {'C rec':>7s} {'G rec':>7s} {'C in':>7s} {'G in':>7s}")
            for k, ref in REF_OPE.items():
                rs = ref if ref is not None else float("nan")
                print(f"{k:10s} {rs:7.4f} " + " ".join(f"{R[x]['ope'][k]:7.4f}" for x in ("H", "C_rec", "G_rec", "C_in", "G_in")))
            print("fidelity  " + " ".join(f"{n}:{R['C_rec']['fid'][n]:.4f}/{R['G_rec']['fid'][n]:.4f}" for n in NAMES))
            print("capture   " + " ".join(f"{n}:{R['H']['capture'][n]:.5f}" for n in NAMES))
        if a.json:
            json.dump(allres, open(a.json, "w"), indent=1, default=float)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def o2_tproj():
    """Descendant-projected stress tensor for the O(2) Wilson-Fisher example (Letter App. C 1, Tables I and VII).

Letter notation (as in o3_wf/o3_tsel.py):
  |T_rec>  lowest reconstructed (L, Q, C) = (2, 0, +) state (the unprojected T of the earlier tables);
  |T_proj> lowest reconstructed (2, 0, +) state orthogonal to d_rec = P_(2,0,+) B_z |ds_rec>, with |ds_rec> the
           lowest reconstructed (1, 0, +) state (the contaminant is d^2 s);
  |T_sel>  combination of the two lowest (2, 0, +) Hamiltonian states T_H, d2s_H with <ds_H|K^app|T_sel> = 0,
           K^app_ij = (1 - D_i + D_j) B_ij / 2, H gaps calibrated by Delta_T = 3 (one-component primary condition);
  B_z      k = 1, q = 0 component of a cap modular Hamiltonian, by Wigner-Eckart from the M = -1, 0, 1 components:
           'antisym' = (K_A - K_Abar)^(1) = K_h^(1) + K_{N-h}^(1), h = N//2 (the O(3) generator; K_{N/2}^(1) at even N,
                       annihilates |0> exactly at odd N);
           'cap'     = K_h^(1) (near hemisphere at odd N; the free-scalar and Potts generator).
  schemes C, G = o2_analyze.schemes: caps (h-2, h-1, h), conditions (V, dA, C) or (V, dA, G); reconstructed vacuum.
Estimators as in o2_analyze.py: f_ppT = sqrt(15/8) <phi|n^P1_20|T>/<phi|n^P1_00|0>, f_ssT = sqrt(15/8) <s|n^S0_20|T>/<0|n^S0_00|s>.

The script rebuilds, as o2_drec.py does with chans2 = even and floor 1e-14, the Q = 0, 1 trial spaces, their Kbar at
the scheme caps, the four probes and the Q = 0 H eigenstates (Q = 1 H data come from data/o2drec_N{N}_even.npz).
Check: the unprojected estimators must equal o2_analyze on that npz (printed as 'check').
usage: python -B o2_tproj.py N  -> data/o2_tproj_N{N}.json

[research file: eb_drec/examples/o2_wf/o2_tproj.py]
    """
    import os, sys, json, time
    import numpy as np
    from sympy.physics.quantum.cg import CG
    L = globals()['o2lib']()   # was: import o2lib as L
    _o2_drec = globals()['o2_drec'](); TWO, rss = _o2_drec.TWO, _o2_drec.rss   # was: from o2_drec import TWO, rss
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    AN = globals()['o2_analyze']()   # was: import o2_analyze as AN

    FLOOR = 1e-14
    S15 = np.sqrt(15 / 8)
    cgf = lambda j1, m1, j2, m2, J, M: float(CG(j1, m1, j2, m2, J, M).doit())
    A21i = np.linalg.inv(np.array([[cgf(1, M, k, 0, 2, M) for k in (1, 2, 3)] for M in (-1, 0, 1)]))
    C21 = cgf(1, 0, 1, 0, 2, 0)


    def trial_space(N, sec, psi0, C0, Qs=(0, 1)):
        """o2_drec.py trial space (chans2 = even) for the charges Qs."""
        blocks = {}

        def add(v, Lb, Q):
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return
            if Q == 0:
                Cv = C0 @ v
                for c in (1, -1):
                    w = (v + c * Cv) / 2
                    if np.linalg.norm(w) > 1e-8 * nv:
                        blocks.setdefault((Lb, 0, c), []).append(w / np.linalg.norm(w))
            else:
                blocks.setdefault((Lb, Q, 0), []).append(v / nv)

        chans = [(a, l) for l in range(3) for a in TWO["even"]]
        pairs = []
        for i in range(len(chans)):
            for j in range(i, len(chans)):
                (a, l1), (b, l2) = chans[i], chans[j]
                qa, qb = L.FLAV[a][1], L.FLAV[b][1]
                if qa + qb not in Qs:
                    continue
                if qa > qb:
                    (a, l1), (b, l2) = (b, l2), (a, l1)
                pairs.append((a, l1, b, l2))
        inner = {}
        for (a, l1, b, l2) in pairs:
            qb = L.FLAV[b][1]
            for m in range(-l2, l2 + 1):
                if (b, l2, -m) not in inner:
                    inner[(b, l2, -m)] = L.bilinear(sec[(0, 0)], sec[(qb, -m)],
                                                    L.density_terms(N, l2, -m, L.FLAV[b][0])) @ psi0
        V, Lab, Cab = {}, {}, {}
        for Q in Qs:
            if Q == 0:
                add(psi0, 0, 0)
            for Lb in range(3):
                for name, (A, q) in L.FLAV.items():
                    if q == Q:
                        add(L.bilinear(sec[(0, 0)], sec[(q, 0)], L.density_terms(N, Lb, 0, A)) @ psi0, Lb, q)
            for (a, l1, b, l2) in pairs:
                qa, qb = L.FLAV[a][1], L.FLAV[b][1]
                if qa + qb != Q:
                    continue
                acc = {}
                for m in range(-l1, l1 + 1):
                    if abs(m) > l2:
                        continue
                    op = None
                    for Lb in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * Lb + 1) * w3j(l1, l2, Lb, m, -m, 0)
                        if abs(cg) < 1e-14:
                            continue
                        if op is None:
                            op = L.bilinear(sec[(qb, -m)], sec[(qa + qb, 0)], L.density_terms(N, l1, m, L.FLAV[a][0]))
                            x = op @ inner[(b, l2, -m)]
                        acc[Lb] = acc.get(Lb, 0) + cg * x
                for Lb, v in acc.items():
                    add(v, Lb, qa + qb)
            Vs, Ls, Cs = [], [], []
            for key in sorted(k for k in blocks if k[1] == Q):
                X = np.array(blocks.pop(key)).T
                w, U = np.linalg.eigh(X.T @ X)
                k = w > 1e-10 * w.max()
                Vs.append(X @ (U[:, k] / np.sqrt(w[k]))); Ls += [key[0]] * int(k.sum()); Cs += [key[2]] * int(k.sum())
            V[Q] = np.hstack(Vs); Lab[Q] = np.array(Ls); Cab[Q] = np.array(Cs)
        return V, Lab, Cab


    def components(N, sec, Q, V, Lv, mmax):
        """(M, column indices with L >= |M|, normalised M components) for |M| <= mmax, from the M = 0 columns by J+-."""
        yield 0, np.arange(V.shape[1]), V
        for d in (1, -1):
            ix = np.arange(V.shape[1]); Vm = V
            for m in range(1, mmax + 1):
                keep = np.nonzero(Lv[ix] >= m)[0]
                Ls = Lv[ix[keep]]; M = d * m; mp = m - 1
                J = (L.bilinear(sec[(Q, M - 1)], sec[(Q, M)], L.jplus_terms(N)) if d > 0 else
                     L.bilinear(sec[(Q, M + 1)], sec[(Q, M)], L.jminus_terms(N)))
                Vm = (J @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - mp * (mp + 1))[None, :]
                ix = ix[keep]
                yield M, ix, Vm


    def kbar_and_dipole(N, sec, Q, V, Lv, Cv, Kb, kcaps, dcaps):
        """Rotation-averaged Kbar at kcaps (as o2_drec.py) and the B_z matrix of each cap in dcaps (Q = 0 only)."""
        n = V.shape[1]
        tot = {c: np.zeros((n, n)) for c in kcaps}
        G1 = {}
        bix = {}
        for M, ix, Vm in components(N, sec, Q, V, Lv, 2 if kcaps else 1):
            for c in sorted(set(kcaps) | set(dcaps)):
                if c not in kcaps and abs(M) > 1:
                    continue
                if (M, c) not in bix:
                    bix[(M, c)] = L.block_index(sec[(Q, M)].states, N, c, L.a_keys(c))
                G = L.gram_K(Vm, bix[(M, c)], Kb[c], FLOOR)
                if c in kcaps:
                    tot[c][np.ix_(ix, ix)] += G
                if c in dcaps and abs(M) <= 1:
                    G1[(c, M)] = (ix, G)
            bix = {k: v for k, v in bix.items() if k[0] == M}
        same = (Lv[:, None] == Lv[None, :]) & (Cv[:, None] == Cv[None, :])
        kb = {}
        for c in kcaps:
            t = tot[c] * same / (2 * Lv[:, None] + 1)
            kb[c] = (t + t.T) / 2
        lam = {}
        for c in dcaps:
            ix0, G0 = G1[(c, 0)]
            pos = {M: {g: k for k, g in enumerate(G1[(c, M)][0])} for M in (-1, 1)}
            Lam = np.zeros((n, n))
            for i in np.nonzero(Lv == 1)[0]:
                for j in np.nonzero(Lv == 0)[0]:
                    Lam[i, j] = Lam[j, i] = 0.5 * (G0[i, j] + G0[j, i])
            for i in np.nonzero(Lv == 2)[0]:
                for j in np.nonzero(Lv == 1)[0]:
                    e = np.array([G1[(c, -1)][1][pos[-1][i], pos[-1][j]], G0[i, j], G1[(c, 1)][1][pos[1][i], pos[1][j]]])
                    Lam[i, j] = Lam[j, i] = C21 * (A21i @ e)[0]
            lam[c] = Lam
        return kb, lam


    def lowest_orth(Dsec, dsec):
        Q = np.eye(len(dsec)) - np.outer(dsec, dsec); U, sv, _ = np.linalg.svd(Q); Cm = U[:, sv > 0.5]
        e, W = np.linalg.eigh(Cm.T @ Dsec @ Cm)
        return Cm @ W[:, 0], e[0]


    def main():
        N = int(sys.argv[1]); h = N // 2
        t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:7.1f}s {rss():5.2f}GB] {m}", flush=True)
        St = AN.load(N, "even", FLOOR)                                    # stored production run (Q = 1 H data, checks)
        own = os.path.join(L.HERE, "data", f"hc_N{N}.json")
        hc = json.load(open(own if os.path.exists(own) else
                            os.path.join(L.FS, "twist", "on_results", f"o2wf_N{N}.json")))["h_c"]
        assert abs(hc - float(St["h_c"])) < 1e-12
        two, mu = L.ham_terms(N, hc)
        sec = {(Q, M): L.Sector(N, Q, M) for Q in (0, 1, 2) for M in range(-2, 3)}
        C0 = L.C_op(sec[(0, 0)])
        # ------------------------------------------------------------ H, Q = 0 (24 states, as the production run)
        H = L.build_H_par(sec[(0, 0)], two, mu)
        eH, vH = L.eig(H, 24); del H
        ell2 = np.sum((L.bilinear(sec[(0, 0)], sec[(0, 1)], L.jplus_terms(N)) @ vH) ** 2, axis=0)
        LH = np.rint((-1 + np.sqrt(1 + 4 * ell2)) / 2).astype(int)
        CH = np.rint(np.einsum("ij,ij->j", vH, C0 @ vH)).astype(int)
        log(f"N={N} h_c={hc:.6f}: H Q=0 done, |E - E_stored| max {np.abs(eH - St['eH_Q0']).max():.1e}")
        assert (LH == St["LH_Q0"]).all() and (CH == St["CH_Q0"]).all()
        psi0 = vH[:, 0].copy(); E0 = eH[0]
        # ------------------------------------------------------------ trial space, Kbar, dipoles
        V, Lab, Cab = trial_space(N, sec, psi0, C0)
        log("trial sizes " + " ".join(f"Q{Q}:{V[Q].shape[1]}" for Q in V)
            + " (stored " + " ".join(f"Q{Q}:{len(St[f'L_Q{Q}'])}" for Q in (0, 1)) + ")")
        kcaps = (h - 2, h - 1, h); dcaps = sorted({h, N - h})
        Kb = {}
        for c in sorted(set(kcaps) | set(dcaps)):
            Kb[c], _, _ = L.cap_K_blocks(psi0, L.block_index(sec[(0, 0)].states, N, c, L.a_keys(c)), FLOOR)
        kb, lam = {}, {}
        for Q in (0, 1):
            kb[Q], lq = kbar_and_dipole(N, sec, Q, V[Q], Lab[Q], Cab[Q], Kb, kcaps, dcaps if Q == 0 else [])
            if Q == 0:
                lam = lq
            log(f"Q={Q}: Kbar{' and dipoles' if Q == 0 else ''} done")
        _, lamH = kbar_and_dipole(N, sec, 0, vH, LH, CH, Kb, (), dcaps)
        log("dipoles between H eigenstates done")
        gens = {"antisym": sum(lam[c] for c in dcaps), "cap": lam[h]}
        gensH = {"antisym": sum(lamH[c] for c in dcaps), "cap": lamH[h]}
        # ------------------------------------------------------------ probes
        prb = {}
        for (nm, fl, l, qf, qt) in (("P1_00", "P1", 0, 0, 1), ("P1_20", "P1", 2, 0, 1),
                                    ("S0_00", "S0", 0, 0, 0), ("S0_20", "S0", 2, 0, 0)):
            op = L.bilinear(sec[(qf, 0)], sec[(qt, 0)], L.density_terms(N, l, 0, L.FLAV[fl][0]))
            prb[nm] = V[qt].T @ (op @ V[qf])
            if qt == 0:
                prb["H" + nm] = vH.T @ (op @ vH)
        XH = V[0].T @ vH                                                    # H eigenstates in B (Q = 0)
        del sec, C0
        # ------------------------------------------------------------ H states and T_sel
        blk = lambda Lw, Cw: [i for i in range(len(eH)) if LH[i] == Lw and CH[i] == Cw]
        iH = {"0": blk(0, 1)[0], "s": blk(0, 1)[1], "ds": blk(1, 1)[0], "T": blk(2, 1)[0], "d2s": blk(2, 1)[1]}
        DH = 3 * (eH - E0) / (eH[iH["T"]] - E0)
        res = {"N": N, "h_c": hc, "dcaps": dcaps, "kcaps": list(kcaps),
               "DH": {k: float(DH[i]) for k, i in iH.items()},
               "capture": {k: float(XH[:, i] @ XH[:, i]) for k, i in iH.items()}}
        HS = St["pH_S0_20"]; HP2, HP0 = St["pH_P1_20"], St["pH_P1_00"]     # stored H basis (Q = 1 rows needed)
        Hst = AN.hstates(St); jT, jd, js, j0 = (Hst[(2, 0, 1)][1][0], Hst[(2, 0, 1)][1][1], Hst[(0, 0, 1)][1][1],
                                                Hst[(0, 0, 1)][1][0])
        jphi = Hst[(0, 1, 0)][1][0]
        # signs of our T_H, d2s_H relative to the stored ones, from <s|n^S0_20|.> (s sign cancels in the product)
        tT = np.sign(prb["HS0_20"][iH["s"], iH["T"]] / HS[js, jT]); td = np.sign(prb["HS0_20"][iH["s"], iH["d2s"]] / HS[js, jd])
        res["check_H_moduli"] = float(max(abs(abs(prb["HS0_20"][iH["s"], iH["T"]]) - abs(HS[js, jT])),
                                          abs(abs(prb["HS0_20"][iH["s"], iH["d2s"]]) - abs(HS[js, jd]))))
        zH = prb["HS0_00"][iH["0"], iH["s"]]

        def fH(cT, cd):                       # T = cT T_H + cd d2s_H (our vectors)
            ppT = S15 * (cT * tT * HP2[jphi, jT] + cd * td * HP2[jphi, jd]) / HP0[jphi, j0]
            ssT = S15 * (cT * prb["HS0_20"][iH["s"], iH["T"]] + cd * prb["HS0_20"][iH["s"], iH["d2s"]]) / zH
            return {"f_ppT": float(abs(ppT)), "f_ssT": float(abs(ssT))}

        res["H"] = fH(1.0, 0.0)
        res["H_stored"] = {k: float(AN.analyse_H(St)["ope"][k]) for k in ("f_ppT", "f_ssT")}
        res["T_sel"] = {}
        for g, LmH in gensH.items():
            kT = LmH[iH["ds"], iH["T"]] * (1 - DH[iH["ds"]] + DH[iH["T"]]) / 2
            kd = LmH[iH["ds"], iH["d2s"]] * (1 - DH[iH["ds"]] + DH[iH["d2s"]]) / 2
            ph = np.arctan2(-kT, kd)
            res["T_sel"][g] = dict(fH(np.cos(ph), np.sin(ph)), w_d2s=float(np.sin(ph) ** 2),
                                   vac=float(np.linalg.norm(LmH[:, iH["0"]]) / np.linalg.norm(LmH[:, iH["s"]])))
            res["T_sel"][g]["_vec"] = (np.cos(ph) * XH[:, iH["T"]] + np.sin(ph) * XH[:, iH["d2s"]])
        # ------------------------------------------------------------ reconstruction: T_rec and T_proj
        stored = {}
        for sc, (caps, conds) in AN.schemes(N).items():
            stored[sc] = AN.analyse(St, caps, conds, "rec")["ope"]
            w = L.lam(caps, N, conds)
            st = {}
            for Q in (0, 1):
                D = sum(wi * kb[Q][c] for c, wi in zip(caps, w))
                for key in set(zip(Lab[Q].tolist(), Cab[Q].tolist())):
                    ii = np.nonzero((Lab[Q] == key[0]) & (Cab[Q] == key[1]))[0]
                    e, U = np.linalg.eigh(D[np.ix_(ii, ii)])
                    full = np.zeros((len(Lab[Q]), len(ii))); full[ii] = U
                    st[(key[0], Q, key[1])] = (e, full, ii, D[np.ix_(ii, ii)])
            v0, vs, vds = st[(0, 0, 1)][1][:, 0], st[(0, 0, 1)][1][:, 1], st[(1, 0, 1)][1][:, 0]
            vphi = st[(0, 1, 0)][1][:, 0]
            eT, UT, iiT, DT = st[(2, 0, 1)]
            p0 = vphi @ prb["P1_00"] @ v0; z0 = vs @ prb["S0_00"] @ v0

            def frec(t):
                return {"f_ppT": float(abs(S15 * (vphi @ prb["P1_20"] @ t) / p0)),
                        "f_ssT": float(abs(S15 * (vs @ prb["S0_20"] @ t) / z0))}

            def over(t):
                o = {"F_T": float((XH[:, iH["T"]] @ t) ** 2), "w_d2s": float((XH[:, iH["d2s"]] @ t) ** 2)}
                o.update({f"F_Tsel_{g}": float((r["_vec"] @ t) ** 2) for g, r in res["T_sel"].items()})
                return o

            tr = UT[:, 0]
            out = {"T_rec": dict(frec(tr), **over(tr)), "check": {k: stored[sc][k] for k in ("f_ppT", "f_ssT")}}
            for g, Lm in gens.items():
                dv = (Lm @ vds)[iiT]; frac = float(dv @ dv / np.sum((Lm @ vds)[Lab[0] == 2] ** 2))
                dv = dv / np.linalg.norm(dv)
                t, _ = lowest_orth(DT, dv); tp = np.zeros(len(Lab[0])); tp[iiT] = t
                dfull = np.zeros(len(Lab[0])); dfull[iiT] = dv
                out[f"T_proj_{g}"] = dict(frec(tp), **over(tp), F_d_d2s=float((XH[:, iH["d2s"]] @ dfull) ** 2),
                                          d_frac_C=frac,
                                          vac=float(np.linalg.norm(Lm @ v0) / np.linalg.norm(Lm @ vs)))
            res[sc] = out
        for g in res["T_sel"]:
            res["T_sel"][g].pop("_vec")
        # ------------------------------------------------------------ report
        print(f"\n=== O(2) N={N}: unprojected check (this run / stored o2_analyze)")
        for sc in ("C", "G"):
            print(f"  {sc}: f_ppT {res[sc]['T_rec']['f_ppT']:.5f}/{res[sc]['check']['f_ppT']:.5f}"
                  f"  f_ssT {res[sc]['T_rec']['f_ssT']:.5f}/{res[sc]['check']['f_ssT']:.5f}")
        print(f"  H: f_ppT {res['H']['f_ppT']:.5f}/{res['H_stored']['f_ppT']:.5f}  f_ssT {res['H']['f_ssT']:.5f}/"
              f"{res['H_stored']['f_ssT']:.5f}  (|pH| check {res['check_H_moduli']:.1e}); capture {res['capture']}")
        for g in gens:
            ts = res["T_sel"][g]
            print(f"  [{g}] T_sel: f_ppT {ts['f_ppT']:.4f} f_ssT {ts['f_ssT']:.4f} w_d2s {ts['w_d2s']:.4f} |B0|/|Bs| {ts['vac']:.2e}")
            for sc in ("C", "G"):
                r, p = res[sc]["T_rec"], res[sc][f"T_proj_{g}"]
                print(f"     {sc}: T_rec f_ppT {r['f_ppT']:.4f} f_ssT {r['f_ssT']:.4f} F_T {r['F_T']:.4f} w {r['w_d2s']:.4f}"
                      f" | T_proj f_ppT {p['f_ppT']:.4f} f_ssT {p['f_ssT']:.4f} F_T {p['F_T']:.4f} w {p['w_d2s']:.4f}"
                      f" F(T_sel) {p[f'F_Tsel_{g}']:.4f} F(d,d2s_H) {p['F_d_d2s']:.4f}")
        path = os.path.join(L.HERE, "data", f"o2_tproj_N{N}.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        log(f"saved {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def fm_o2():
    """Scheme F (full modular Hamiltonian) for the O(2) Wilson-Fisher example of the Letter (exact diagonalization).

Uses the stored production run data/o2drec_N{N}_even.npz of examples/o2_wf (trial space, Kbar of caps <= N/2,
probe matrices, H overlaps) and adds the complement cap N - l_F, rebuilt in the same trial space:
  * |0> from H (Q = 0) at the stored h_c; trial space rebuilt as o2_tproj.trial_space (chans2 = even), Q = 0, 1, 2;
  * the rebuilt Kbar of cap l_F is compared with the stored one entry by entry, which checks that the trial
    coordinates coincide (abort otherwise);
  * caps in low-rank form (fm_drec.cap_lowrank), M = 0, +-1, +-2 components from J_+- ladders (o2_tproj.components).
Scheme F: D = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F),  Vhat = -2 pi cot theta,  l_F = N/2 - 1 (even N), (N-1)/2 (odd N).
Spectra, fidelities and OPE ratios from o2_analyze (vacuum 'rec'), next to schemes C and G at the same floor.
usage: .venv/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_o2.py N   -> full_modular/data/fm_o2_N{N}.json

[research file: eb_drec/full_modular/fm_o2.py]
    """
    import os, sys, json, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_o2.py')))
    EB = os.path.dirname(HERE)
    O2 = os.path.join(EB, "examples", "o2_wf")
    sys.path.insert(0, O2)
    L = globals()['o2lib']()   # was: import o2lib as L
    TP = globals()['o2_tproj']()   # was: import o2_tproj as TP
    AN = globals()['o2_analyze']()   # was: import o2_analyze as AN
    sys.path.insert(0, HERE)
    _fm_drec = bootstrap.fm_drec(); cap_lowrank, gram_lowrank, geo_hat = _fm_drec.cap_lowrank, _fm_drec.gram_lowrank, _fm_drec.geo_hat   # was: from fm_drec import cap_lowrank, gram_lowrank, geo_hat

    FLOORS = (1e-10, 1e-14, 1e-16)                               # stored floors of the production run


    def rss():
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


    def main():
        N = int(sys.argv[1]); h = N // 2
        lF = h - 1 if N % 2 == 0 else h; cF = N - lF
        t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:7.1f}s {rss():5.2f}GB] {m}", flush=True)
        St = AN.load(N, "even", 1e-14)
        own = os.path.join(O2, "data", f"hc_N{N}.json")
        hc = json.load(open(own if os.path.exists(own) else
                            os.path.join(L.FS, "twist", "on_results", f"o2wf_N{N}.json")))["h_c"]
        assert abs(hc - float(St["h_c"])) < 1e-12
        two, mu = L.ham_terms(N, hc)
        sec = {(Q, M): L.Sector(N, Q, M) for Q in (0, 1, 2) for M in range(-2, 3)}
        C0 = L.C_op(sec[(0, 0)])
        H = L.build_H_par(sec[(0, 0)], two, mu)
        e, v = L.eig(H, 4); del H
        psi0 = v[:, 0].copy()
        log(f"N={N} h_c={hc:.6f}: E0 {e[0]:.10f} (stored {float(St['E0']):.10f}), caps l_F={lF}, N-l_F={cF}")
        assert abs(e[0] - float(St["E0"])) < 1e-8
        V, Lab, Cab = TP.trial_space(N, sec, psi0, C0, Qs=(0, 1, 2))
        for Q in (0, 1, 2):
            assert (Lab[Q] == St[f"L_Q{Q}"]).all() and (Cab[Q] == St[f"C_Q{Q}"]).all(), f"trial labels differ, Q={Q}"
        log("trial sizes " + " ".join(f"Q{Q}:{V[Q].shape[1]}" for Q in V))
        b00 = {c: L.block_index(sec[(0, 0)].states, N, c, L.a_keys(c)) for c in (lF, cF)}
        LR = {}
        for c in (lF, cF):
            for f in FLOORS:
                LR[(c, f)] = cap_lowrank(psi0, b00[c], f)
        log("caps in low-rank form")
        kb, kw = {}, {}
        for Q in (0, 1, 2):
            n = V[Q].shape[1]
            tot = {(c, f): np.zeros((n, n)) for c in (lF, cF) for f in FLOORS}
            ker = {f: np.zeros((n, n)) for f in FLOORS}
            for M, ix, Vm in TP.components(N, sec, Q, V[Q], Lab[Q], 2):
                for c in (lF, cF):
                    bi = b00[c] if (Q, M) == (0, 0) else L.block_index(sec[(Q, M)].states, N, c, L.a_keys(c))
                    for f in FLOORS:
                        GK, GKer = gram_lowrank(Vm, bi, *LR[(c, f)])
                        tot[(c, f)][np.ix_(ix, ix)] += GK
                        if c == cF:
                            ker[f][np.ix_(ix, ix)] += GKer
            same = (Lab[Q][:, None] == Lab[Q][None, :]) & (Cab[Q][:, None] == Cab[Q][None, :])
            nrm = same / (2 * Lab[Q][:, None] + 1)
            for (c, f), t in tot.items():
                t = t * nrm; kb[(c, f, Q)] = (t + t.T) / 2
            for f, t in ker.items():
                t = t * nrm; kw[(f, Q)] = (t + t.T) / 2
            log(f"Q={Q} done")
        # coordinates check against the stored production Kbar of cap l_F
        chk = max(float(np.abs(kb[(lF, f, Q)] - St[f"kbar_{lF}_{f:g}_Q{Q}"]).max() /
                        np.abs(St[f"kbar_{lF}_{f:g}_Q{Q}"]).max()) for f in FLOORS for Q in (0, 1, 2))
        log(f"rebuilt Kbar_{lF} vs stored: max relative deviation {chk:.1e}")
        assert chk < 1e-6, "trial coordinates differ from the stored run"
        Vh = geo_hat(lF, N)["V"]
        res = {"N": N, "lF": lF, "cF": cF, "Vhat": Vh, "check_kbar": chk, "H": AN.analyse_H(St)}
        orig = AN.drec
        for f in FLOORS:
            B = AN.load(N, "even", f)
            for Q in (0, 1, 2):
                B[f"khat_Q{Q}"] = (kb[(lF, f, Q)] - kb[(cF, f, Q)]) / Vh
            AN.drec = lambda B_, caps, conds: (({Q: B_[f"khat_Q{Q}"] for Q in (0, 1, 2)}, np.array([1.0]))
                                               if caps == "F" else orig(B_, caps, conds))
            row = {"F": AN.analyse(B, "F", None, "rec")}
            for sname, (caps, conds) in AN.schemes(N).items():
                row[sname] = AN.analyse(B, caps, conds, "rec")
            # kernel weights of the selected F states, and the vacuum residual of Khat
            D = {Q: B[f"khat_Q{Q}"] for Q in (0, 1, 2)}
            st = AN.diag_blocks(D, B)
            w = {}
            for name, (blk, k) in AN.NAMES.items():
                vv = st[blk][1][:, k]; w[name] = float(vv @ kw[(f, blk[1])] @ vv)
            row["F"]["w_ker"] = w
            u0 = B["u0"]; row["F"]["vac_residual"] = float(np.linalg.norm(D[0] @ u0) / np.linalg.norm(D[0], 2))
            row["F"]["raw"] = {k: v * row["F"]["raw_T"] / 3 for k, v in row["F"]["spec"].items()}
            res[f"{f:g}"] = row
            AN.drec = orig
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        path = os.path.join(HERE, "data", f"fm_o2_N{N}.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        # printout
        keys = ["f_pps", "f_ppt", "f_ppJ", "f_ppT", "f_sss", "f_tts"]
        print(f"\nO(2) N={N}, scheme F caps ({lF}, {cF}), Vhat {Vh:.3f}")
        print(f"{'':12s} " + " ".join(f"{k:>8s}" for k in keys))
        print(f"{'bootstrap':12s} " + " ".join(f"{AN.REF_OPE[k]:8.4f}" for k in keys))
        print(f"{'H':12s} " + " ".join(f"{res['H']['ope'][k]:8.4f}" for k in keys))
        for f in FLOORS:
            for s in ("C", "G", "F"):
                print(f"{s+' '+format(f,'g'):12s} " + " ".join(f"{res[f'{f:g}'][s]['ope'][k]:8.4f}" for k in keys))
        print("levels, T-calibrated (raw D units for F):")
        lv = ["phi", "t", "s", "J", "T", "d phi"]
        print(f"{'':12s} " + " ".join(f"{k:>8s}" for k in lv))
        print(f"{'H':12s} " + " ".join(f"{res['H']['spec'].get(k, np.nan):8.3f}" for k in lv))
        for f in FLOORS:
            r = res[f"{f:g}"]
            for s in ("G", "F"):
                print(f"{s+' '+format(f,'g'):12s} " + " ".join(f"{r[s]['spec'].get(k, np.nan):8.3f}" for k in lv))
            print(f"{'F raw '+format(f,'g'):12s} " + " ".join(f"{r['F']['raw'].get(k, np.nan):8.3f}" for k in lv)
                  + f"   w_ker " + " ".join(f"{k}:{x:.3f}" for k, x in r["F"]["w_ker"].items())
                  + f"   vac res {r['F']['vac_residual']:.1e}")
        print("fidelities F (1e-14): " + " ".join(f"{k}:{x:.4f}" for k, x in res["1e-14"]["F"]["fid"].items()))
        log(f"-> {os.path.relpath(path, EB)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def fm_o2_desc():
    """Descendant-projected stress tensor with scheme F for the O(2) Wilson-Fisher example (Letter App. C 1, Table VII).

Runs the production pipeline ../examples/o2_wf/o2_tproj.py unchanged (T_rec, T_sel, T_proj with the generators
'antisym' = (K_A - K_Abar)^(1) and 'cap' = K_h^(1); schemes C, G), with scheme F added as further schemes F{pmin}:
  D_F = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F),  l_F = N/2 - 1 (even N), (N-1)/2 (odd N),
both caps in low-rank form at the floors of fm_o2.py, in the trial space of o2_tproj (Q = 0, 1).
Hooks (monkeypatches, nothing in examples/ is edited):
  trial_space       records psi0 and the sectors;
  kbar_and_dipole   adds D_F to the Kbar dictionary of the trial spaces (not of the H states);
  AN.schemes, L.lam add the schemes F{pmin} with unit weight on D_F;
  AN.analyse        for F returns the unprojected estimators of fm_o2.py (full_modular/data/fm_o2_N{N}.json),
                    so the 'check' entry compares the unprojected F of this run with that file;
  open (in o2_tproj) writes go to full_modular/data/fm_o2_tproj_N{N}.json, never to examples/o2_wf/data.
Checks: C and G reproduce examples/o2_wf/data/o2_tproj_N{N}.json; low-rank cap l_F equals the dense cap at 1e-14.
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_o2_desc.py N

[research file: eb_drec/full_modular/fm_o2_desc.py]
    """
    import os, sys, json, builtins, hashlib
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_o2_desc.py')))
    EB = os.path.dirname(HERE)
    O2 = os.path.join(EB, "examples", "o2_wf")
    sys.path.insert(0, O2)
    L = globals()['o2lib']()   # was: import o2lib as L
    TP = globals()['o2_tproj']()   # was: import o2_tproj as TP
    AN = globals()['o2_analyze']()   # was: import o2_analyze as AN
    sys.path.insert(0, HERE)
    _fm_drec = bootstrap.fm_drec(); cap_lowrank, gram_lowrank, geo_hat = _fm_drec.cap_lowrank, _fm_drec.gram_lowrank, _fm_drec.geo_hat   # was: from fm_drec import cap_lowrank, gram_lowrank, geo_hat

    FLOORS = (1e-10, 1e-14, 1e-16)

    def main():
        N = int(sys.argv[1]); h = N // 2
        lF = h - 1 if N % 2 == 0 else h; cF = N - lF
        VH = geo_hat(lF, N)["V"]
        S = {"LR": {}}
        FMO2 = json.load(open(os.path.join(HERE, "data", f"fm_o2_N{N}.json")))
        PROD = os.path.join(O2, "data", f"o2_tproj_N{N}.json")
        md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
        PROD_MD5 = md5(PROD)

        _trial_space, _kbar_and_dipole, _schemes, _lam, _analyse = TP.trial_space, TP.kbar_and_dipole, AN.schemes, L.lam, AN.analyse


        def trial_space(N_, sec, psi0, C0, Qs=(0, 1)):
            S["psi0"], S["sec"] = psi0.copy(), sec
            return _trial_space(N_, sec, psi0, C0, Qs)


        def kbar_and_dipole(N_, sec, Q, V, Lv, Cv, Kb, kcaps, dcaps):
            kb, lam = _kbar_and_dipole(N_, sec, Q, V, Lv, Cv, Kb, kcaps, dcaps)
            if not kcaps:                                            # dipoles between H eigenstates: nothing to add
                return kb, lam
            b00 = {c: L.block_index(sec[(0, 0)].states, N_, c, L.a_keys(c)) for c in (lF, cF)}
            for c in (lF, cF):
                for f in FLOORS:
                    if (c, f) not in S["LR"]:
                        S["LR"][(c, f)] = cap_lowrank(S["psi0"], b00[c], f)
            n = V.shape[1]
            tot = {(c, f): np.zeros((n, n)) for c in (lF, cF) for f in FLOORS}
            for M, ix, Vm in TP.components(N_, sec, Q, V, Lv, 2):
                for c in (lF, cF):
                    bi = b00[c] if (Q, M) == (0, 0) else L.block_index(sec[(Q, M)].states, N_, c, L.a_keys(c))
                    for f in FLOORS:
                        tot[(c, f)][np.ix_(ix, ix)] += gram_lowrank(Vm, bi, *S["LR"][(c, f)])[0]
            same = (Lv[:, None] == Lv[None, :]) & (Cv[:, None] == Cv[None, :])
            sym = lambda t: (t + t.T) / 2
            k = {key: sym(t * same / (2 * Lv[:, None] + 1)) for key, t in tot.items()}
            if lF in kb:
                S[f"check_lowrank_Q{Q}"] = float(np.abs(k[(lF, 1e-14)] - kb[lF]).max() / np.abs(kb[lF]).max())
            for f in FLOORS:
                kb[f"F{f:g}"] = (k[(lF, f)] - k[(cF, f)]) / VH
            return kb, lam


        def schemes(N_):
            s = dict(_schemes(N_))
            s.update({f"F{f:g}": ((f"F{f:g}",), ("Fhat",)) for f in FLOORS})
            return s


        def lam(caps, n, conds):
            return np.array([1.0]) if conds == ("Fhat",) else _lam(caps, n, conds)


        def analyse(B, caps, conds, vac):
            if isinstance(caps, tuple) and isinstance(caps[0], str) and caps[0].startswith("F"):
                return {"ope": FMO2[caps[0][1:]]["F"]["ope"]}
            return _analyse(B, caps, conds, vac)


        OUT = os.path.join(HERE, "data", f"fm_o2_tproj_N{N}.json")


        def _open(p, mode="r", *a, **k):
            if any(m in mode for m in "wax+"):
                return builtins.open(OUT, mode, *a, **k)
            return builtins.open(p, mode, *a, **k)


        TP.trial_space, TP.kbar_and_dipole, AN.schemes, L.lam, AN.analyse, TP.open = \
            trial_space, kbar_and_dipole, schemes, lam, analyse, _open
        sys.argv = [sys.argv[0], str(N)]
        TP.main()
        assert md5(PROD) == PROD_MD5, "production file changed"
        res = json.load(open(OUT))
        res.update({"lF": lF, "cF": cF, "Vhat": VH, "check_lowrank": {k: v for k, v in S.items() if k.startswith("check")}})
        if PROD_MD5:
            prod = json.load(open(PROD))
            res["check_CG_vs_production"] = max(abs(res[sc][t][q] - prod[sc][t][q]) for sc in ("C", "G")
                                                for t in ("T_rec", "T_proj_antisym", "T_proj_cap") for q in ("f_ppT", "f_ssT"))
        json.dump(res, builtins.open(OUT, "w"), indent=1, default=float)
        print(f"\n=== scheme F, caps ({lF}, {cF}), Vhat {VH:.4f}; low-rank cap check {res['check_lowrank']}; "
              f"C/G vs production {res.get('check_CG_vs_production', 'no production file')}")
        for g in ("antisym", "cap"):
            ts = res["T_sel"][g]
            print(f"  [{g}] T_sel f_ppT {ts['f_ppT']:.4f} f_ssT {ts['f_ssT']:.4f}")
            for sc in ["C", "G"] + [f"F{f:g}" for f in FLOORS]:
                r, p = res[sc]["T_rec"], res[sc][f"T_proj_{g}"]
                print(f"     {sc:7s} T_rec f_ppT {r['f_ppT']:.4f}/{r['check']['f_ppT'] if 'check' in r else res[sc]['check']['f_ppT']:.4f}"
                      f" f_ssT {r['f_ssT']:.4f} F_T {r['F_T']:.4f} w {r['w_d2s']:.4f}"
                      f" | T_proj f_ppT {p['f_ppT']:.4f} f_ssT {p['f_ssT']:.4f} F_T {p['F_T']:.4f} w {p['w_d2s']:.4f}"
                      f" F(T_sel) {p[f'F_Tsel_{g}']:.4f} F(d,d2s_H) {p['F_d_d2s']:.4f}")
        print(f"-> {os.path.relpath(OUT, EB)}")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o2_mps_analyze():
    """ED vs MPS (mps_on.py) comparison for the O(2) example: same analysis as o2_analyze.py, tolerant of the smaller DMRG list
of Hamiltonian states (0, s, phi, d phi, t, J, T).
usage: python -B o2_mps_analyze.py N chi [--ed]     (--ed: print the ED numbers from o2drec_N{N}_even.npz next to MPS)

[research file: eb_drec/examples/o2_wf/o2_mps_analyze.py]
    """
    import sys, os, json
    import numpy as np
    A = globals()['o2_analyze']()   # was: import o2_analyze as A

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o2_wf/o2_mps_analyze.py')))
    KEYS = ["f_pps", "f_ppt", "f_ppJ", "f_ppT", "f_sss", "f_tts", "f_ssT", "f_pps[S0]"]
    LEV = ["phi", "t", "s", "d phi", "J", "T"]


    def loadf(fn, floor=1e-14):
        d = np.load(os.path.join(HERE, "data", fn), allow_pickle=True); B = {k: d[k] for k in d.files}; B["floor"] = floor
        return B


    def ratios(me):
        p0 = me("P1_00", "phi", "0"); z0 = me("S0_00", "s", "0"); d0 = me("S0_00", "0", "0"); r = {}
        f = {"f_pps": lambda: me("P1_00", "phi", "s") / p0, "f_ppt": lambda: me("P1_00_12", "t", "phi") / p0,
             "f_ppJ": lambda: A.S3 * me("P1_10", "phi", "J") / p0, "f_ppT": lambda: A.S15 * me("P1_20", "phi", "T") / p0,
             "f_sss": lambda: (me("S0_00", "s", "s") - d0) / z0, "f_tts": lambda: (me("S0_00_22", "t", "t") - d0) / z0,
             "f_ssT": lambda: A.S15 * me("S0_20", "s", "T") / z0, "f_pps[S0]": lambda: (me("S0_00_11", "phi", "phi") - d0) / z0}
        for k, g in f.items():
            try:
                r[k] = abs(g())
            except (IndexError, KeyError):
                pass
        return r


    def analyse(B, caps, conds, vac="rec"):
        D, w = A.drec(B, caps, conds); st = A.diag_blocks(D, B, B["u0"] if vac == "in" else None); H = A.hstates(B)
        vec = lambda nm: st[A.NAMES[nm][0]][1][:, A.NAMES[nm][1]]
        res = {"w": w.tolist(), "sum|w|": float(np.abs(w).sum()), "ope": ratios(lambda p, a, b: float(vec(a) @ B[f"pB_{p}"] @ vec(b)))}
        e0, eT = st[(0, 0, 1)][0][0], st[(2, 0, 1)][0][0]; spec, fid = {}, {}
        for (nm, blk, k, ref) in A.LEVELS:
            if blk in st and len(st[blk][0]) > k:
                spec[nm] = 3 * (st[blk][0][k] - e0) / (eT - e0)
                if blk in H and len(H[blk][1]) > k:
                    fid[nm] = float((B[f"ovH_Q{blk[1]}"][:, H[blk][1][k]] @ st[blk][1][:, k]) ** 2)
        fid["0"] = float((B["ovH_Q0"][:, H[(0, 0, 1)][1][0]] @ st[(0, 0, 1)][1][:, 0]) ** 2)
        res.update(spec=spec, fid=fid, spec_J={k: v * 2 / spec["J"] for k, v in spec.items()}, raw_T=float(eT - e0),
                   raw_phi=float(st[(0, 1, 0)][0][0] - e0))
        return res


    def analyse_H(B):
        H = A.hstates(B); idx = lambda nm: H[A.NAMES[nm][0]][1][A.NAMES[nm][1]]
        e0, eT = H[(0, 0, 1)][0][0], H[(2, 0, 1)][0][0]
        spec = {nm: 3 * (H[blk][0][k] - e0) / (eT - e0) for (nm, blk, k, ref) in A.LEVELS if blk in H and len(H[blk][0]) > k}
        cap = {}
        for nm, (blk, k) in A.NAMES.items():
            try:
                cap[nm] = float(np.sum(B[f"ovH_Q{blk[1]}"][:, idx(nm)] ** 2))
            except IndexError:
                pass
        return {"ope": ratios(lambda p, a, b: float(B[f"pH_{p}"][idx(a), idx(b)])), "spec": spec, "capture": cap,
                "spec_J": {k: v * 2 / spec["J"] for k, v in spec.items()}}


    def full(B):
        R = {"H": analyse_H(B)}
        for s, (caps, conds) in A.schemes(int(B["N"])).items():
            for vac in ("rec", "in"):
                R[f"{s}_{vac}"] = analyse(B, caps, conds, vac)
        return R

    def main():
        N, chi = int(sys.argv[1]), sys.argv[2]
        fl = float(sys.argv[sys.argv.index("--floor") + 1]) if "--floor" in sys.argv else 1e-14
        M = full(loadf(f"o2drec_N{N}_mps{chi}.npz", fl))
        E = full(loadf(f"o2drec_N{N}_even.npz", fl)) if "--ed" in sys.argv else None
        print(f"N={N} chi={chi} floor={fl:g}")
        dev = []
        for part, sub, keys in (("H", "spec", LEV), ("C_rec", "spec", LEV), ("G_rec", "spec", LEV), ("H", "ope", KEYS),
                                ("C_rec", "ope", KEYS), ("G_rec", "ope", KEYS), ("C_in", "ope", KEYS[:4]), ("C_rec", "fid", LEV + ["0"]),
                                ("G_rec", "fid", LEV + ["0"]), ("H", "capture", ["0", "s", "phi", "t", "J", "T"])):
            for k in keys:
                m = M[part][sub].get(k)
                if m is None:
                    continue
                if E is not None:
                    e = E[part][sub][k]; dev.append(abs(m - e))
                    print(f"{part:6s} {sub:7s} {k:10s} ED {e:12.8f}  MPS {m:12.8f}  diff {m-e:+.1e}")
                else:
                    print(f"{part:6s} {sub:7s} {k:10s} MPS {m:12.8f}")
        if E is not None:
            print(f"max |MPS - ED| = {max(dev):.1e}")
        json.dump(M, open(os.path.join(HERE, "data", f"mps_analysis_N{N}_chi{chi}_f{fl:g}.json"), "w"), indent=1, default=float)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_on_mps_analyse():
    """Analysis of the fm_on_mps.py runs (scheme F at the O(N) DMRG sizes).

O(2):  o2 N chi [chi_b] [floors]  -- schemes C, G (o2_analyze.schemes) and F through o2_mps_analyze.analyse, with
       o2_analyze.drec hooked for caps == "F":  D_Q = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F) at the floor of B.
       Reads full_modular/on_mps/o2_wf/data/o2drec_N{N}_mps{chi}[_b{chi_b}].npz (or, with --prod, the production npz,
       which has no complement cap: C and G only, a check of this code against the production json).
       Check: C and G against examples/o2_wf/data/mps_analysis_N{N}_chi{chi}[_b{chi_b}]_f{floor}.json.
       -> full_modular/data/fm_o2_mps_N{N}_chi{chi}[_b{chi_b}].json
O(3):  gen  -- (re)generates fm_o3_mps_analyze.py from ../examples/o3_wf/o3_mps_analyze.py (paths, caps from the kbar keys,
       scheme F in combos_for); run that file as  fm_o3_mps_analyze.py N chi [chi_b].
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_on_mps_analyse.py o2 12 4000 2500

[research file: eb_drec/full_modular/fm_on_mps_analyse.py]
    """
    import os, sys, json
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_on_mps_analyse.py')))
    EB = os.path.dirname(HERE)
    O2 = os.path.join(EB, "examples", "o2_wf")
    O3 = os.path.join(EB, "examples", "o3_wf")
    sys.path.insert(0, HERE)
    _fm_drec = bootstrap.fm_drec(); geo_hat = _fm_drec.geo_hat   # was: from fm_drec import geo_hat


    def make_fm_o3_mps_analyze():
        src = open(os.path.join(O3, "o3_mps_analyze.py")).read()
        hdr = ('"""GENERATED from ../examples/o3_wf/o3_mps_analyze.py (do not edit by hand; see make_fm_o3_mps_analyze in '
               'fm_on_mps_analyse.py).\nChanges: input npz from full_modular/on_mps/o3_wf/data (fm_on_mps.py run, with the '
               'complement cap), output json to\nfull_modular/data/fm_o3_mps_*, caps read from the kbar keys, and scheme F = '
               '((l_F, N - l_F), ("F",)) with weights\n(1, -1) / Vhat(l_F) added to combos_for.  Casimir data and drec_raw '
               'replay are read from the production folder.\nOriginal docstring follows.\n')
        rep = [
            ('"""Analysis of the mps_on O(3) output', hdr + 'Analysis of the mps_on O(3) output'),
            ('HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)',
             'FM = os.path.dirname(os.path.abspath(__file__)); HERE = os.path.join(os.path.dirname(FM), "examples", "o3_wf"); '
             'sys.path.insert(0, HERE); sys.path.insert(0, FM)'),
            ('Z = np.load(os.path.join(HERE, "data", f"o3drec_N{N}_mps{chi}{TAG}.npz"), allow_pickle=True)',
             'Z = np.load(os.path.join(FM, "on_mps", "o3_wf", "data", f"o3drec_N{N}_mps{chi}{TAG}.npz"), allow_pickle=True)\n'
             'from fm_drec import geo_hat as _gh\n'
             '_lF = N // 2 - 1 if N % 2 == 0 else N // 2; _cF = N - _lF; _VH = _gh(_lF, N)["V"]\n'
             '_lam0, _combos0 = lam, combos_for\n'
             'lam = lambda cc, n, cd: (np.array([1 / _VH, -1 / _VH]) if tuple(cd) == ("F",) else _lam0(cc, n, cd))\n'
             'combos_for = lambda n: dict(_combos0(n), F=((_lF, _cF), ("F",)))'),
            ('caps, floors = [int(c) for c in Z["caps"]], [float(f) for f in Z["floors"]]',
             'caps, floors = sorted({int(k.split("_")[1]) for k in Z.files if k.startswith("kbar_")}), [float(f) for f in Z["floors"]]'),
            ('out = os.path.join(HERE, "data", f"o3drec_N{N}_mps{chi}{TAG}_an.json")',
             'out = os.path.join(FM, "data", f"fm_o3_mps_N{N}_chi{chi}{TAG}_an.json")'),
            ('"S_A": {l: float(Z[f"SA_{l}"]) for l in caps}}',
             '"S_A": {l: float(Z[f"SA_{l}"]) for l in caps if f"SA_{l}" in Z.files}}'),     # no S_A stored for the complement cap
        ]
        for a, b in rep:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        open(os.path.join(HERE, "fm_o3_mps_analyze.py"), "w").write(src)


    def o2(N, chi, chi_b, floors=(1e-10, 1e-14), prod=False):
        sys.path.insert(0, O2)
        A = globals()['o2_analyze']()   # was: import o2_analyze as A
        OMA = globals()['o2_mps_analyze']()   # was: import o2_mps_analyze as OMA
        tag = "" if chi_b == chi else f"_b{chi_b}"
        src = os.path.join(O2 if prod else os.path.join(HERE, "on_mps", "o2_wf"), "data", f"o2drec_N{N}_mps{chi}{tag}.npz")
        d = np.load(src, allow_pickle=True)
        h = N // 2; lF = h - 1 if N % 2 == 0 else h; cF = N - lF; VH = geo_hat(lF, N)["V"]
        hasF = any(k.startswith(f"kbar_{cF}_") for k in d.files)
        orig = A.drec
        A.drec = lambda B, caps, conds: (({Q: (B[f"kbar_{lF}_{B['floor']:g}_Q{Q}"] - B[f"kbar_{cF}_{B['floor']:g}_Q{Q}"]) / VH
                                           for Q in (0, 1, 2)}, np.array([1.0])) if caps == "F" else orig(B, caps, conds))
        res = {"N": N, "chi": chi, "chi_b": chi_b, "lF": lF, "cF": cF, "Vhat": VH, "source": os.path.relpath(src, EB)}
        keys = ["f_pps", "f_ppt", "f_ppJ", "f_ppT", "f_sss", "f_tts", "f_ssT"]
        for fl in floors:
            B = {k: d[k] for k in d.files}; B["floor"] = fl
            r = {"H": OMA.analyse_H(B)}
            for s, (caps, conds) in A.schemes(N).items():
                r[s] = OMA.analyse(B, caps, conds)
            if hasF:
                r["F"] = OMA.analyse(B, "F", None)
                D, _ = A.drec(B, "F", None); u0 = B["u0"]
                r["F"]["vac_residual"] = float(np.linalg.norm(D[0] @ u0) / np.linalg.norm(D[0], 2))
                r["F"]["raw"] = {k: v * r["F"]["raw_T"] / 3 for k, v in r["F"]["spec"].items()}
            pj = os.path.join(O2, "data", f"mps_analysis_N{N}_chi{chi}{tag}_f{fl:g}.json")
            if os.path.exists(pj):
                P = json.load(open(pj))
                r["check_CG_vs_production"] = max(abs(r[s]["ope"][k] - P[f"{s}_rec"]["ope"][k]) for s in ("C", "G")
                                                  for k in r[s]["ope"] if k in P[f"{s}_rec"]["ope"])
            res[f"{fl:g}"] = r
            print(f"O(2) N={N} chi={chi}{tag} floor {fl:g}: C/G vs production {r.get('check_CG_vs_production', 'n/a')}"
                  + (f", vacuum residual of Khat {r['F']['vac_residual']:.1e}" if hasF else ", no complement cap in this file"))
            print(f"  {'':4s} " + " ".join(f"{k:>8s}" for k in keys))
            for s in ["H", "C", "G"] + (["F"] if hasF else []):
                print(f"  {s:4s} " + " ".join(f"{r[s]['ope'].get(k, float('nan')):8.4f}" for k in keys)
                      + (f"   fid T {r[s]['fid'].get('T', float('nan')):.4f}" if s != "H" else ""))
            if hasF:
                print("  F raw levels: " + " ".join(f"{k} {v:.3f}" for k, v in r["F"]["raw"].items()))
        A.drec = orig
        if not prod:
            json.dump(res, open(os.path.join(HERE, "data", f"fm_o2_mps_N{N}_chi{chi}{tag}.json"), "w"), indent=1, default=float)
        return res

    def main():
        if sys.argv[1] == "gen":
            make_fm_o3_mps_analyze(); print("fm_o3_mps_analyze.py written")
        elif sys.argv[1] == "o2":
            N, chi = int(sys.argv[2]), int(sys.argv[3]); chi_b = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "--prod" else chi
            o2(N, chi, chi_b, prod="--prod" in sys.argv)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o2_tables():
    """Markdown tables for RESULTS.md from the stored o2drec_N*_<chans>.npz files.
usage: python -B o2_tables.py --N 8 9 10 [11] --prod even --check all

[research file: eb_drec/examples/o2_wf/o2_tables.py]
    """
    import argparse, os
    import numpy as np
    A = globals()['o2_analyze']()   # was: import o2_analyze as A


    def fmt(x, d=3):
        return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


    def run(N, ch, floor=1e-14):
        B = A.load(N, ch, floor)
        R = {"H": A.analyse_H(B), "n": [len(B[f"L_Q{Q}"]) for Q in (0, 1, 2)]}
        for s, (caps, conds) in A.schemes(N).items():
            for vac in ("rec", "in"):
                R[f"{s}_{vac}"] = A.analyse(B, caps, conds, vac)
        return R


    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--N", nargs="+", type=int); ap.add_argument("--prod", default="even")
        ap.add_argument("--check", default="all")
        a = ap.parse_args()
        here = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o2_wf/o2_tables.py')))
        have = lambda N, ch: os.path.exists(os.path.join(here, "data", f"o2drec_N{N}_{ch}.npz"))
        Ns = [N for N in a.N if have(N, a.prod)]
        R = {N: run(N, a.prod) for N in Ns}
        # ---------------- spectrum
        print("### Spectrum (T-calibrated), production trial space\n")
        print("| level | (L,Q,C) | CFT | " + " | ".join(f"H {N} | C {N} | G {N}" for N in Ns) + " |")
        print("|---|---|---|" + "---|" * (3 * len(Ns)))
        for (name, blk, k, ref) in A.LEVELS:
            if name == "0- singlet":
                continue
            row = []
            for N in Ns:
                row += [R[N]["H"]["spec"].get(name), R[N]["C_rec"]["spec"].get(name), R[N]["G_rec"]["spec"].get(name)]
            print(f"| {name} | {blk} | {fmt(ref)} | " + " | ".join(fmt(x) for x in row) + " |")
        print("\nFidelities |<H|rec>|^2 (C / G):\n")
        print("| level | " + " | ".join(f"N={N}" for N in Ns) + " |")
        print("|---|" + "---|" * len(Ns))
        for (name, blk, k, ref) in A.LEVELS:
            if name == "0- singlet":
                continue
            print(f"| {name} | " + " | ".join(f"{R[N]['C_rec']['fid_lev'].get(name, np.nan):.4f} / "
                                              f"{R[N]['G_rec']['fid_lev'].get(name, np.nan):.4f}" for N in Ns) + " |")
        print("\nRaw D_rec Delta_T (no calibration; 3 if the normalisation sum w V = 1 holds) and sum|w|:\n")
        print("| | " + " | ".join(f"N={N}" for N in Ns) + " |")
        print("|---|" + "---|" * len(Ns))
        for s in ("C", "G"):
            print(f"| raw Delta_T ({s}) | " + " | ".join(fmt(R[N][f"{s}_rec"]["raw_T"]) for N in Ns) + " |")
            print(f"| sum abs(w) ({s}) | " + " | ".join(fmt(R[N][f"{s}_rec"]["sum|w|"], 1) for N in Ns) + " |")
        # ---------------- OPE
        print("\n### OPE ratios (magnitudes), production trial space, reconstructed vacuum\n")
        keys = [k for k in A.REF_OPE]
        print("| ratio | bootstrap | " + " | ".join(f"H {N} | C {N} | G {N}" for N in Ns) + " |")
        print("|---|---|" + "---|" * (3 * len(Ns)))
        for k in keys:
            row = []
            for N in Ns:
                row += [R[N]["H"]["ope"][k], R[N]["C_rec"]["ope"][k], R[N]["G_rec"]["ope"][k]]
            print(f"| {k} | {fmt(A.REF_OPE[k], 4)} | " + " | ".join(fmt(x, 4) for x in row) + " |")
        print("\nInput |0> as vacuum (other (0,0,+) states reconstructed orthogonal to it):\n")
        print("| ratio | " + " | ".join(f"C {N} | G {N}" for N in Ns) + " |")
        print("|---|" + "---|" * (2 * len(Ns)))
        for k in keys:
            row = []
            for N in Ns:
                row += [R[N]["C_in"]["ope"][k], R[N]["G_in"]["ope"][k]]
            print(f"| {k} | " + " | ".join(fmt(x, 4) for x in row) + " |")
        print("\nRelative deviation from H, 100 (rec - H)/H, reconstructed vacuum (C / G):\n")
        print("| ratio | " + " | ".join(f"N={N}" for N in Ns) + " |")
        print("|---|" + "---|" * len(Ns))
        for k in keys:
            cells = []
            for N in Ns:
                h = R[N]["H"]["ope"][k]
                cells.append(f"{100*(R[N]['C_rec']['ope'][k]-h)/h:+.1f} / {100*(R[N]['G_rec']['ope'][k]-h)/h:+.1f}")
            print(f"| {k} | " + " | ".join(cells) + " |")
        print("\nState fidelities used by the OPE (C / G):\n")
        print("| state | " + " | ".join(f"N={N}" for N in Ns) + " |")
        print("|---|" + "---|" * len(Ns))
        for n in A.NAMES:
            print(f"| {n} | " + " | ".join(f"{R[N]['C_rec']['fid'][n]:.4f} / {R[N]['G_rec']['fid'][n]:.4f}" for N in Ns) + " |")
        print("\nCapture of H states by the trial space, sum_i |<i|alpha_H>|^2:\n")
        print("| state | " + " | ".join(f"N={N}" for N in Ns) + " |")
        print("|---|" + "---|" * len(Ns))
        for n in A.NAMES:
            print(f"| {n} | " + " | ".join(f"{R[N]['H']['capture'][n]:.5f}" for N in Ns) + " |")
        # ---------------- checks: floor, trial space
        print("\n### Checks\n")
        sel = ["f_pps", "f_ppt", "f_ppJ", "f_ppT", "f_sss"]
        print("Floor p_min (scheme C / G, rec vacuum):\n")
        print("| N | p_min | " + " | ".join(sel) + " | Delta_phi | Delta_t | Delta_s |")
        print("|---|---|" + "---|" * (len(sel) + 3))
        for N in Ns:
            for f in (1e-12, 1e-14, 1e-16):
                B = A.load(N, a.prod, f)
                rc = {s: A.analyse(B, *A.schemes(N)[s]) for s in ("C", "G")}
                print(f"| {N} | {f:g} | " + " | ".join(f"{rc['C']['ope'][k]:.4f} / {rc['G']['ope'][k]:.4f}" for k in sel)
                      + " | " + " | ".join(f"{rc['C']['spec'][x]:.3f} / {rc['G']['spec'][x]:.3f}" for x in ("phi", "t", "s")) + " |")
        print(f"\nTrial space: production '{a.prod}' vs '{a.check}' (scheme C / G, rec vacuum):\n")
        print("| N | space | size (Q=0,1,2) | " + " | ".join(sel) + " | Delta_phi | Delta_t |")
        print("|---|---|---|" + "---|" * (len(sel) + 2))
        for N in Ns:
            for ch in (a.prod, a.check):
                if not have(N, ch):
                    continue
                RR = R[N] if ch == a.prod else run(N, ch)
                print(f"| {N} | {ch} | {RR['n']} | " + " | ".join(f"{RR['C_rec']['ope'][k]:.4f} / {RR['G_rec']['ope'][k]:.4f}" for k in sel)
                      + " | " + " | ".join(f"{RR['C_rec']['spec'][x]:.3f} / {RR['G_rec']['spec'][x]:.3f}" for x in ("phi", "t")) + " |")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def o2_results():
    """Compact markdown tables for RESULTS.md: one column per N, cells 'H / C / G'.
usage: python -B o2_results.py 6 7 8 9 10 [11]   -> data/results_tables.md

[research file: eb_drec/examples/o2_wf/o2_results.py]
    """
    import sys, os, json
    import numpy as np
    A = globals()['o2_analyze']()   # was: import o2_analyze as A

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o2_wf/o2_results.py')))

    def main():
        Ns = [int(x) for x in sys.argv[1:]]
        PROD, CHECK = "even", "all"


        def have(N, ch):
            return os.path.exists(os.path.join(HERE, "data", f"o2drec_N{N}_{ch}.npz"))


        def run(N, ch, floor=1e-14):
            B = A.load(N, ch, floor)
            R = {"H": A.analyse_H(B), "n": [len(B[f"L_Q{Q}"]) for Q in (0, 1, 2)], "hc": float(B["h_c"]),
                 "dim": None}
            for s, (caps, conds) in A.schemes(N).items():
                for vac in ("rec", "in"):
                    R[f"{s}_{vac}"] = A.analyse(B, caps, conds, vac)
                R[f"caps_{s}"] = caps
            return R


        Ns = [N for N in Ns if have(N, PROD)]
        R = {N: run(N, PROD) for N in Ns}
        out = []
        p = out.append
        hdr = lambda first: p("| " + " | ".join(first + [f"N={N}" for N in Ns]) + " |") or \
            p("|" + "---|" * (len(first) + len(Ns)))
        f3 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
        f4 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"

        p("## Sizes and weights\n")
        hdr(["", ""])
        p("| h_c | | " + " | ".join(f"{R[N]['hc']:.6f}" for N in Ns) + " |")
        p("| caps (l) | | " + " | ".join(str(tuple(R[N]['caps_C'])) for N in Ns) + " |")
        p("| trial space (Q=0,1,2) | | " + " | ".join(str(tuple(R[N]['n'])) for N in Ns) + " |")
        for s in ("C", "G"):
            p(f"| weights w ({s}) | | " + " | ".join("(" + ", ".join(f"{w:+.2f}" for w in R[N][f'{s}_rec']['w']) + ")" for N in Ns) + " |")
            p(f"| sum abs(w) ({s}) | | " + " | ".join(f"{R[N][f'{s}_rec']['sum|w|']:.1f}" for N in Ns) + " |")
            p(f"| raw Delta_T ({s}) | 3 | " + " | ".join(f3(R[N][f'{s}_rec']['raw_T']) for N in Ns) + " |")

        p("\n## Spectrum, T-calibrated; cells H / D_rec(C) / D_rec(G)\n")
        hdr(["level (L,Q,C)", "CFT"])
        for (name, blk, k, ref) in A.LEVELS:
            if name == "0- singlet":
                continue
            cells = [f"{f3(R[N]['H']['spec'].get(name))} / {f3(R[N]['C_rec']['spec'].get(name))} / {f3(R[N]['G_rec']['spec'].get(name))}"
                     for N in Ns]
            p(f"| {name} {blk} | {f3(ref)} | " + " | ".join(cells) + " |")

        p("\n## Spectrum fidelities |<alpha_H|alpha_rec>|^2; cells C / G\n")
        hdr(["level", ""])
        for (name, blk, k, ref) in A.LEVELS:
            if name == "0- singlet":
                continue
            p(f"| {name} | | " + " | ".join(f"{f4(R[N]['C_rec']['fid_lev'].get(name))} / {f4(R[N]['G_rec']['fid_lev'].get(name))}"
                                             for N in Ns) + " |")
        p("| (T, d2 s) pair, both singular values | | " + " | ".join(
            "/".join(f"{x:.3f}" for x in R[N]['C_rec']['pair']['T,d2s']) + " ; " +
            "/".join(f"{x:.3f}" for x in R[N]['G_rec']['pair']['T,d2s']) for N in Ns) + " |")
        p("| (s, s') pair, both singular values | | " + " | ".join(
            "/".join(f"{x:.3f}" for x in R[N]['C_rec']['pair']["s,s'"]) + " ; " +
            "/".join(f"{x:.3f}" for x in R[N]['G_rec']['pair']["s,s'"]) for N in Ns) + " |")

        p("\n## OPE ratios (magnitudes), reconstructed vacuum; cells H / D_rec(C) / D_rec(G)\n")
        hdr(["ratio", "bootstrap"])
        for k, ref in A.REF_OPE.items():
            p(f"| {k} | {f4(ref)} | " + " | ".join(
                f"{f4(R[N]['H']['ope'][k])} / {f4(R[N]['C_rec']['ope'][k])} / {f4(R[N]['G_rec']['ope'][k])}" for N in Ns) + " |")

        p("\n## OPE deviation from H at the same N, 100 (rec - H)/H; cells C / G\n")
        hdr(["ratio", ""])
        for k in A.REF_OPE:
            cells = []
            for N in Ns:
                h = R[N]["H"]["ope"][k]
                cells.append(f"{100*(R[N]['C_rec']['ope'][k]-h)/h:+.1f} / {100*(R[N]['G_rec']['ope'][k]-h)/h:+.1f}")
            p(f"| {k} | | " + " | ".join(cells) + " |")

        p("\n## OPE ratios with the input |0> as vacuum; cells C / G\n")
        hdr(["ratio", "bootstrap"])
        for k, ref in A.REF_OPE.items():
            p(f"| {k} | {f4(ref)} | " + " | ".join(f"{f4(R[N]['C_in']['ope'][k])} / {f4(R[N]['G_in']['ope'][k])}" for N in Ns) + " |")

        p("\n## Fidelities of the OPE states; cells C / G (reconstructed vacuum)\n")
        hdr(["state", ""])
        for n in A.NAMES:
            p(f"| {n} | | " + " | ".join(f"{f4(R[N]['C_rec']['fid'][n])} / {f4(R[N]['G_rec']['fid'][n])}" for N in Ns) + " |")
        p("\nCapture of the H states by the trial space, sum_i |<i|alpha_H>|^2:\n")
        hdr(["state", ""])
        for n in A.NAMES:
            p(f"| {n} | | " + " | ".join(f"{R[N]['H']['capture'][n]:.5f}" for N in Ns) + " |")

        sel = ["f_pps", "f_ppt", "f_ppJ", "f_ppT", "f_sss"]
        p("\n## Floor dependence; cells C / G\n")
        p("| N | p_min | " + " | ".join(sel) + " | Delta_phi | Delta_t | Delta_s |")
        p("|" + "---|" * (len(sel) + 5))
        for N in Ns:
            for fl in (1e-12, 1e-14, 1e-16):
                B = A.load(N, PROD, fl)
                rc = {s: A.analyse(B, *A.schemes(N)[s]) for s in ("C", "G")}
                p(f"| {N} | {fl:g} | " + " | ".join(f"{rc['C']['ope'][k]:.4f} / {rc['G']['ope'][k]:.4f}" for k in sel)
                  + " | " + " | ".join(f"{rc['C']['spec'][x]:.3f} / {rc['G']['spec'][x]:.3f}" for x in ("phi", "t", "s")) + " |")

        p(f"\n## Trial space: restricted ('{PROD}') vs all nine bilinears ('{CHECK}'); cells C / G\n")
        p("| N | space | size (Q=0,1,2) | " + " | ".join(sel) + " | Delta_phi | Delta_t | Delta_J |")
        p("|" + "---|" * (len(sel) + 6))
        for N in Ns:
            for ch in (PROD, CHECK):
                if not have(N, ch):
                    continue
                RR = R[N] if ch == PROD else run(N, ch)
                p(f"| {N} | {ch} | {tuple(RR['n'])} | " + " | ".join(f"{RR['C_rec']['ope'][k]:.4f} / {RR['G_rec']['ope'][k]:.4f}" for k in sel)
                  + " | " + " | ".join(f"{RR['C_rec']['spec'][x]:.3f} / {RR['G_rec']['spec'][x]:.3f}" for x in ("phi", "t", "J")) + " |")

        p("\n## J-calibrated spectrum (Delta_J = 2); cells H / C / G\n")
        hdr(["level", "CFT"])
        for name, ref in (("phi", A.DPHI), ("t", A.DT), ("s", A.DS), ("T", 3.0)):
            cells = []
            for N in Ns:
                h = R[N]["H"]["spec"]; hj = {k: v * 2 / h["J"] for k, v in h.items()}
                cells.append(f"{f3(hj[name])} / {f3(R[N]['C_rec']['spec_J'][name])} / {f3(R[N]['G_rec']['spec_J'][name])}")
            p(f"| {name} | {f3(ref)} | " + " | ".join(cells) + " |")

        txt = "\n".join(out)
        open(os.path.join(HERE, "data", "results_tables.md"), "w").write(txt + "\n")
        print(txt)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o2_dmrg_tables():
    """Markdown tables for the 'DMRG sizes' section of RESULTS.md: H against D_rec (C, G) at one Schmidt floor, from ED files
(o2drec_N{N}_even.npz) and DMRG files (o2drec_N{N}_mps{chi}.npz, mps_on.py), restricted to the Hamiltonian states that
the DMRG side computes (0, s, phi, d phi, t, J, T). Cells H / D_rec(C) / D_rec(G).
usage: python -B o2_dmrg_tables.py --N 8 9 10 11 12 --mps 12:2500 [--floor 1e-10]

[research file: eb_drec/examples/o2_wf/o2_dmrg_tables.py]
    """
    import argparse
    import numpy as np
    A = globals()['o2_analyze']()   # was: import o2_analyze as A
    M = globals()['o2_mps_analyze']()   # was: import o2_mps_analyze as M

    LEV = [("phi", A.DPHI), ("t", A.DT), ("s", A.DS), ("d phi", A.DPHI + 1), ("J", 2.0), ("T", 3.0)]
    OPE = ["f_pps", "f_ppt", "f_ppJ", "f_ppT"]


    def fmt(x, d=3):
        return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--N", nargs="+", type=int); ap.add_argument("--mps", nargs="*", default=[])
        ap.add_argument("--floor", type=float, default=1e-10)
        a = ap.parse_args()
        mps = dict(s.split(":") for s in a.mps)
        R, src = {}, {}
        for N in a.N:
            fn = f"o2drec_N{N}_mps{mps[str(N)]}.npz" if str(N) in mps else f"o2drec_N{N}_even.npz"
            src[N] = f"DMRG chi {mps[str(N)]}" if str(N) in mps else "ED"
            R[N] = M.full(M.loadf(fn, a.floor))
        hdr = lambda: "| " + " | ".join(f"N={N}" for N in a.N) + " |"
        cell = lambda xs, d: " / ".join(fmt(x, d) for x in xs)
        print(f"Sources (floor p_min = {a.floor:g}): " + ", ".join(f"N={N} {src[N]}" for N in a.N) + "\n")
        for cal, key, skip in (("T", "spec", "T"), ("J", "spec_J", "J")):
            print(f"### Spectrum, {cal}-calibrated (Delta_{cal} = {3 if cal == 'T' else 2})\n")
            print("| level | CFT " + hdr()); print("|---|---|" + "---|" * len(a.N))
            for nm, ref in LEV:
                if nm == skip:
                    continue
                row = [cell([R[N][s][key].get(nm) for s in ("H", "C_rec", "G_rec")], 3) for N in a.N]
                print(f"| {nm} | {fmt(ref)} | " + " | ".join(row) + " |")
            print()
        print("### Fidelities |<H|rec>|^2 (C / G)\n")
        print("| level | " + " | ".join(f"N={N}" for N in a.N) + " |"); print("|---|" + "---|" * len(a.N))
        for nm in ["0"] + [l for l, _ in LEV]:
            print(f"| {nm} | " + " | ".join(f"{R[N]['C_rec']['fid'].get(nm, np.nan):.4f} / "
                                            f"{R[N]['G_rec']['fid'].get(nm, np.nan):.4f}" for N in a.N) + " |")
        print("\n### OPE ratios (magnitudes, reconstructed vacuum)\n")
        print("| ratio | bootstrap " + hdr()); print("|---|---|" + "---|" * len(a.N))
        for k in OPE:
            row = [cell([R[N][s]["ope"].get(k) for s in ("H", "C_rec", "G_rec")], 4) for N in a.N]
            print(f"| {k} | {fmt(A.REF_OPE[k], 4)} | " + " | ".join(row) + " |")
        print("\nRelative deviation from H, 100 (rec - H)/H (C / G):\n")
        print("| quantity | " + " | ".join(f"N={N}" for N in a.N) + " |"); print("|---|" + "---|" * len(a.N))
        for k in OPE:
            cells = []
            for N in a.N:
                h = R[N]["H"]["ope"].get(k)
                cells.append(" / ".join(f"{100 * (R[N][s]['ope'][k] - h) / h:+.1f}" for s in ("C_rec", "G_rec")))
            print(f"| {k} | " + " | ".join(cells) + " |")
        for nm, _ in LEV:
            if nm == "T":
                continue
            cells = []
            for N in a.N:
                h = R[N]["H"]["spec"][nm]
                cells.append(" / ".join(f"{100 * (R[N][s]['spec'][nm] - h) / h:+.1f}" for s in ("C_rec", "G_rec")))
            print(f"| Delta_{nm} (T-cal) | " + " | ".join(cells) + " |")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


STEPS = {'mps_on': dmrg.mps_on,
         'fm_on_mps': dmrg.fm_on_mps,
         'test_o2lib': test_o2lib,
         'o2_tune': o2_tune,
         'o2_drec': o2_drec,
         'o2_analyze': o2_analyze,
         'o2_tproj': o2_tproj,
         'fm_o2': fm_o2,
         'fm_o2_desc': fm_o2_desc,
         'o2_mps_analyze': o2_mps_analyze,
         'fm_on_mps_analyse': fm_on_mps_analyse,
         'o2_tables': o2_tables,
         'o2_results': o2_results,
         'o2_dmrg_tables': o2_dmrg_tables}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
