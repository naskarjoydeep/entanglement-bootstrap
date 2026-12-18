"""The 3d three-state Potts transition: the test case where the method meets a weakly first-order
(pseudo-critical) point.

pengine is the three-flavour fuzzy-sphere model of arXiv:2501.14320 in the Z_3 Fourier basis (charge q, charge
conjugation C), at its (V0, V1, h) = (., 0.2, 0.18) point; pspec gives the low-lying spectrum. pdrec builds the cap
modular Hamiltonians, the trial space and schemes C, G (environment switches: EB_Q = 3 Potts or 2 Ising validation,
EB_FLOOR the floor p_min, EB_TAG a file tag, EB_SAVE = 1 also saves the ED vectors that offline, trunc_test,
es_counts_potts and fm_potts need). offline redoes the floors from saved vectors, fm_potts adds scheme F.
Controls: control_E (two Ising models, read from ising.json), control_o2 (the O(2) CFT, needs o2.py's o2_drec N all
npz), control_line (along the transition line, V1 = 0.1, 0.3 runs), capscan; baseline compares Potts with Ising on
the same estimator. DMRG: potts_plugin (TeNPy model), test_plugin (gate against ED), potts_mps (mps_on with the Potts
SPEC; also the plug-in fm_on_mps uses), potts_mps_analyze, potts_mps_reassemble, fm_potts_mps_analyse.
make_tables writes tables.md.

Steps take the research scripts' arguments, e.g. pdrec N [V1] ..., EB_SAVE=1 pdrec N, offline N [floors],
fm_potts N, potts_mps N chi [--labels|chi_b], potts_mps_analyze N chi [floor], fm_on_mps potts N chi,
fm_potts_mps_analyse N chi. Quantum environment. The saved ED vectors (state_N*.npz, up to 2.3 GB) and the MPS
pickles are not stored; the DMRG reconstruction files pdrec_N*_mps*.npz are.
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
def pengine():
    """Q-colour fuzzy-sphere engine for the S_Q Potts model (Q = 2 check, Q = 3 production).

Model (deligne/README.md normalisation; at Q = 2 it is the fs/ Ising H):
    H = sum V_{m1m2m3m4} sum_{a!=b} c+_{m1 a} c+_{m2 b} c_{m3 b} c_{m4 a}  -  h sum_m sum_{a!=b} c+_{m a} c_{m b}
in the colour basis c_a.  We work in the Z_Q Fourier basis phi_k, c_a = sum_k U_{ak} phi_k with
U_{ak} = w^{ak}/sqrt(Q), w = e^{2 pi i/Q}.  Then
  * phi_k has Z_Q charge k (c_a -> c_{a+1} gives phi_k -> w^k phi_k); charge of a Fock state = sum k n_k mod Q;
  * the field is diagonal: -h [(Q-1) n_0 - sum_{k>0} n_k];
  * the interaction tensor W_F[k1,k2,k3,k4] = delta_{k1k4} delta_{k2k3} - (1/Q)[k1+k2 = k3+k4 mod Q] is real;
  * charge conjugation C (colours a -> -a) is phi_k -> phi_{-k}, a bit swap 1 <-> 2 inside each orbital (Q = 3).
  * the Potts order parameter n_z = c+ diag(1, w, w^2) c is sum_k phi+_{k+1} phi_k (charge +1), and the
    transverse density n_x = c+ (S_x + S_x^+) c is diag(Q-1, -1, ...) in phi_k.
Modes are orbital-major, k = Q*a + t (a = m + s orbital, t = Fourier colour), so a cap of the top l orbitals is
the top Q*l bits.  States are int64 bitmasks created in ascending mode order (fs convention).

[research file: eb_drec/examples/potts3/pengine.py]
    """
    import os, sys
    import numpy as np
    import scipy.sparse as sp
    import numba as nb

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/pengine.py')))
    FS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    sys.path.insert(0, FS)
    _fs_pseudo = fuzzy; haldane_V = _fs_pseudo.haldane_V   # was: from fs.pseudo import haldane_V
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    _fs_fockfast = fuzzy; apply_ladder_vec, popcount, ONE = _fs_fockfast.apply_ladder_vec, _fs_fockfast.popcount, _fs_fockfast.ONE   # was: from fs.fockfast import apply_ladder_vec, popcount, ONE


    # ------------------------------------------------------------------------------------------ basis
    def enumerate_sector(norb, ne, M, q, Q):
        """Bitmasks over Q*norb modes with ne particles, sum_a a n_a = M, sum_t t n_t = q mod Q."""
        pats = []
        for bits in range(1 << Q):
            n = bin(bits).count("1")
            ch = sum(t for t in range(Q) if bits >> t & 1) % Q
            pats.append((bits, n, ch))
        cur = {(0, 0, 0): np.zeros(1, dtype=np.int64)}
        for a in range(norb):
            nxt = {}
            later = list(range(a + 1, norb))
            for (n, m, c), arr in cur.items():
                for bits, dn, dc in pats:
                    n2, m2, c2 = n + dn, m + a * dn, (c + dc) % Q
                    if n2 > ne:
                        continue
                    need = ne - n2
                    if need > Q * len(later):
                        continue
                    lo = hi = 0; left = need
                    for b in later:
                        t = min(Q, left); lo += t * b; left -= t
                        if left == 0:
                            break
                    left = need
                    for b in reversed(later):
                        t = min(Q, left); hi += t * b; left -= t
                        if left == 0:
                            break
                    if m2 + lo > M or m2 + hi < M:
                        continue
                    nxt.setdefault((n2, m2, c2), []).append(arr + np.int64(bits << (Q * a)))
            cur = {k: (v[0] if len(v) == 1 else np.concatenate(v)) for k, v in nxt.items()}
        out = cur.get((ne, M, q % Q), np.zeros(0, dtype=np.int64))
        out.sort()
        return out


    class PBasis:
        def __init__(self, N, M, q, Q=3, ne=None):
            self.N = self.norb = N; self.s = (N - 1) / 2; self.Q = Q; self.ne = N if ne is None else ne
            self.M = M; self.q = q % Q; self.nmode = Q * N
            self.states = enumerate_sector(N, self.ne, M, q, Q); self.dim = len(self.states)

        def mode(self, a, t):
            return self.Q * a + t

        def lookup(self, masks, valid=None):
            pos = np.searchsorted(self.states, masks)
            pc = np.clip(pos, 0, max(self.dim - 1, 0))
            found = (pos < self.dim) & (self.states[pc] == masks)
            if valid is not None:
                found &= valid
            return pc, found


    def M0(N, ne=None):
        ne = N if ne is None else ne
        s = (N - 1) / 2
        return int(round(s * ne))       # L_z = 0  <->  sum_a a n_a = s N_e


    # ------------------------------------------------------------------------------------------ flavour data
    def fourier(Q):
        w = np.exp(2j * np.pi / Q)
        return np.array([[w ** (a * k) for k in range(Q)] for a in range(Q)]) / np.sqrt(Q)


    def W_fourier(Q):
        U = fourier(Q)
        Wc = np.zeros((Q,) * 4)
        for a in range(Q):
            for b in range(Q):
                if a != b:
                    Wc[a, b, b, a] = 1.0
        W = np.einsum("ai,bj,ck,dl,abcd->ijkl", U.conj(), U.conj(), U, U, Wc)
        assert np.abs(W.imag).max() < 1e-12
        return np.where(np.abs(W.real) < 1e-13, 0.0, W.real)


    def flav(Q):
        """Real flavour matrices in the phi_k basis (A_{kk'} multiplies phi+_k phi_k')."""
        E = lambda i, j: np.eye(Q)[:, [i]] @ np.eye(Q)[[j], :]
        out = {"1": np.eye(Q), "x": np.diag([Q - 1.0] + [-1.0] * (Q - 1))}
        out["z"] = sum(E((k + 1) % Q, k) for k in range(Q))          # n_z, charge +1
        out["zb"] = out["z"].T.copy()                                 # n_z^+, charge -1
        for i in range(Q):
            for j in range(Q):
                out[f"E{i}{j}"] = E(i, j)
        return out


    def charge_of(A, Q):
        """Z_Q charge carried by the bilinear phi+ A phi (A must have a definite charge)."""
        qs = {(i - j) % Q for i in range(Q) for j in range(Q) if abs(A[i, j]) > 1e-14}
        assert len(qs) == 1, qs
        return qs.pop()


    # ------------------------------------------------------------------------------------------ numba H
    @nb.njit(cache=False)
    def _popc(x):
        c = 0
        while x:
            x &= x - 1
            c += 1
        return c


    @nb.njit(cache=False)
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


    @nb.njit(cache=False)
    def _build_csc(states, nmodes, start, K1, K2, K3, K4, VV, diag, percol, lower=False):
        """Copied from twist/twist.py: column i = image of states[i] under sum V c+_k1 c+_k2 c_k3 c_k4 (+ diag)."""
        n = len(states)
        indptr = np.zeros(n + 1, np.int64)
        cap = n * percol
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
            order = np.argsort(bufr[:nb_])
            last = -1
            for qq in range(nb_):
                r = bufr[order[qq]]
                v = bufv[order[qq]]
                if lower and r < i:
                    continue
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


    @nb.njit(cache=False)
    def _count_terms(states, nmodes, start, K1, K2):
        tot = 1 * len(states)
        occ = np.empty(nmodes, np.int64)
        for i in range(len(states)):
            st = states[i]; no = 0
            for k in range(nmodes):
                if (st >> k) & 1:
                    occ[no] = k; no += 1
            for a in range(no):
                for b in range(no):
                    if a == b:
                        continue
                    p = occ[a] * nmodes + occ[b]
                    s1 = st ^ (np.int64(1) << occ[a]) ^ (np.int64(1) << occ[b])
                    for t in range(start[p], start[p + 1]):
                        if (s1 >> K2[t]) & 1:
                            continue
                        if ((s1 | (np.int64(1) << K2[t])) >> K1[t]) & 1:
                            continue
                        tot += 1
        return tot


    def two_body_terms(N, Q, V0, V1, tol=1e-13):
        s = (N - 1) / 2
        V = haldane_V(s, (V0, V1)); W = W_fourier(Q)
        fl = [(k1, k2, k3, k4, W[k1, k2, k3, k4]) for k1 in range(Q) for k2 in range(Q) for k3 in range(Q)
              for k4 in range(Q) if abs(W[k1, k2, k3, k4]) > tol]
        terms = {}
        for a1 in range(N):
            for a2 in range(N):
                for a3 in range(N):
                    a4 = a1 + a2 - a3
                    if not (0 <= a4 < N):
                        continue
                    v = V[a1, a2, a3, a4]
                    if abs(v) < tol:
                        continue
                    for (k1, k2, k3, k4, wv) in fl:
                        key = (Q * a1 + k1, Q * a2 + k2, Q * a3 + k3, Q * a4 + k4)
                        if key[0] == key[1] or key[2] == key[3]:
                            continue
                        terms[key] = terms.get(key, 0.0) + v * wv
        return [(k[0], k[1], k[2], k[3], v) for k, v in terms.items() if abs(v) > tol]


    def build_H(basis, V0, V1, h, percol=None, lower=False):
        N, Q = basis.N, basis.Q
        two = two_body_terms(N, Q, V0, V1)
        nm = basis.nmode
        T = np.array([(t[2], t[3], t[0], t[1]) for t in two], dtype=np.int64)     # (k3, k4, k1, k2)
        Vv = np.array([t[4] for t in two])
        order = np.lexsort((T[:, 3], T[:, 2], T[:, 1], T[:, 0]))
        T, Vv = T[order], Vv[order]
        key = T[:, 0] * nm + T[:, 1]
        start = np.searchsorted(key, np.arange(nm * nm + 1)).astype(np.int64)
        st = basis.states
        mu = np.array([-h * (Q - 1.0) if t == 0 else h for a in range(N) for t in range(Q)])
        diag = np.zeros(basis.dim)
        for k in range(nm):
            diag += mu[k] * ((st >> np.int64(k)) & 1)
        if percol is None:                      # pre-size the buffer: mean Pauli-allowed term count (>= nnz/col)
            samp = st[:: max(1, basis.dim // 4000)]
            # each matrix element arises from >= 4 orderings (c+c+ and cc swaps): nnz/col <= count/4 (+1 diag);
            # measured true/(count/4) = 0.83 at N = 10.  The buffer grows by doubling if ever exceeded.
            percol = int(_count_terms(samp, nm, start, T[:, 2].copy(), T[:, 3].copy()) / len(samp) / 4 * 1.05) + 16
            if lower:
                percol = percol // 2 + 16
        indptr, rows, vals = _build_csc(st, nm, start, T[:, 2].copy(), T[:, 3].copy(), T[:, 0].copy(),
                                        T[:, 1].copy(), Vv, diag, percol, lower)
        H = sp.csc_matrix((vals, rows, indptr), shape=(basis.dim, basis.dim), copy=False)   # H is symmetric
        if lower:                                       # lower triangle incl. diagonal: H = Lw + Lw^T - diag
            return SymH(H, diag_of(H))
        return H


    def diag_of(M):
        return M.diagonal().copy()


    class SymH:
        """H stored as its lower triangle (CSC, with diagonal); matvec = Lw x + Lw^T x - d x."""
        def __init__(self, Lw, d):
            self.Lw, self.d = Lw, d; self.shape = Lw.shape; self.dtype = np.float64; self.nnz = 2 * Lw.nnz - len(d)

        def __matmul__(self, x):
            if x.ndim == 1:
                return self.Lw @ x + self.Lw.T @ x - self.d * x
            return self.Lw @ x + self.Lw.T @ x - self.d[:, None] * x

        def toarray(self):
            A = self.Lw.toarray(); return A + A.T - np.diag(self.d)


    # ------------------------------------------------------------------------------------------ one-body ops
    def build_bilinear(bf, bt, pairs):
        """sum coef c+_{a1 t1} c_{a2 t2} from sector bf to sector bt."""
        st = bf.states; col = np.arange(bf.dim, dtype=np.int32)
        R, C, Vv = [], [], []
        for (a1, t1, a2, t2, coef) in pairs:
            if coef == 0.0:
                continue
            new, sgn, alive = apply_ladder_vec(st, [("d", bf.mode(a1, t1)), ("c", bf.mode(a2, t2))])
            if not alive.any():
                continue
            idx, found = bt.lookup(new, alive)
            if not found.any():
                continue
            R.append(idx[found].astype(np.int32)); C.append(col[found]); Vv.append(coef * sgn[found].astype(float))
        if not R:
            return sp.csr_matrix((bt.dim, bf.dim))
        M = sp.coo_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(bt.dim, bf.dim)).tocsr()
        M.sum_duplicates()
        return M


    def density_mode(bf, bt, l, mm, A):
        """n^A_{l,mm} with the fs normalisation (opsfast.build_density_mode_fast)."""
        s, N, Q = bf.s, bf.N, bf.Q
        Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0)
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
                for t in range(Q):
                    for tp in range(Q):
                        if A[t, tp] != 0.0:
                            pairs.append((a1, t, a2, tp, c * A[t, tp]))
        return build_bilinear(bf, bt, pairs)


    def jplus(bf, bt):
        s = bf.s
        pairs = []
        for a in range(bf.N - 1):
            m = a - s
            amp = float(np.sqrt((s - m) * (s + m + 1)))
            for t in range(bf.Q):
                pairs.append((a + 1, t, a, t, amp))
        return build_bilinear(bf, bt, pairs)


    def jminus(bf, bt):
        s = bf.s
        pairs = []
        for a in range(1, bf.N):
            m = a - s
            amp = float(np.sqrt((s + m) * (s - m + 1)))
            for t in range(bf.Q):
                pairs.append((a - 1, t, a, t, amp))
        return build_bilinear(bf, bt, pairs)


    def cconj(bf, bt):
        """C: phi_k -> phi_{-k} (Q = 3: bits 1 <-> 2 in every orbital), sign (-1)^{# orbitals with both}."""
        assert bf.Q == 3
        st = bf.states
        m1 = np.int64(sum(1 << (3 * a + 1) for a in range(bf.N)))
        m2 = np.int64(sum(1 << (3 * a + 2) for a in range(bf.N)))
        b1 = st & m1; b2 = st & m2
        new = (st & ~(m1 | m2)) | (b1 << ONE) | (b2 >> ONE)
        both = popcount(b1 & (b2 >> ONE))
        sgn = (1 - 2 * (both & 1)).astype(float)
        idx, found = bt.lookup(new)
        assert found.all(), "C image left the sector"
        return sp.csr_matrix((sgn, (idx, np.arange(bf.dim))), shape=(bt.dim, bf.dim))


    def casimir_L(vecs, bM, bM1):
        """<J- J+> = l(l+1) for vectors in the L_z = 0 sector bM (bM1 = sector M+1)."""
        Jp = jplus(bM, bM1)
        return np.sum((Jp @ vecs) ** 2, axis=0)
    return namespace(locals(), globals())


@section
def pspec():
    """Low-lying Q=3 spectrum at L_z=0: sectors q=0 (C=+/-) and q=1, with l from J+ and C eigenvalues.

[research file: eb_drec/examples/potts3/pspec.py]
    """
    import time, numpy as np, scipy.sparse.linalg as sla
    P = globals()['pengine']()   # was: import pengine as P


    def lowest(H, k, v0=None):
        if H.shape[0] <= 3000:
            e, v = np.linalg.eigh(H.toarray()); return e[:k], v[:, :k]
        e, v = sla.eigsh(H, k=k, which="SA", tol=1e-12, v0=v0, ncv=max(2 * k + 1, 40))
        o = np.argsort(e); return e[o], v[:, o]


    def spectrum(N, V0, V1, h, nev=(20, 12), keepvec=False):
        """nev = (q=0 count, q=1 count).  Returns list of dict rows + bases/vectors."""
        M = P.M0(N); rows = []; out = {}
        for q, k in ((0, nev[0]), (1, nev[1])):
            b = P.PBasis(N, M, q); b1 = P.PBasis(N, M + 1, q)
            H = P.build_H(b, V0, V1, h); e, v = lowest(H, k)
            l2 = P.casimir_L(v, b, b1); ell = np.rint((-1 + np.sqrt(1 + 4 * l2)) / 2).astype(int)
            res = np.abs(l2 - ell * (ell + 1))
            if q == 0:
                C = P.cconj(b, b); cv = np.einsum("ij,ij->j", v, C @ v)
            else:
                cv = np.full(k, np.nan)
            for i in range(k):
                rows.append(dict(q=q, E=float(e[i]), l=int(ell[i]), lres=float(res[i]), C=float(cv[i])))
            if keepvec:
                out[q] = (b, H, e, v, ell, cv)
        return rows, out


    def label(rows):
        E0 = min(r["E"] for r in rows)
        T = min(r["E"] for r in rows if r["q"] == 0 and r["l"] == 2 and r["C"] > 0.5)
        for r in rows:
            r["D"] = 3 * (r["E"] - E0) / (T - E0)
        return rows


    def key_levels(rows):
        s = sorted(rows, key=lambda r: r["E"])
        sing = [r for r in s if r["q"] == 0 and r["C"] > 0.5]
        vec = [r for r in s if r["q"] == 1]
        out = {"sigma": [r["D"] for r in vec if r["l"] == 0][0], "sigma'": [r["D"] for r in vec if r["l"] == 0][1],
               "eps": [r["D"] for r in sing if r["l"] == 0][1], "eps'": [r["D"] for r in sing if r["l"] == 0][2],
               "dsigma": [r["D"] for r in vec if r["l"] == 1][0], "deps": [r["D"] for r in sing if r["l"] == 1][0]}
        return out

    def main():
        import sys
        N = int(sys.argv[1]); V1 = float(sys.argv[2]); hs = [float(x) for x in sys.argv[3:]]
        for h in hs:
            t = time.time(); rows = label(spectrum(N, 1.0, V1, h)[0])
            kl = key_levels(rows)
            print(f"N={N} V=(1,{V1}) h={h}: " + "  ".join(f"{k}={v:.4f}" for k, v in kl.items()) + f"  ({time.time()-t:.1f}s)", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def pdrec():
    """Entanglement-reconstructed dilatation operator for the 3-state Potts fuzzy sphere (ground state only).

Method as in eb_drec (gs_scale.py / ope_gs.py), generalised to three colours:
  * |0> = ED ground state in (L_z = 0, Z_3 charge q = 0); it is an S_3 singlet (C = +1).
  * Caps A_l = top l orbitals, all colours; rho_l is block diagonal in (n_A, m_A, q_A); K_l = -log rho_l with
    eigenvalues clipped at FLOOR (relative to tr rho).
  * Trial space B from |0> only: |0>, n^E_{L0}|0> for all nine E_{kk'} (phi basis), and CG-coupled
    sum_q <j1 q; j2 -q|L 0> n^a_{j1 q} n^b_{j2 -q}|0> with a, b in CH2 (default x, z, zb), j1, j2, L <= 2.
    Sectors (L, q, C): q in {0, 1} (q = 2 is the C image of q = 1); C = +-1 only for q = 0.
  * Rotation average over the 2L+1 components, M > 0 by J+, M < 0 by J- (there is no particle-hole parity
    at filling 1/3, so the M < 0 components are computed explicitly).
  * D_rec = sum_a w_a Kbar_{l_a}, three largest caps, conditions (V, dA, C) or (V, dA, G).
usage: python -B pdrec.py N [h=0.36] [V1=0.2] [nev0=20] [nev1=14] [ch2=x,z,zb]  -> data/drec_N{N}{tag}.npz/.json

[research file: eb_drec/examples/potts3/pdrec.py]
    """
    import os, sys, time, json
    import numpy as np
    import scipy.sparse.linalg as sla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/pdrec.py'))); sys.path.insert(0, HERE)
    P = globals()['pengine']()   # was: import pengine as P
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    FLOOR = float(os.environ.get("EB_FLOOR", "1e-14"))
    QC = int(os.environ.get("EB_Q", "3"))          # 3 = Potts (production); 2 = Ising validation
    FL = P.flav(QC)
    ONEB = [f"E{i}{j}" for i in range(QC) for j in range(QC)]
    S15 = np.sqrt(15 / 8)


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)


    # ------------------------------------------------------------------------------------------ caps
    def a_keys(lA):
        """Key (n_A, m_A, q_A) of every local cap bitmask (3 lA bits; local orbital j = bits 3j..3j+2)."""
        a = np.arange((1 << QC) ** lA, dtype=np.int64)
        n = P.popcount(a); m = np.zeros_like(a); q = np.zeros_like(a)
        for j in range(lA):
            for t in range(QC):
                b = (a >> np.int64(QC * j + t)) & P.ONE
                m += j * b; q += t * b
        return n * 1000000 + m * 10 + (q % QC)


    def block_index(states, N, lA, keys_a):
        shift = np.int64(QC * (N - lA))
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
        Kb, rho_w = {}, []
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            w, U = np.linalg.eigh(Psi @ Psi.T); rho_w.append(w); Kb[k] = (U, w)
        tr = sum(w.sum() for w in rho_w)
        out = {}
        for k, (U, w) in Kb.items():
            ww = np.clip(w / tr, floor, None)
            out[k] = (U * (-np.log(ww))) @ U.T
        allw = np.concatenate(rho_w) / tr
        S = float(-(allw[allw > 1e-300] * np.log(allw[allw > 1e-300])).sum())
        return out, S, np.sort(allw)[::-1]


    def gram_K(V, bidx, Kb, floor=None):
        floor = FLOOR if floor is None else floor
        n = V.shape[1]; G = np.zeros((n, n))
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            K = Kb[k] if k in Kb else -np.log(floor) * np.eye(dA)
            KV = (K @ Vb.reshape(dA, dB * n)).reshape(dA, dB, n)
            G += np.tensordot(Vb, KV, axes=([0, 1], [0, 1]))
        return G


    # ------------------------------------------------------------------------------------------ build
    class Secs(dict):
        def __init__(self, N):
            super().__init__(); self.N = N; self.M0 = P.M0(N)

        def __call__(self, m, q):
            key = (m, q % QC)
            if key not in self:
                self[key] = P.PBasis(self.N, self.M0 + m, q % QC, Q=QC)
            return self[key]


    def lowest(H, k):
        if H.shape[0] <= 3000:
            e, v = np.linalg.eigh(H.toarray()); return e[:k], v[:, :k]
        if isinstance(H, P.SymH):
            Hs_ = H
            H = sla.LinearOperator(Hs_.shape, matvec=lambda x: Hs_ @ x, dtype=float)
        e, v = sla.eigsh(H, k=k, which="SA", tol=1e-12, ncv=max(2 * k + 1, 40))
        o = np.argsort(e); return e[o], v[:, o]


    def ell_of(v, b, b1):
        l2 = P.casimir_L(v, b, b1); ell = np.rint((-1 + np.sqrt(1 + 4 * l2)) / 2).astype(int)
        return ell, np.abs(l2 - ell * (ell + 1))


    def build(N, h=0.36, V0=1.0, V1=0.2, nev=(20, 14), ch2=("x", "z", "zb"), log=print, caps=None):
        t0 = time.time(); S = Secs(N)
        # ---- H eigenstates (comparison only) and the ground state
        Hs = {}
        for q, k in ((0, nev[0]), (1, nev[1])):
            b = S(0, q); H = P.build_H(b, V0, V1, h, lower=(N >= 11))
            log(f"N={N} q={q}: dim {b.dim}, nnz {H.nnz}  H built ({time.time()-t0:.0f}s)")
            e, v = lowest(H, k); del H
            ell, res = ell_of(v, b, S(1, q))
            C = np.einsum("ij,ij->j", v, P.cconj(b, b) @ v) if (q == 0 and QC == 3) else np.ones(k) * (q == 0)
            Hs[q] = dict(E=e, v=v, l=ell, lres=res, C=np.rint(C).astype(int) if q == 0 else np.zeros(k, int), Craw=C)
            log(f"  eigsh {k} done ({time.time()-t0:.0f}s); l_res max {res.max():.1e}")
        psi0 = Hs[0]["v"][:, 0].copy()
        assert Hs[0]["l"][0] == 0 and Hs[0]["C"][0] == 1 and Hs[0]["E"][0] < Hs[1]["E"][0], "vacuum labels"
        Cm = {0: P.cconj(S(0, 0), S(0, 0)) if QC == 3 else None}
        # ---- trial space
        blocks = {}

        raw = {}                                  # (L, q) -> list of unit vectors; C split deferred (memory)

        def add(v, L, q):
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return
            raw.setdefault((L, q), []).append(v / nv)

        add(psi0, 0, 0)
        b0 = S(0, 0)
        for L in range(3):
            for a in ONEB:
                qa = P.charge_of(FL[a], QC)
                if qa in (0, 1):
                    add(P.density_mode(b0, S(0, qa), L, 0, FL[a]) @ psi0, L, qa)
        chans = [(a, l) for l in range(3) for a in ch2]
        inner = {}
        for (b, l2) in chans:
            qb = P.charge_of(FL[b], QC)
            for m in range(-l2, l2 + 1):
                inner[(b, l2, -m)] = P.density_mode(b0, S(-m, qb), l2, -m, FL[b]) @ psi0
        acc = {}
        for ia_, (a, l1) in enumerate(chans):
            qa = P.charge_of(FL[a], QC)
            for m in range(-l1, l1 + 1):
                ops = {}
                for (b, l2) in chans[ia_:]:
                    qb = P.charge_of(FL[b], QC); qt = (qa + qb) % QC
                    if abs(m) > l2 or qt == 2:
                        continue
                    for L in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) < 1e-14:
                            continue
                        if qb not in ops:
                            ops[qb] = P.density_mode(S(-m, qb), S(0, qt), l1, m, FL[a])
                        key = (a, l1, b, l2, L, qt)
                        acc[key] = acc.get(key, 0) + cg * (ops[qb] @ inner[(b, l2, -m)])
        del inner
        for key in list(acc):
            add(acc.pop(key), key[4], key[5])
        for (Lk, qk) in sorted(raw):
            X = np.array(raw.pop((Lk, qk))).T
            if qk == 0 and QC == 3:
                CX = Cm[0] @ X
                for cc_ in (1, -1):
                    U_ = (X + cc_ * CX) / 2; nr = np.linalg.norm(U_, axis=0); keep = nr > 1e-8   # columns of X are unit
                    if keep.any():
                        blocks[(Lk, 0, cc_)] = list((U_[:, keep] / nr[keep]).T)
                    del U_
                del CX
            else:
                blocks[(Lk, qk, 1 if qk == 0 else 0)] = list(X.T)
            del X
        Vs, Ls, qs, cs = [], [], [], []
        for key in sorted(blocks):
            X = np.array(blocks[key]).T
            w, U = np.linalg.eigh(X.T @ X); k = w > 1e-10 * w.max()
            Y = X @ (U[:, k] / np.sqrt(w[k]))
            ell2 = np.sum((P.jplus(S(0, key[1]), S(1, key[1])) @ Y) ** 2, axis=0)
            assert np.allclose(ell2, key[0] * (key[0] + 1), atol=1e-6), (key, ell2[:5])
            Vs.append(Y); Ls += [key[0]] * Y.shape[1]; qs += [key[1]] * Y.shape[1]; cs += [key[2]] * Y.shape[1]
            log(f"  block L={key[0]} q={key[1]} C={key[2]:+d}: {Y.shape[1]}")
        L, q, c = np.array(Ls), np.array(qs), np.array(cs)
        log(f"  trial space built ({time.time()-t0:.0f}s)")
        # ---- caps
        V = {qq: np.hstack([Vs[i] for i, key in enumerate(sorted(blocks)) if key[1] == qq]) for qq in (0, 1)}
        lab = {qq: (L[q == qq], c[q == qq]) for qq in (0, 1)}
        caps = list(range(1, N // 2 + 1)) if caps is None else caps
        kb, SA, spec = compute_kbar(S, N, psi0, V, lab, caps)
        log(f"  caps {caps}: Kbar done ({time.time()-t0:.0f}s)")
        return dict(N=N, h=h, V1=V1, S=S, Hs=Hs, psi0=psi0, V=V, lab=lab, kb=kb, caps=caps, SA=SA, spec=spec)


    def compute_kbar(S, N, psi0, V, lab, caps, floor=None):
        """Rotation-averaged cap modular Hamiltonians in the trial space: kb[(q, l)] (n_q x n_q, zero across L)."""
        b0 = S(0, 0); Kb, SA, spec = {}, {}, {}
        for lA in caps:
            Kb[lA], SA[lA], spec[lA] = cap_K_blocks(psi0, block_index(b0.states, N, lA, a_keys(lA)), floor)
        kb = {}
        for qq in (0, 1):
            V0q = V[qq]; Lq = lab[qq][0]; n = len(Lq); tot = {lA: np.zeros((n, n)) for lA in caps}
            for sgn, ladder in ((+1, P.jplus), (-1, P.jminus)):
                ix = np.arange(n); Vm = V0q
                for mabs in range(0, 3):
                    m = sgn * mabs
                    if mabs > 0:
                        keep = np.nonzero(Lq[ix] >= mabs)[0]; Ls_ = Lq[ix[keep]]
                        J = ladder(S(sgn * (mabs - 1), qq), S(m, qq))
                        Vm = (J @ Vm[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (mabs - 1) * mabs)[None, :]; ix = ix[keep]
                    elif sgn < 0:
                        continue                  # M = 0 counted once
                    for lA in caps:
                        G = gram_K(Vm, block_index(S(m, qq).states, N, lA, a_keys(lA)), Kb[lA], floor)
                        tot[lA][np.ix_(ix, ix)] += G
            same = (Lq[:, None] == Lq[None, :])
            for lA in caps:
                t = tot[lA] * same / (2 * Lq[:, None] + 1); kb[(qq, lA)] = (t + t.T) / 2
        return kb, SA, spec


    def rec_states(B, cc, cd, project_vac=False):
        """Eigenvalues, labels and full-space eigenvectors of D_rec per charge sector."""
        N = B["N"]; w = lam(cc, N, cd); out = {}; vac = None
        for qq in (0, 1):
            Lq, cq = B["lab"][qq]; D = sum(wi * B["kb"][(qq, x)] for x, wi in zip(cc, w)); Vq = B["V"][qq]
            n = len(Lq); ev = np.zeros(n); U = np.zeros((n, n))
            for key in sorted(set(zip(Lq.tolist(), cq.tolist()))):
                ii = np.nonzero((Lq == key[0]) & (cq == key[1]))[0]
                Dk = D[np.ix_(ii, ii)]
                if project_vac and qq == 0 and key == (0, 1):
                    a = Vq[:, ii].T @ B["psi0"]; a /= np.linalg.norm(a)
                    Pr = np.eye(len(ii)) - np.outer(a, a)
                    e, X = np.linalg.eigh(Pr @ Dk @ Pr + 1e6 * np.outer(a, a))
                    X[:, -1] = a; e[-1] = a @ Dk @ a           # input vacuum, flagged below
                    vac = int(ii[-1])
                else:
                    e, X = np.linalg.eigh(Dk)
                ev[ii] = e; U[np.ix_(ii, ii)] = X
            out[qq] = dict(E=ev, l=Lq, C=cq, vec=Vq @ U, vac=vac if qq == 0 else None)
        return out, w


    # ------------------------------------------------------------------------------------------ picks & OPE
    def pick(st, qq, l, c, k):
        E, L, C = st[qq]["E"], st[qq]["l"], st[qq]["C"]; vac = st[qq].get("vac")
        idx = [i for i in np.argsort(E) if L[i] == l and (qq == 1 or C[i] == c)]
        if vac is not None and (l, c) == (0, 1):
            idx = [vac] + [i for i in idx if i != vac]
        return idx[k] if k < len(idx) else None


    NAMES = {"0": (0, 0, 1, 0), "eps": (0, 0, 1, 1), "eps'": (0, 0, 1, 2), "deps": (0, 1, 1, 0), "T": (0, 2, 1, 0),
             "d2eps": (0, 2, 1, 1), "sigma": (1, 0, 0, 0), "sigma'": (1, 0, 0, 1), "sigma''": (1, 0, 0, 2),
             "dsigma": (1, 1, 0, 0), "d2sigma": (1, 2, 0, 0), "eps-": (0, 0, -1, 0), "v-": (0, 1, -1, 0)}


    def states_of(st):
        out = {}
        for nm, (qq, l, c, k) in NAMES.items():
            i = pick(st, qq, l, c, k)
            if i is not None:
                out[nm] = (qq, st[qq]["vec"][:, i], st[qq]["E"][i])
        return out


    PAIRS = {"z0_01": [("sigma", "0"), ("sigma", "eps"), ("sigma'", "eps"), ("sigma'", "eps'")],
             "x0_00": [("0", "0"), ("eps", "eps"), ("0", "eps"), ("eps'", "eps")],
             "x0_11": [("sigma", "sigma")], "z2_01": [("sigma", "T")], "x2_00": [("eps", "T")]}


    def op_build(B, name):
        S = B["S"]; sec = {"00": (S(0, 0), S(0, 0)), "01": (S(0, 0), S(0, 1)), "11": (S(0, 1), S(0, 1)), "12": (S(0, 1), S(0, 2))}
        if name == "C_12":
            return P.cconj(S(0, 1), S(0, 2))
        f, l, q = name[0], int(name[1]), name.split("_")[1]
        return P.density_mode(*sec[q], l, 0, FL[{"z": "z", "x": "x"}[f]])


    def ops_for(B):
        return {k: op_build(B, k) for k in list(PAIRS) + ["z0_12", "C_12"]}


    def matrix_elements(variants, getop):
        """variants: {name: states dict}; getop(name) -> sparse op (built once per name, then dropped)."""
        me = {}
        for name, prs in PAIRS.items():
            O = getop(name)
            for var, sts in variants.items():
                for a, b in prs:
                    if a in sts and b in sts:
                        me[(var, name, a, b)] = float(sts[a][1] @ (O @ sts[b][1]))
            del O
        Z = getop("z0_12"); Cc = getop("C_12")
        for var, sts in variants.items():
            me[(var, "sss")] = float((Cc @ sts["sigma"][1]) @ (Z @ sts["sigma"][1]))
        return me


    def ratios(me, var):
        g = lambda op, a, b: me[(var, op, a, b)]
        nz = g("z0_01", "sigma", "0"); x0e = g("x0_00", "0", "eps")
        out = {"f_ssE": g("z0_01", "sigma", "eps") / nz,
               "f_ssE[nx]": (g("x0_11", "sigma", "sigma") - g("x0_00", "0", "0")) / x0e,
               "f_EEE": (g("x0_00", "eps", "eps") - g("x0_00", "0", "0")) / x0e,
               "f_sss": me[(var, "sss")] / nz,
               "f_ssT": S15 * g("z2_01", "sigma", "T") / nz, "f_EET": S15 * g("x2_00", "eps", "T") / x0e}
        if (var, "z0_01", "sigma'", "eps") in me:
            out["f_s'sE"] = g("z0_01", "sigma'", "eps") / nz
        if (var, "x0_00", "eps'", "eps") in me:
            out["f_EEE'"] = g("x0_00", "eps'", "eps") / x0e
            if (var, "z0_01", "sigma'", "eps'") in me:
                out["f_s'sE'"] = g("z0_01", "sigma'", "eps'") / nz
        return {k: abs(x) for k, x in out.items()}


    def ope(sts, ops):
        return ratios(matrix_elements({"v": sts}, lambda k: ops[k]), "v")


    def H_states(B):
        st = {}
        for qq in (0, 1):
            h = B["Hs"][qq]; st[qq] = dict(E=h["E"], l=h["l"], C=h["C"], vec=h["v"])
        return st


    def dims(sts):
        E0 = sts["0"][2]; T = sts["T"][2]
        return {k: 3 * (x[2] - E0) / (T - E0) for k, x in sts.items()}


    def combos_for(N):
        h = N // 2
        return {"C": ((h - 2, h - 1, h), ("V", "dA", "C")), "G": ((h - 2, h - 1, h), ("V", "dA", "G"))}


    def analyse(B):
        stH = states_of(H_states(B))
        res = {"N": B["N"], "h": B["h"], "V1": B["V1"], "trial": {str(qq): int(B["V"][qq].shape[1]) for qq in (0, 1)},
               "floor": FLOOR, "SA": {str(k): v for k, v in B["SA"].items()}}
        res["capture"] = {k: float(np.sum((B["V"][x[0]].T @ x[1]) ** 2)) for k, x in stH.items()}
        variants = {"H": stH}; meta = {}
        for nm, (cc, cd) in combos_for(B["N"]).items():
            for pv in (False, True):
                st, w = rec_states(B, cc, cd, project_vac=pv); key = nm + ("_vac" if pv else "")
                sr = states_of(st); del st; variants[key] = sr
                meta[key] = dict(caps=list(cc), w=w.tolist(), sumabs=float(np.abs(w).sum()), dims=dims(sr),
                                 fid={k: float((sr[k][1] @ stH[k][1]) ** 2) for k in sr if k in stH and sr[k][0] == stH[k][0]})
        me = matrix_elements(variants, lambda k: op_build(B, k))
        res["H"] = dict(dims=dims(stH), ope=ratios(me, "H"))
        for key, m in meta.items():
            res[key] = dict(m, ope=ratios(me, key))
        return res


    def main():
        a = sys.argv[1:]
        N = int(a[0]); h = float(a[1]) if len(a) > 1 else 0.36; V1 = float(a[2]) if len(a) > 2 else 0.2
        nev = (int(a[3]) if len(a) > 3 else 20, int(a[4]) if len(a) > 4 else 14)
        ch2 = tuple(a[5].split(",")) if len(a) > 5 else ("x", "z", "zb")
        tag = os.environ.get("EB_TAG", "") + ("" if FLOOR == 1e-14 else f"_f{FLOOR:g}") + ("" if ch2 == ("x", "z", "zb") else "_" + "".join(ch2))
        log = lambda m: print(m, flush=True); t0 = time.time()
        B = build(N, h, 1.0, V1, nev, ch2, log)
        res = analyse(B)
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        path = os.path.join(HERE, "data", f"drec_N{N}{tag}.json"); json.dump(res, open(path, "w"), indent=1)
        np.savez(os.path.join(HERE, "data", f"kbar_N{N}{tag}.npz"), **{f"kb_q{k[0]}_l{k[1]}": v for k, v in B["kb"].items()},
                 L0=B["lab"][0][0], C0=B["lab"][0][1], L1=B["lab"][1][0])
        for key in ["H", "C", "G", "C_vac", "G_vac"]:
            d = res[key]["dims"]; o = res[key]["ope"]
            log(f"{key:6s} " + " ".join(f"{k}={d[k]:.4f}" for k in ("sigma", "dsigma", "d2sigma", "sigma'", "eps", "deps", "eps'", "T") if k in d))
            log(f"{'':6s} " + " ".join(f"{k}={v:.4f}" for k, v in o.items()))
            if key != "H":
                log(f"{'':6s} sum|w|={res[key]['sumabs']:.2f} fid " + " ".join(f"{k}={v:.4f}" for k, v in res[key]["fid"].items()))
        log(f"capture " + " ".join(f"{k}={v:.4f}" for k, v in res["capture"].items()))
        if os.environ.get("EB_SAVE", "0") == "1":        # vectors for offline floor / projection analyses
            sv = dict(psi0=B["psi0"], V0=B["V"][0], V1=B["V"][1], L0=B["lab"][0][0], C0=B["lab"][0][1], L1=B["lab"][1][0])
            for qq in (0, 1):
                for k in ("E", "v", "l", "C", "lres"):
                    sv[f"H{qq}_{k}"] = B["Hs"][qq][k]
            np.save if False else np.savez(os.path.join(HERE, "data", f"state_N{N}{tag}.npz"), **sv)
        import resource
        log(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GB")
        log(f"done {time.time()-t0:.0f}s -> {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def offline():
    """Offline analyses from data/state_N{N}.npz (no H build): floor dependence, and the stress tensor projected
against the hemisphere-generator descendant of d eps (as ope_desc.py, generalised: M = -1 by J-).

Generator: Lambda = k = 1 (rank-one, q = 0) part of the hemisphere K_{N/2}; |d_rec> = P_{L=2, C=+} Lambda |d eps_rec>,
|T_proj> = lowest D_rec state in the (L=2, q=0, C=+) sector orthogonal to |d_rec>.  H eigenstates enter only the
diagnostics F_T = |<T_H|T>|^2, w_d2e = |<d^2 eps_H|T>|^2, F_d = |<d^2 eps_H|d_rec>|^2.
usage: python -B offline.py N [floors=1e-12,1e-14,1e-16]   -> data/offline_N{N}.json

[research file: eb_drec/examples/potts3/offline.py]
    """
    import os, sys, json, time
    import numpy as np
    from sympy.physics.quantum.cg import CG
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/offline.py'))); sys.path.insert(0, HERE)
    R = globals()['pdrec']()   # was: import pdrec as R
    P = globals()['pengine']()   # was: import pengine as P
    cg = lambda j1, m1, j2, m2, J, Mm: float(CG(j1, m1, j2, m2, J, Mm).doit())


    def load(N, tag=""):
        d = np.load(os.path.join(HERE, "data", f"state_N{N}{tag}.npz"))
        S = R.Secs(N)
        Hs = {qq: dict(E=d[f"H{qq}_E"], v=d[f"H{qq}_v"], l=d[f"H{qq}_l"], C=d[f"H{qq}_C"]) for qq in (0, 1)}
        V = {0: d["V0"], 1: d["V1"]}; lab = {0: (d["L0"], d["C0"]), 1: (d["L1"], np.zeros(len(d["L1"]), int))}
        return dict(N=N, h=0.36, V1=0.2, S=S, Hs=Hs, psi0=d["psi0"], V=V, lab=lab)


    def with_floor(B, floor):
        caps = list(range(1, B["N"] // 2 + 1))
        kb, SA, spec = R.compute_kbar(B["S"], B["N"], B["psi0"], B["V"], B["lab"], caps, floor)
        return dict(B, kb=kb, caps=caps, SA=SA, spec=spec)


    def dipole(B, cap, floor=None):
        """Rank-one q=0 matrix of K_cap between q=0 trial vectors (entries with |L_i - L_j| = 1)."""
        S, N = B["S"], B["N"]; V = B["V"][0]; L = B["lab"][0][0]; n = len(L)
        Kb = R.cap_K_blocks(B["psi0"], R.block_index(S(0, 0).states, N, cap, R.a_keys(cap)), floor)[0]
        gk = lambda Vm, m: R.gram_K(Vm, R.block_index(S(m, 0).states, N, cap, R.a_keys(cap)), Kb, floor)
        G0 = gk(V, 0)
        ix = np.nonzero(L >= 1)[0]; Ls = L[ix]; nrm = np.sqrt(Ls * (Ls + 1))[None, :]
        Gp = gk((P.jplus(S(0, 0), S(1, 0)) @ V[:, ix]) / nrm, 1)
        Gm = gk((P.jminus(S(0, 0), S(-1, 0)) @ V[:, ix]) / nrm, -1)
        pos = {g: k for k, g in enumerate(ix)}
        A21 = np.array([[cg(1, Mm, k, 0, 2, Mm) for k in (1, 2, 3)] for Mm in (-1, 0, 1)]); A21i = np.linalg.inv(A21)
        c21 = cg(1, 0, 1, 0, 2, 0)
        Lam = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if L[i] == 1 and L[j] == 0:
                    Lam[i, j] = Lam[j, i] = 0.5 * (G0[i, j] + G0[j, i])
                elif L[i] == 2 and L[j] == 1:
                    e = np.array([Gm[pos[i], pos[j]], G0[i, j], Gp[pos[i], pos[j]]])
                    Lam[i, j] = Lam[j, i] = c21 * (A21i @ e)[0]
        return Lam


    def lowest_orth(Dsec, dsec):
        Q = np.eye(len(dsec)) - np.outer(dsec, dsec); U, sv, _ = np.linalg.svd(Q); C = U[:, sv > 0.5]
        e, W = np.linalg.eigh(C.T @ Dsec @ C); return C @ W[:, 0], e[0]


    def tproj(B, Lam):
        """For schemes C and G: T_proj, its fidelities and the spin-2 ratios with all-reconstructed states."""
        N = B["N"]; V = B["V"][0]; L, Cl = B["lab"][0]
        stH = R.states_of(R.H_states(B)); vT, vd2 = stH["T"][1], stH["d2eps"][1]; vde = stH["deps"][1]
        out, variants = {}, {"H": stH}
        for nm, (cc, cd) in R.combos_for(N).items():
            st, w = R.rec_states(B, cc, cd); sr = R.states_of(st); del st
            D = sum(wi * B["kb"][(0, x)] for x, wi in zip(cc, w))
            c_de = V.T @ sr["deps"][1]                          # coordinates of d eps_rec
            iiT = np.nonzero((L == 2) & (Cl == 1))[0]
            d = (Lam @ c_de)[iiT]; d /= np.linalg.norm(d)
            t, eT = lowest_orth(D[np.ix_(iiT, iiT)], d); vTp = V[:, iiT] @ t
            c_e = V.T @ sr["eps"][1]; u = (Lam @ c_e) * ((L == 1) & (Cl == 1)); u /= np.linalg.norm(u)
            F_e_de = float(((V @ u) @ vde) ** 2)
            sp = dict(sr); sp["T"] = (0, vTp, None); variants[nm + "_old"] = sr; variants[nm + "_proj"] = sp
            e0 = sr["0"][2]; scl = 1.0 / (sr["dsigma"][2] - sr["sigma"][2])
            out[nm] = dict(F_T_old=float((vT @ sr["T"][1]) ** 2), w_d2e_old=float((vd2 @ sr["T"][1]) ** 2),
                           F_T=float((vT @ vTp) ** 2), w_d2e=float((vd2 @ vTp) ** 2), F_d=float(((V[:, iiT] @ d) @ vd2) ** 2),
                           F_eps_to_deps=F_e_de, DeltaT_sigdesc_old=float((sr["T"][2] - e0) * scl),
                           DeltaT_sigdesc_proj=float((eT - e0) * scl))
        me = R.matrix_elements(variants, lambda k: R.op_build(B, k))
        for nm in R.combos_for(N):
            o_old, o_new = R.ratios(me, nm + "_old"), R.ratios(me, nm + "_proj")
            out[nm].update(f_ssT_old=o_old["f_ssT"], f_EET_old=o_old["f_EET"], f_ssT=o_new["f_ssT"], f_EET=o_new["f_EET"])
        oH = R.ratios(me, "H")
        out["H"] = dict(f_ssT=oH["f_ssT"], f_EET=oH["f_EET"], overlap_T_d2e=float((vT @ vd2) ** 2))
        return out


    def main():
        N = int(sys.argv[1]); floors = [float(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("1e-12", "1e-14", "1e-16"))]
        t0 = time.time(); B0 = load(N); res = {"N": N, "floors": {}}
        for f in floors:
            R.FLOOR = f
            B = with_floor(B0, f); r = R.analyse(B)
            res["floors"][f"{f:g}"] = {k: r[k] for k in ("H", "C", "G", "C_vac", "G_vac")}
            if f == 1e-14:
                Lam = dipole(B, N // 2, f); res["tproj"] = tproj(B, Lam)
            print(f"floor {f:g} done ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(os.path.join(HERE, "data", f"offline_N{N}.json"), "w"), indent=1)
        # summary
        ks = ("sigma", "eps", "dsigma", "deps", "T")
        for f, r in res["floors"].items():
            for s in ("C", "G"):
                print(f"floor {f:>6s} {s}: dims " + " ".join(f"{k}={r[s]['dims'][k]:.4f}" for k in ks) +
                      " | ope " + " ".join(f"{k}={v:.4f}" for k, v in r[s]["ope"].items() if "'" not in k))
        for s, v in res["tproj"].items():
            print(f"tproj {s}: " + " ".join(f"{k}={x:.4f}" for k, x in v.items()))
        print(f"done {time.time()-t0:.0f}s")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def trunc_test():
    """Emulated DMRG truncation in the ED reconstruction: cap rho_A eigenvalues below t are dropped and get the floor
kappa_f = -log 1e-14 (the mps_drec convention), instead of their own -log w.  usage: python -B trunc_test.py N
-> data/trunc_N{N}.json (dims and OPE ratios for schemes C, G at t = 1e-14 (= ED), 1e-12, 1e-10, 1e-8).

[research file: eb_drec/examples/potts3/trunc_test.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/trunc_test.py'))); sys.path.insert(0, HERE)
    R = globals()['pdrec']()   # was: import pdrec as R
    O = globals()['offline']()   # was: import offline as O
    TCUT = [1e-14]


    def cap_K_trunc(psi, bidx, floor=None):
        Kb, rho_w = {}, []
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            w, U = np.linalg.eigh(Psi @ Psi.T); rho_w.append(w); Kb[k] = (U, w)
        tr = sum(w.sum() for w in rho_w); out = {}
        for k, (U, w) in Kb.items():
            ww = w / tr; ww = np.where(ww < TCUT[0], 1e-14, ww)
            out[k] = (U * (-np.log(ww))) @ U.T
        allw = np.concatenate(rho_w) / tr
        return out, float(-(allw[allw > 1e-300] * np.log(allw[allw > 1e-300])).sum()), np.sort(allw)[::-1]


    R.cap_K_blocks = cap_K_trunc

    def main():
        N = int(sys.argv[1]); B0 = O.load(N); res = {}; t0 = time.time()
        for t in (1e-14, 1e-12, 1e-10, 1e-8):
            TCUT[0] = t; B = O.with_floor(B0, 1e-14); r = R.analyse(B)
            res[f"{t:g}"] = {s: dict(dims=r[s]["dims"], ope={k: v for k, v in r[s]["ope"].items() if "'" not in k}) for s in ("H", "C", "G")}
            print(f"t={t:g} ({time.time()-t0:.0f}s): " + " | ".join(f"{s} s={r[s]['dims']['sigma']:.4f} e={r[s]['dims']['eps']:.4f} ds={r[s]['dims']['dsigma']:.4f} fssE={r[s]['ope']['f_ssE']:.4f} fsss={r[s]['ope']['f_sss']:.4f}" for s in ("C", "G")), flush=True)
        json.dump(res, open(os.path.join(HERE, "data", f"trunc_N{N}.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def es_counts_potts():
    """Cap rho_A eigenvalue counts for the Potts ground state (= MPS bond dimension needed at that cut).
Uses the saved ED vacuum data/state_N{N}.npz (psi0 only).  usage: python -B es_counts_potts.py N [N ...]
Writes data/es_counts.json (merged).

[research file: eb_drec/examples/potts3/es_counts_potts.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/es_counts_potts.py'))); sys.path.insert(0, HERE)
    R = globals()['pdrec']()   # was: import pdrec as R
    TH = (1e-6, 1e-8, 1e-10, 1e-12)
    out_f = os.path.join(HERE, "data", "es_counts.json")

    def main():
        res = json.load(open(out_f)) if os.path.exists(out_f) else {}
        for N in map(int, sys.argv[1:]):
            t0 = time.time()
            psi = np.load(os.path.join(HERE, "data", f"state_N{N}.npz"))["psi0"]
            st = R.Secs(N)(0, 0).states
            rows = {}
            for lA in range(1, N // 2 + 1):
                bi = R.block_index(st, N, lA, R.a_keys(lA)); w = []
                for k, (idx, ia, ib, dA, dB) in bi.items():
                    Pm = np.zeros((dA, dB)); Pm[ia, ib] = psi[idx]
                    w.append(np.linalg.eigvalsh(Pm @ Pm.T) if dA <= dB else np.linalg.eigvalsh(Pm.T @ Pm))
                w = np.sort(np.concatenate(w))[::-1]; w /= w.sum()
                c = [int(np.sum(w > t)) for t in TH]
                rows[lA] = dict(counts=c, rank=int(np.sum(w > 1e-15)), S=float(-np.sum(w[w > 1e-300] * np.log(w[w > 1e-300]))),
                                disc8=float(w[w < 1e-8].sum()), disc10=float(w[w < 1e-10].sum()))
                print(f"N={N} lA={lA}: >1e-6,-8,-10,-12 = {c} | S = {rows[lA]['S']:.4f} | disc<1e-8 {rows[lA]['disc8']:.1e} ({time.time()-t0:.0f}s)", flush=True)
            res[str(N)] = rows
            json.dump(res, open(out_f, "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_potts():
    """Scheme F (full modular Hamiltonian) for the three-state Potts example of the Letter (exact diagonalization).

Offline, as examples/potts3/offline.py: reads the saved production vectors data/state_N{N}.npz (|0>, trial vectors,
H eigenstates; no H build), recomputes the dense caps 1..N/2 at the floor (offline.with_floor), and adds the
complement cap N - l_F in low-rank form (fm_drec.cap_lowrank / gram_lowrank), rotation-averaged with the same
J+ / J- ladders as pdrec.compute_kbar (M = -2..2, q = 0, 1).
  scheme F: D = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F), Vhat = -2 pi cot theta, l_F = N/2 - 1 (even N), (N-1)/2 (odd N).
F enters pdrec.combos_for as a third scheme, so pdrec.analyse (dimensions, fidelities, OPE ratios, input-vacuum
variant) and offline.tproj (descendant projection with the dipole of cap floor(N/2) at 1e-14) treat it like C and G.
Checks: low-rank Kbar_{l_F} against the dense one; C, G against data/offline_N{N}.json (same floor); vacuum residual.
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_potts.py N [floors=1e-14]
       -> full_modular/data/fm_potts_N{N}.json

[research file: eb_drec/full_modular/fm_potts.py]
    """
    import os, sys, json, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_potts.py')))
    EB = os.path.dirname(HERE)
    PD = os.path.join(EB, "examples", "potts3")
    sys.path.insert(0, PD)
    P = globals()['pengine']()   # was: import pengine as P
    R = globals()['pdrec']()   # was: import pdrec as R
    OF = globals()['offline']()   # was: import offline as OF
    sys.path.insert(0, HERE)
    _fm_drec = bootstrap.fm_drec(); cap_lowrank, gram_lowrank, geo_hat = _fm_drec.cap_lowrank, _fm_drec.gram_lowrank, _fm_drec.geo_hat   # was: from fm_drec import cap_lowrank, gram_lowrank, geo_hat


    def rss():
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


    def kbar_lowrank(B, caps, floor):
        """Rotation-averaged low-rank caps in the trial space, the loop of pdrec.compute_kbar."""
        S, N, V, lab = B["S"], B["N"], B["V"], B["lab"]
        b0 = S(0, 0)
        LR = {c: cap_lowrank(B["psi0"], R.block_index(b0.states, N, c, R.a_keys(c)), floor) for c in caps}
        kb = {}
        for qq in (0, 1):
            V0q = V[qq]; Lq = lab[qq][0]; n = len(Lq); tot = {c: np.zeros((n, n)) for c in caps}
            for sgn, ladder in ((+1, P.jplus), (-1, P.jminus)):
                ix = np.arange(n); Vm = V0q
                for mabs in range(0, 3):
                    m = sgn * mabs
                    if mabs > 0:
                        keep = np.nonzero(Lq[ix] >= mabs)[0]; Ls_ = Lq[ix[keep]]
                        J = ladder(S(sgn * (mabs - 1), qq), S(m, qq))
                        Vm = (J @ Vm[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (mabs - 1) * mabs)[None, :]; ix = ix[keep]
                    elif sgn < 0:
                        continue
                    for c in caps:
                        G, _ = gram_lowrank(Vm, R.block_index(S(m, qq).states, N, c, R.a_keys(c)), *LR[c])
                        tot[c][np.ix_(ix, ix)] += G
            same = Lq[:, None] == Lq[None, :]
            for c in caps:
                t = tot[c] * same / (2 * Lq[:, None] + 1); kb[(qq, c)] = (t + t.T) / 2
        return kb


    def main():
        N = int(sys.argv[1]); h = N // 2
        floors = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1e-14").split(",")]
        lF = h - 1 if N % 2 == 0 else h; cF = N - lF
        t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:7.1f}s {rss():5.2f}GB] {m}", flush=True)
        B0 = OF.load(N)
        log(f"N={N}: state loaded, trial q0:{B0['V'][0].shape[1]} q1:{B0['V'][1].shape[1]}, caps l_F={lF}, N-l_F={cF}")
        Vh = geo_hat(lF, N)["V"]
        lam0, combos0 = R.lam, R.combos_for
        R.lam = lambda cc, n, cd: np.array([1 / Vh, -1 / Vh]) if tuple(cd) == ("F",) else lam0(cc, n, cd)
        R.combos_for = lambda n: dict(combos0(n), F=((lF, cF), ("F",)))
        prod = json.load(open(os.path.join(PD, "data", f"offline_N{N}.json")))
        res = {"N": N, "lF": lF, "cF": cF, "Vhat": Vh}
        for f in floors:
            R.FLOOR = f
            B = OF.with_floor(B0, f)                                   # dense caps 1..N/2 (C, G and l_F)
            lr = kbar_lowrank(B, (lF, cF), f)
            chk = max(float(np.abs(lr[(q, lF)] - B["kb"][(q, lF)]).max() / np.abs(B["kb"][(q, lF)]).max()) for q in (0, 1))
            B["kb"][(0, cF)], B["kb"][(1, cF)] = lr[(0, cF)], lr[(1, cF)]
            u0 = B["V"][0].T @ B["psi0"]
            Dh = (B["kb"][(0, lF)] - B["kb"][(0, cF)]) / Vh
            vac = float(np.linalg.norm(Dh @ u0) / np.linalg.norm(Dh, 2))
            log(f"floor {f:g}: caps done, low-rank vs dense Kbar_{lF} {chk:.1e}, vacuum residual of Khat {vac:.1e}")
            r = R.analyse(B)
            row = {k: r[k] for k in ("H", "C", "G", "F", "C_vac", "G_vac", "F_vac", "capture")}
            row.update(check_lowrank=chk, vac_residual=vac)
            if f == 1e-14:
                Lam = OF.dipole(B, N // 2, f)
                row["tproj"] = OF.tproj(B, Lam)
            pr = prod["floors"].get(f"{f:g}")
            if pr is not None:
                row["check_CG_vs_production"] = max(abs(row[s]["ope"][k] - pr[s]["ope"][k]) for s in ("C", "G")
                                                    for k in pr[s]["ope"])
                if "tproj" in row:
                    row["check_tproj_vs_production"] = max(abs(row["tproj"][s][k] - prod["tproj"][s][k])
                                                           for s in ("C", "G") for k in ("f_ssT", "f_EET"))
            res[f"{f:g}"] = row
            log(f"floor {f:g}: C/G vs production {row.get('check_CG_vs_production', 'n/a')}, "
                f"tproj vs production {row.get('check_tproj_vs_production', 'n/a')}")
            del B
        R.lam, R.combos_for = lam0, combos0
        path = os.path.join(HERE, "data", f"fm_potts_N{N}.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        keys = ["f_ssE", "f_sss", "f_s'sE"]
        for f in floors:
            r = res[f"{f:g}"]
            print(f"\nPotts N={N} floor {f:g}, scheme F caps ({lF}, {cF}), Vhat {Vh:.3f}")
            print(f"{'':6s} " + " ".join(f"{k:>8s}" for k in keys) + ("   f_ssT proj" if "tproj" in r else ""))
            for s in ("H", "C", "G", "F"):
                tp = f"   {r['tproj'][s]['f_ssT']:.4f}" if "tproj" in r else ""
                print(f"{s:6s} " + " ".join(f"{r[s]['ope'].get(k, float('nan')):8.4f}" for k in keys) + tp
                      + ("" if s == "H" else "   fid " + " ".join(f"{k}:{v:.4f}" for k, v in r[s]["fid"].items()
                                                                  if k in ("0", "sigma", "eps", "sigma'", "T"))))
        log(f"-> {os.path.relpath(path, EB)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def baseline():
    """Conformality diagnostics, Potts vs 3d Ising, same estimator: T-calibrated dims, descendant spacings,
Delta_T in sigma-descendant units, scheme spread C-G.  Ising from eb_drec/data (read-only), Potts from data/drec_N*.json.

[research file: eb_drec/examples/potts3/baseline.py]
    """
    import os, json, glob, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/baseline.py'))); ED = os.path.abspath(os.path.join(HERE, "..", ".."))
    FSD = os.path.abspath(os.path.join(ED, "..", "data"))


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)


    def ising_rec(N, scheme):
        d = np.load(os.path.join(ED, "data", f"kbar_gsS_N{N}_l2_xz.npz")); h = N // 2; cc = (h - 2, h - 1, h)
        w = lam(cc, N, ("V", "dA", scheme)); D = sum(wi * d[f"kbar{x}"] for x, wi in zip(cc, w))
        L, z, P = d["L"], d["z2"], d["P"]
        def lev(l, zz, k):
            ii = np.nonzero((L == l) & (z == zz) & (P == 1))[0]; return np.sort(np.linalg.eigvalsh(D[np.ix_(ii, ii)]))[k]
        raw = dict(o=lev(0, 1, 0), sigma=lev(0, -1, 0), eps=lev(0, 1, 1), dsigma=lev(1, -1, 0), deps=lev(1, 1, 0),
                   d2sigma=lev(2, -1, 0), T=lev(2, 1, 0))
        return {k: 3 * (v - raw["o"]) / (raw["T"] - raw["o"]) for k, v in raw.items() if k != "o"}, float(np.abs(w).sum())


    def ising_H(N):
        if N % 2:
            return json.load(open(os.path.join(HERE, "data", f"ising_H_N{N}.json")))
        f = os.path.join(FSD, "spectrum_14.json" if N == 14 else "spectrum_8_12.json")
        st = json.load(open(f))[str(N)]["states"]
        def lev(l, z, k):
            return sorted(s["Delta"] for s in st if s["l"] == l and s["Z2"] == z and s["P"] == 1)[k]
        return dict(sigma=lev(0, -1, 0), eps=lev(0, 1, 1), dsigma=lev(1, -1, 0), deps=lev(1, 1, 0), d2sigma=lev(2, -1, 0), T=lev(2, 1, 0))


    def diag(d):
        return {"sigma": d["sigma"], "eps": d["eps"], "dsig-sig": d["dsigma"] - d["sigma"], "deps-eps": d["deps"] - d["eps"],
                "d2sig-sig": d["d2sigma"] - d["sigma"], "T[sig-desc]": d["T"] / (d["dsigma"] - d["sigma"])}


    def main():
        rows = []
        for N in (8, 9, 10, 12, 14):
            try:
                rows.append(("Ising", N, "H", diag(ising_H(N)), None))
                for s in ("C", "G"):
                    dd, sw = ising_rec(N, s); rows.append(("Ising", N, s, diag(dd), sw))
            except Exception as e:
                print("Ising", N, e)
        for f in sorted(glob.glob(os.path.join(HERE, "data", "drec_N*.json")), key=lambda x: int(os.path.basename(x)[6:].split(".")[0].split("_")[0])):
            if "_" in os.path.basename(f)[5:].split(".")[0]:
                continue
            r = json.load(open(f)); N = r["N"]
            if N < 8:
                continue
            rows.append(("Potts", N, "H", diag(r["H"]["dims"]), None))
            for s in ("C", "G"):
                rows.append(("Potts", N, s, diag(r[s]["dims"]), r[s]["sumabs"]))
        keys = list(rows[0][3])
        print(f"{'model':6s} {'N':>3s} {'col':>3s} " + " ".join(f"{k:>11s}" for k in keys) + "   sum|w|")
        for m, N, c, d, sw in rows:
            print(f"{m:6s} {N:3d} {c:>3s} " + " ".join(f"{d[k]:11.4f}" for k in keys) + ("" if sw is None else f"   {sw:6.2f}"))
        # scheme spread and H-discrepancy summary
        print("\nspread |C-G| and max |rec-H| over (sigma, eps, three spacings, T[sig-desc]):")
        by = {(m, N, c): d for m, N, c, d, _ in rows}
        for (m, N, c) in sorted(by):
            if c != "H":
                continue
            C, G, H = by[(m, N, "C")], by[(m, N, "G")], by[(m, N, "H")]
            print(f"{m:6s} N={N:2d}: " + "  ".join(f"{k}: |C-G|={abs(C[k]-G[k]):.3f} C-H={C[k]-H[k]:+.3f} G-H={G[k]-H[k]:+.3f}" for k in keys))

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def ising_odd():
    """Ising H levels at odd N (not in fuzzy_sphere/data): same picks as baseline.ising_H; writes data/ising_H_N{N}.json.

[research file: eb_drec/examples/potts3/ising_odd.py]
    """
    import sys, os, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/ising_odd.py'))); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve

    def main():
        for N in map(int, sys.argv[1:]):
            sp = solve(N, Vl=(4.75, 1.0), h=3.16, nev=40, verbose=False, full_threshold=3000)
            P = sp.parity * int(sp.parity[0]); E = sp.energies; E0 = E[0]
            def lev(l, z, k):
                return sorted(E[i] for i in range(len(E)) if sp.ell[i] == l and sp.z2[i] == z and P[i] == 1)[k]
            T = lev(2, 1, 0); d = lambda x: 3 * (x - E0) / (T - E0)
            r = dict(sigma=d(lev(0, -1, 0)), eps=d(lev(0, 1, 1)), dsigma=d(lev(1, -1, 0)), deps=d(lev(1, 1, 0)), d2sigma=d(lev(2, -1, 0)), T=3.0)
            print(N, {k: round(v, 4) for k, v in r.items()})
            json.dump(r, open(os.path.join(HERE, "data", f"ising_H_N{N}.json"), "w"))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def val_q2():
    """End-to-end validation at Q=2: pdrec (Fourier basis, explicit M<0 by J-) vs the Ising K-bar data of eb_drec
(gs_scale.py, M<0 by particle-hole parity), N=8, (V0,V1,h)=(4.75,1,3.16), 2-body channels x,z.
D_rec eigenvalues per (L, Z2) must agree (Ising additionally splits by P).

[research file: eb_drec/examples/potts3/val_q2.py]
    """
    import os, sys
    os.environ["EB_Q"] = "2"
    import numpy as np
    R = globals()['pdrec']()   # was: import pdrec as R

    def main():
        N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        B = R.build(N, h=3.16, V0=4.75, V1=1.0, nev=(4, 4), ch2=("x", "z"), log=lambda m: None)
        I = np.load(os.path.join(R.HERE, "..", "..", "data", f"kbar_gsS_N{N}_l2_xz.npz"))
        print("trial sizes mine:", {q: B["V"][q].shape[1] for q in (0, 1)}, " Ising:", {z: int((I["z2"] == z).sum()) for z in (1, -1)})
        for nm, (cc, cd) in R.combos_for(N).items():
            w = R.lam(cc, N, cd); worst = 0
            for qq, z in ((0, 1), (1, -1)):
                Lq = B["lab"][qq][0]; D = sum(wi * B["kb"][(qq, x)] for x, wi in zip(cc, w))
                DI = sum(wi * I[f"kbar{x}"] for x, wi in zip(cc, w))
                for L in (0, 1, 2):
                    ii = np.nonzero(Lq == L)[0]; e1 = np.sort(np.linalg.eigvalsh(D[np.ix_(ii, ii)]))
                    jj = np.nonzero((I["L"] == L) & (I["z2"] == z))[0]; e2 = np.sort(np.linalg.eigvalsh(DI[np.ix_(jj, jj)]))
                    d = np.abs(e1 - e2).max() if len(e1) == len(e2) else np.inf
                    worst = max(worst, d)
                    print(f"{nm} Z2={z:+d} L={L}: n={len(e1)}/{len(e2)}  max|de|={d:.2e}  lowest {e1[:3].round(5)}")
            print(nm, "worst", worst)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def test_q2():
    """Q=2 check: pengine (Fourier basis, Z2 charge sectors) reproduces the fs Ising spectrum at L_z=0.

[research file: eb_drec/examples/potts3/test_q2.py]
    """
    import sys, time, numpy as np, scipy.sparse.linalg as sla
    P = globals()['pengine']()   # was: import pengine as P
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_hamiltonian_fast = _fs_opsfast.build_hamiltonian_fast   # was: from fs.opsfast import build_hamiltonian_fast

    def main():
        for N in (5, 6):
            s = (N - 1) / 2; M = P.M0(N)
            b = FastBasis(s, N, M); H = build_hamiltonian_fast(b, (4.75, 1.0), 3.16).toarray()
            e_fs = np.sort(np.linalg.eigvalsh(H))
            es = []
            for q in (0, 1):
                pb = P.PBasis(N, M, q, Q=2); Hp = P.build_H(pb, 4.75, 1.0, 3.16).toarray()
                assert np.allclose(Hp, Hp.T)
                es.append(np.linalg.eigvalsh(Hp))
            e_p = np.sort(np.concatenate(es))
            print(N, b.dim, len(e_p), "max|dE| =", np.abs(e_fs - e_p).max(), " E0", e_fs[0], e_p[0])
        # Q=3 dims
        for N in range(4, 13):
            t = time.time(); M = P.M0(N)
            d = [P.PBasis(N, M, q, Q=3).dim for q in (0, 1)]
            print(f"Q=3 N={N}: dim(q=0)={d[0]}  dim(q=1)={d[1]}  ({time.time()-t:.1f}s)", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def capscan():
    """Cap-triple scan: every triple l1<l2<l3 <= N//2 with (V, dA, C) or (V, dA, G) gives a D_rec.  For an exact CFT vacuum
all would agree; the spread over triples measures how far the entanglement of |0> is from a CFT vacuum at this N.
Same estimator for Potts (data/kbar_N*.npz) and Ising (eb_drec/data/kbar_gsS_N*_l2_xz.npz).  Observables in units
where d sigma - sigma = 1 (no T needed):  Delta_sigma, Delta_eps, Delta_T, d eps - eps.

[research file: eb_drec/examples/potts3/capscan.py]
    """
    import os, sys, itertools, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/capscan.py'))); ED = os.path.abspath(os.path.join(HERE, "..", "..", "data"))
    _baseline = globals()['baseline'](); lam = _baseline.lam   # was: from baseline import lam


    def levels_potts(N):
        d = np.load(os.path.join(HERE, "data", f"kbar_N{N}.npz")); L0, C0, L1 = d["L0"], d["C0"], d["L1"]
        def f(D0, D1):
            ev = lambda D, m: np.sort(np.linalg.eigvalsh(D[np.ix_(m, m)]))
            a = ev(D0, np.nonzero((L0 == 0) & (C0 == 1))[0]); b = ev(D1, np.nonzero(L1 == 0)[0])
            c = ev(D1, np.nonzero(L1 == 1)[0]); e = ev(D0, np.nonzero((L0 == 1) & (C0 == 1))[0]); t = ev(D0, np.nonzero((L0 == 2) & (C0 == 1))[0])
            return dict(o=a[0], eps=a[1], sigma=b[0], dsigma=c[0], deps=e[0], T=t[0])
        kb = lambda l: (d[f"kb_q0_l{l}"], d[f"kb_q1_l{l}"])
        return f, kb


    def levels_ising(N):
        d = np.load(os.path.join(ED, f"kbar_gsS_N{N}_l2_xz.npz")); L, z, P = d["L"], d["z2"], d["P"]
        def f(D, _):
            ev = lambda l, zz: np.sort(np.linalg.eigvalsh(D[np.ix_(*(2 * [np.nonzero((L == l) & (z == zz) & (P == 1))[0]]))]))
            a = ev(0, 1)
            return dict(o=a[0], eps=a[1], sigma=ev(0, -1)[0], dsigma=ev(1, -1)[0], deps=ev(1, 1)[0], T=ev(2, 1)[0])
        kb = lambda l: (d[f"kbar{l}"], None)
        return f, kb


    def scan(model, N, wmax=60.0):
        f, kb = (levels_potts if model == "Potts" else levels_ising)(N)
        h = N // 2; rows = []
        for cc in itertools.combinations(range(1, h + 1), 3):
            for sch in ("C", "G"):
                w = lam(cc, N, ("V", "dA", sch)); sw = float(np.abs(w).sum())
                if sw > wmax:
                    continue
                D0 = sum(wi * kb(x)[0] for x, wi in zip(cc, w))
                D1 = None if model == "Ising" else sum(wi * kb(x)[1] for x, wi in zip(cc, w))
                r = f(D0, D1); u = 1.0 / (r["dsigma"] - r["sigma"])
                rows.append(dict(caps=cc, sch=sch, sumw=sw, sigma=(r["sigma"] - r["o"]) * u, eps=(r["eps"] - r["o"]) * u,
                                 T=(r["T"] - r["o"]) * u, depsm=(r["deps"] - r["eps"]) * u))
        return rows

    def main():
        out = {}
        Ns = tuple(int(x) for x in sys.argv[1:]) or (8, 9, 10)
        for model in ("Ising", "Potts"):
            for N in Ns:
                try:
                    rows = scan(model, N)
                except FileNotFoundError as e:
                    print(model, N, "missing"); continue
                out[f"{model}_{N}"] = rows
                A = {k: np.array([r[k] for r in rows]) for k in ("sigma", "eps", "T", "depsm")}
                print(f"{model} N={N}: {len(rows)} (triple, scheme) pairs with sum|w|<=60")
                for r in rows:
                    print(f"   caps {r['caps']} {r['sch']} sum|w|={r['sumw']:6.2f}  sigma={r['sigma']:.4f} eps={r['eps']:.4f} T={r['T']:.4f} deps-eps={r['depsm']:.4f}")
                print("   spread (max-min): " + " ".join(f"{k}={A[k].max()-A[k].min():.4f}" for k in A) +
                      "   median: " + " ".join(f"{k}={np.median(A[k]):.4f}" for k in A))
        json.dump({k: [dict(r, caps=list(r["caps"])) for r in v] for k, v in out.items()}, open(os.path.join(HERE, "data", "capscan.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def control_E():
    """Control for the excess discrepancy E: same definition between two Ising microscopic models (same CFT), from the
ising_variants session's out/*.json (read-only).  E = (rec - H)_X - (rec - H)_A, quantities in units d sigma - sigma = 1.

[research file: eb_drec/examples/potts3/control_E.py]
    """
    import os, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/control_E.py'))); IV = os.path.join(HERE, "..", "ising_variants", "out")
    q = lambda d: np.array([(d["d2sigma"] - d["sigma"]), (d["deps"] - d["eps"]), d["sigma"], d["eps"]]) / (d["dsigma"] - d["sigma"])

    def main():
        rows = []
        print("| model X vs A | N | scheme | E[r1] | E[r2] | E[Δ_σ] | E[Δ_ε] |"); print("|---|---|---|---|---|---|---|")
        for X in ("B", "V2", "MV"):
            for N in (10, 12):
                a = json.load(open(os.path.join(IV, f"A_N{N}.json"))); x = json.load(open(os.path.join(IV, f"{X}_N{N}.json")))
                for s in ("C", "G"):
                    e = (q(x[s]["1e-14"]["Delta"]) - q(x["H"]["Delta"])) - (q(a[s]["1e-14"]["Delta"]) - q(a["H"]["Delta"]))
                    rows.append(dict(X=X, N=N, s=s, E=e.tolist()))
                    print(f"| {X} | {N} | {s} | " + " | ".join(f"{v:+.4f}" for v in e) + " |")
        E = np.array([r["E"] for r in rows]); print("max |E| over Ising variants: " + " ".join(f"{v:.4f}" for v in np.abs(E).max(0)))
        json.dump(rows, open(os.path.join(HERE, "data", "control_E.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def control_line():
    """Within-Potts control: along the transition line (V1 = 0.1, 0.2, 0.3 at the 2501.14320 h_c), how much of H's change
does D_rec follow?  Same calibration-free q as control_E.py / control_o2.py; tracked fraction = drec/dH.

[research file: eb_drec/examples/potts3/control_line.py]
    """
    import os, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/control_line.py')))
    q = lambda d: np.array([(d["dsigma"] - d["sigma"]) / 1.0, (d["d2sigma"] - d["sigma"]), (d["deps"] - d["eps"]), d["sigma"], d["eps"]])
    names = ["∂σ−σ (T-cal)", "r1", "r2", "Δ_σ", "Δ_ε"]
    def qq(d):
        u = d["dsigma"] - d["sigma"]
        return np.array([u, (d["d2sigma"] - d["sigma"]) / u, (d["deps"] - d["eps"]) / u, d["sigma"] / u, d["eps"] / u])

    def main():
        rows = []
        print("| N | V1 | col | Δ_σ (T-cal) | Δ_ε (T-cal) | ∂σ−σ | r1 | r2 | Δ_σ/(∂σ−σ) | Δ_ε/(∂σ−σ) | F_σ | F_ε | F_∂σ | F_T |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for N in [n for n in (8, 9, 10, 11) if all(os.path.exists(os.path.join(HERE, 'data', f'drec_N{n}{t}.json')) for t in ('', '_V1_0.1', '_V1_0.3'))]:
            R = {0.2: json.load(open(os.path.join(HERE, "data", f"drec_N{N}.json")))}
            for v in (0.1, 0.3):
                R[v] = json.load(open(os.path.join(HERE, "data", f"drec_N{N}_V1_{v}.json")))
            for v in (0.1, 0.2, 0.3):
                for c in ("H", "C", "G"):
                    d = R[v][c]["dims"]; a = qq(d); f = R[v][c].get("fid", {})
                    fs = " | ".join(f"{f[k]:.4f}" if k in f else "--" for k in ("sigma", "eps", "dsigma", "T"))
                    print(f"| {N} | {v} | {c} | {d['sigma']:.4f} | {d['eps']:.4f} | {a[0]:.4f} | {a[1]:.4f} | {a[2]:.4f} | {a[3]:.4f} | {a[4]:.4f} | {fs} |")
            for v in (0.1, 0.3):
                dH = qq(R[v]["H"]["dims"]) - qq(R[0.2]["H"]["dims"])
                for c in ("C", "G"):
                    dr = qq(R[v][c]["dims"]) - qq(R[0.2][c]["dims"])
                    rows.append(dict(N=N, V1=v, s=c, dH=dH.tolist(), drec=dr.tolist()))
        print("\nTracked fraction drec/dH relative to V1 = 0.2:")
        print("| N | V1 | scheme | " + " | ".join(names[1:]) + " |"); print("|---|---|---|" + "---|" * 4)
        for r in rows:
            print(f"| {r['N']} | {r['V1']} | {r['s']} | " + " | ".join(f"{x/h:+.2f} (dH {h:+.3f})" for h, x in zip(r["dH"][1:], r["drec"][1:])) + " |")
        json.dump(rows, open(os.path.join(HERE, "data", "control_line.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def control_o2():
    """Structural control: O(2) WF (GZWH, 3 flavours, filling 1/3, a genuine CFT) from the o2_wf session's npz (read-only).
Calibration-free q = [(d2phi - phi), (ds - s), phi, s] / (dphi - phi) for H and D_rec (C, G), and the Potts-vs-O(2)
tracked fraction drec/dH, compared with Potts-vs-Ising and Ising-vs-Ising (control_E.py).

[research file: eb_drec/examples/potts3/control_o2.py]
    """
    import os, json, numpy as np
    Bl = globals()['baseline']()   # was: import baseline as Bl
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/control_o2.py'))); O2 = os.path.join(HERE, "..", "o2_wf", "data")


    def o2_levels(N, scheme=None):
        d = np.load(os.path.join(O2, f"o2drec_N{N}_all.npz"), allow_pickle=True)
        def lev(Q, l, c, k):
            if scheme is None:
                E, L, C = d[f"eH_Q{Q}"], d[f"LH_Q{Q}"], d[f"CH_Q{Q}"]
                ix = [i for i in np.argsort(E) if L[i] == l and (Q != 0 or C[i] == c)]
                return E[ix[k]]
            h = N // 2; cc = (h - 2, h - 1, h); w = Bl.lam(cc, N, ("V", "dA", scheme))
            D = sum(wi * d[f"kbar_{x}_1e-14_Q{Q}"] for x, wi in zip(cc, w)); L, C = d[f"L_Q{Q}"], d[f"C_Q{Q}"]
            m = np.nonzero((L == l) & ((C == c) if Q == 0 else True))[0]
            return np.sort(np.linalg.eigvalsh(D[np.ix_(m, m)]))[k]
        e0 = lev(0, 0, 1, 0)
        r = dict(sigma=lev(1, 0, 0, 0), dsigma=lev(1, 1, 0, 0), d2sigma=lev(1, 2, 0, 0), eps=lev(0, 0, 1, 1), deps=lev(0, 1, 1, 0))
        return {k: v - e0 for k, v in r.items()}


    q = lambda d: np.array([(d["d2sigma"] - d["sigma"]), (d["deps"] - d["eps"]), d["sigma"], d["eps"]]) / (d["dsigma"] - d["sigma"])
    names = ["r1", "r2", "Δ_σ", "Δ_ε"]

    def main():
        out = []
        print("| N | col | O(2) r1 | O(2) r2 | O(2) Δφ | O(2) Δs | Potts r1 | Potts r2 |"); print("|---|---|---|---|---|---|---|---|")
        for N in (8, 9, 10):
            try:
                lv = {c: o2_levels(N, None if c == "H" else c) for c in ("H", "C", "G")}
            except FileNotFoundError:
                continue
            P_ = json.load(open(os.path.join(HERE, "data", f"drec_N{N}.json")))
            for c in ("H", "C", "G"):
                a = q(lv[c]); b = q(P_[c]["dims"])
                print(f"| {N} | {c} | {a[0]:.4f} | {a[1]:.4f} | {a[2]:.4f} | {a[3]:.4f} | {b[0]:.4f} | {b[1]:.4f} |")
            dH = q(P_["H"]["dims"]) - q(lv["H"])
            for c in ("C", "G"):
                dr = q(P_[c]["dims"]) - q(lv[c])
                out.append(dict(N=N, s=c, dH=dH.tolist(), drec=dr.tolist()))
        print("\nPotts vs O(2): dH = q(H_Potts) - q(H_O2), drec = q(rec_Potts) - q(rec_O2), tracked fraction drec/dH, E = drec - dH")
        print("| N | scheme | " + " | ".join(f"dH {n} | drec {n} | E {n}" for n in names[:2]) + " |"); print("|---|---|" + "---|" * 6)
        for r in out:
            print(f"| {r['N']} | {r['s']} | " + " | ".join(f"{h:+.4f} | {x:+.4f} | {x - h:+.4f}" for h, x in zip(r["dH"][:2], r["drec"][:2])) + " |")
        json.dump(out, open(os.path.join(HERE, "data", "control_o2.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def make_tables():
    """Markdown tables for RESULTS.md from data/*.json (Potts) and eb_drec/data (Ising, read-only).  -> tables.md

[research file: eb_drec/examples/potts3/make_tables.py]
    """
    import os, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/make_tables.py')))
    Bl = globals()['baseline']()   # was: import baseline as Bl

    def main():
        Ns = [N for N in (8, 9, 10, 11) if os.path.exists(os.path.join(HERE, "data", f"drec_N{N}.json"))]
        D = {N: json.load(open(os.path.join(HERE, "data", f"drec_N{N}.json"))) for N in Ns}
        OFF = {N: json.load(open(os.path.join(HERE, "data", f"offline_N{N}.json"))) for N in Ns
               if os.path.exists(os.path.join(HERE, "data", f"offline_N{N}.json"))}
        # 2501.14320, V1 = 0.2, h_c = 0.18: Table I (N = 8..14) and Table III (N = 7..13); N = 14 is DMRG
        PAPER = {"sigma": {8: .5293, 9: .5325, 10: .5353, 11: .5378, 12: .5401, 13: .5421, 14: .5439},
                 "sigma'": {8: 1.5146, 9: 1.5343, 10: 1.5509, 11: 1.5648, 12: 1.5767, 13: 1.5869, 14: 1.5957},
                 "eps": {8: 1.1746, 9: 1.1732, 10: 1.1714, 11: 1.1693, 12: 1.1671, 13: 1.1647, 14: 1.1622},
                 "eps'": {8: 2.6573, 9: 2.6845, 10: 2.7050, 11: 2.7205, 12: 2.7321, 13: 2.7406, 14: 2.7468}}
        out = []
        P = lambda s="": out.append(s)


        def f4(x):
            return "--" if x is None else f"{x:.4f}"


        # ---------------------------------------------------------------- spectrum
        P("### Spectrum (each column calibrated on its own lowest (L = 2, S_3 singlet) level, set to 3)\n")
        rows = [("sigma", "σ"), ("dsigma", "∂σ"), ("d2sigma", "∂²σ (ℓ=2)"), ("sigma'", "σ′"), ("eps", "ε"), ("deps", "∂ε"),
                ("eps'", "3rd singlet (ε′ in H)"), ("T", "T (calibration)")]
        hdr = "| state | 2501.14320 N=14 |" + "".join(f" H N={N} | C N={N} | G N={N} |" for N in Ns)
        P(hdr); P("|" + "---|" * (2 + 3 * len(Ns)))
        for k, lab in rows:
            ref = PAPER.get(k, {}).get(14)
            line = f"| {lab} | {f4(ref) if ref else ('σ+1' if k == 'dsigma' else 'σ+2' if k == 'd2sigma' else 'ε+1' if k == 'deps' else '3' if k == 'T' else '--')} |"
            for N in Ns:
                line += "".join(f" {f4(D[N][c]['dims'].get(k))} |" for c in ("H", "C", "G"))
            P(line)
        line = "| Δ_T in units ∂σ−σ = 1 | 3 |"
        for N in Ns:
            for c in ("H", "C", "G"):
                d = D[N][c]["dims"]; line += f" {d['T'] / (d['dsigma'] - d['sigma']):.4f} |"
        P(line)
        if OFF:
            line = "| same, T projected (hemisphere generator) | 3 |"
            for N in Ns:
                line += " -- |" + "".join(f" {OFF[N]['tproj'][c]['DeltaT_sigdesc_proj']:.4f} |" if N in OFF else " -- |" for c in ("C", "G"))
            P(line)
        P()
        P("H column vs 2501.14320 at the same N (σ, σ′, ε, ε′): max |diff| = " +
          ", ".join(f"N={N}: {max(abs(D[N]['H']['dims'][k] - PAPER[k][N]) for k in PAPER):.1e}" for N in Ns))
        P()
        # fidelities
        P("### Fidelities and trial-space capture (F = |⟨α_H|α_rec⟩|², capture = Σ_B |⟨B|α_H⟩|²)\n")
        fk = [("sigma", "σ"), ("dsigma", "∂σ"), ("d2sigma", "∂²σ"), ("sigma'", "σ′"), ("eps", "ε"), ("deps", "∂ε"), ("T", "T"),
              ("d2eps", "∂²ε"), ("eps'", "ε′ (3rd singlet)")]
        P("| state |" + "".join(f" C N={N} | G N={N} | capture N={N} |" for N in Ns)); P("|" + "---|" * (1 + 3 * len(Ns)))
        for k, lab in fk:
            P(f"| {lab} |" + "".join(f" {f4(D[N]['C']['fid'].get(k))} | {f4(D[N]['G']['fid'].get(k))} | {f4(D[N]['capture'].get(k))} |" for N in Ns))
        if OFF:
            P("| T projected |" + "".join(f" {OFF[N]['tproj']['C']['F_T']:.4f} | {OFF[N]['tproj']['G']['F_T']:.4f} | -- |" if N in OFF else " -- | -- | -- |" for N in Ns))
        P()
        # ---------------------------------------------------------------- OPE
        P("### OPE ratios (magnitudes)\n")
        ok = [("f_ssE", "f_σσ*ε = ⟨σ|n^z_00|ε⟩/⟨σ|n^z_00|0⟩", 1.1182), ("f_ssE[nx]", "f^(x)_σσ*ε (n^x)", 1.2410),
              ("f_EEE", "f_εεε (n^x)", 1.8881), ("f_sss", "f_σσσ = ⟨Cσ|n^z_00|σ⟩/⟨σ|n^z_00|0⟩", None),
              ("f_ssT", "f_σσ*T", None), ("f_EET", "f_εεT", None), ("f_s'sE", "f_σ′σ*ε", 0.7395)]
        P("| ratio | 2501.14320 (lin. extrap.) |" + "".join(f" H N={N} | C | G | C, input vac | G, input vac |" for N in Ns))
        P("|" + "---|" * (2 + 5 * len(Ns)))
        for k, lab, ref in ok:
            line = f"| {lab} | {f4(ref)} |"
            for N in Ns:
                line += "".join(f" {f4(D[N][c]['ope'].get(k))} |" for c in ("H", "C", "G", "C_vac", "G_vac"))
            P(line)
        if OFF:
            for k, lab in (("f_ssT", "f_σσ*T, T projected"), ("f_EET", "f_εεT, T projected")):
                line = f"| {lab} | -- |"
                for N in Ns:
                    line += (f" {f4(D[N]['H']['ope'][k])} | {f4(OFF[N]['tproj']['C'][k])} | {f4(OFF[N]['tproj']['G'][k])} | -- | -- |" if N in OFF
                             else " -- | -- | -- | -- | -- |")
                P(line)
        P()
        P("Relative difference 100(|f_rec|/|f_H| − 1):\n")
        P("| ratio |" + "".join(f" C N={N} | G N={N} | C vac N={N} | G vac N={N} |" for N in Ns)); P("|" + "---|" * (1 + 4 * len(Ns)))
        for k, lab, _ in ok[:4]:
            P(f"| {lab.split(' =')[0]} |" + "".join(f" {100 * (D[N][c]['ope'][k] / D[N]['H']['ope'][k] - 1):+.2f} |" for N in Ns for c in ("C", "G", "C_vac", "G_vac")))
        P()
        # Ising comparison (same estimator, letter data)
        P("Ising, same estimator (eb_drec/data/ope_gs_N*_xz.json): 100(|f_rec|/|f_H| − 1)\n")
        P("| N | f_σσε C | G | f^(x) C | G | f_εεε C | G |"); P("|---|---|---|---|---|---|---|")
        for N in (8, 10, 12, 14):
            d = json.load(open(os.path.join(Bl.ED, "data", f"ope_gs_N{N}_xz.json"))); H = d["H"]
            r = lambda s, k: 100 * (abs(d[s][k]) / abs(H[k]) - 1)
            P(f"| {N} | {r('grow_C', 'f_sse'):+.2f} | {r('grow_G', 'f_sse'):+.2f} | {r('grow_C', 'f_sse[nx]'):+.2f} | {r('grow_G', 'f_sse[nx]'):+.2f} | "
              f"{r('grow_C', 'f_eee'):+.2f} | {r('grow_G', 'f_eee'):+.2f} |")
        P()
        # ---------------------------------------------------------------- conformality: Potts vs Ising, calibration-free
        P("### Conformality diagnostics, Potts vs 3d Ising at equal N (calibration-free)\n")
        P("r1 = (∂²σ−σ)/(∂σ−σ) (CFT: 2), r2 = (∂ε−ε)/(∂σ−σ) (CFT: 1), with ∂²σ the ℓ = 2 descendant.\n")
        P("| N | col | r1 Ising | r1 Potts | Potts − Ising | r2 Ising | r2 Potts | Potts − Ising |"); P("|---|---|---|---|---|---|---|---|")
        for N in Ns:
            try:
                IH = Bl.ising_H(N)
            except Exception:
                continue
            for c in ("H", "C", "G"):
                I = IH if c == "H" else Bl.ising_rec(N, c)[0]; Pp = D[N][c]["dims"]
                r = lambda d: ((d["d2sigma"] - d["sigma"]) / (d["dsigma"] - d["sigma"]), (d["deps"] - d["eps"]) / (d["dsigma"] - d["sigma"]))
                (a1, a2), (b1, b2) = r(I), r(Pp)
                P(f"| {N} | {c} | {a1:.4f} | {b1:.4f} | {b1 - a1:+.4f} | {a2:.4f} | {b2:.4f} | {b2 - a2:+.4f} |")
        P()
        P("Excess discrepancy E = (rec − H)_Potts − (rec − H)_Ising of quantities in units ∂σ−σ = 1 (E = 0 if the reconstruction "
          "error is model independent and D_rec tracks H in both models):\n")
        P("| N | scheme | E[r1] | E[r2] | E[Δ_σ] | E[Δ_ε] |"); P("|---|---|---|---|---|---|")
        for N in Ns:
            try:
                IH = Bl.ising_H(N)
            except Exception:
                continue
            q = lambda d: np.array([(d["d2sigma"] - d["sigma"]), (d["deps"] - d["eps"]), d["sigma"], d["eps"]]) / (d["dsigma"] - d["sigma"])
            for c in ("C", "G"):
                e = (q(D[N][c]["dims"]) - q(D[N]["H"]["dims"])) - (q(Bl.ising_rec(N, c)[0]) - q(IH))
                P(f"| {N} | {c} | " + " | ".join(f"{x:+.4f}" for x in e) + " |")
        P()
        # scheme spread & sum|w|
        P("### Scheme spread and conditioning (|C − G|, T-calibrated)\n")
        P("| N | Σ|w| C | Σ|w| G | |C−G| σ Potts | Ising | |C−G| ε Potts | Ising | |C−G| (∂σ−σ) Potts | Ising |"); P("|---|---|---|---|---|---|---|---|---|")
        for N in Ns:
            try:
                IC, IG = Bl.ising_rec(N, "C")[0], Bl.ising_rec(N, "G")[0]
            except Exception:
                IC = IG = None
            C, G = D[N]["C"]["dims"], D[N]["G"]["dims"]
            sp = lambda a, b, k: abs(a[k] - b[k]) if k != "ds" else abs((a["dsigma"] - a["sigma"]) - (b["dsigma"] - b["sigma"]))
            P(f"| {N} | {D[N]['C']['sumabs']:.2f} | {D[N]['G']['sumabs']:.2f} | {sp(C, G, 'sigma'):.4f} | {f4(sp(IC, IG, 'sigma') if IC else None)} | "
              f"{sp(C, G, 'eps'):.4f} | {f4(sp(IC, IG, 'eps') if IC else None)} | {sp(C, G, 'ds'):.4f} | {f4(sp(IC, IG, 'ds') if IC else None)} |")
        P()
        # floor dependence
        if OFF:
            P("### Floor dependence (p_min = 1e-12 / 1e-14 / 1e-16)\n")
            P("| N | scheme | Δ_σ | Δ_ε | f_σσ*ε | f_σσσ | f_εεε |"); P("|---|---|---|---|---|---|---|")
            for N in sorted(OFF):
                for s in ("C", "G"):
                    fl = OFF[N]["floors"]; ks = ("1e-12", "1e-14", "1e-16")
                    P(f"| {N} | {s} | " + " / ".join(f"{fl[k][s]['dims']['sigma']:.4f}" for k in ks) + " | " +
                      " / ".join(f"{fl[k][s]['dims']['eps']:.4f}" for k in ks) + " | " +
                      " / ".join(f"{fl[k][s]['ope']['f_ssE']:.4f}" for k in ks) + " | " +
                      " / ".join(f"{fl[k][s]['ope']['f_sss']:.4f}" for k in ks) + " | " +
                      " / ".join(f"{fl[k][s]['ope']['f_EEE']:.4f}" for k in ks) + " |")
            P()
            P("### Stress tensor: hemisphere-generator projection\n")
            P("| N | scheme | F_T before | ∂²ε weight before | F_T after | ∂²ε weight after | F_d | f_σσ*T after | f_εεT after | H: f_σσ*T | f_εεT |")
            P("|---|---|---|---|---|---|---|---|---|---|---|")
            for N in sorted(OFF):
                t = OFF[N]["tproj"]
                for s in ("C", "G"):
                    P(f"| {N} | {s} | {t[s]['F_T_old']:.4f} | {t[s]['w_d2e_old']:.4f} | {t[s]['F_T']:.4f} | {t[s]['w_d2e']:.4f} | {t[s]['F_d']:.4f} | "
                      f"{t[s]['f_ssT']:.4f} | {t[s]['f_EET']:.4f} | {t['H']['f_ssT']:.4f} | {t['H']['f_EET']:.4f} |")
            P()
        open(os.path.join(HERE, "tables.md"), "w").write("\n".join(out))
        print("\n".join(out))

        # ---------------------------------------------------------------- cap-triple scan
        cs_path = os.path.join(HERE, "data", "capscan.json")
        if os.path.exists(cs_path):
            cs = json.load(open(cs_path)); out2 = []
            out2.append("### Cap-triple scan (units ∂σ−σ = 1; spread = max − min over (triple, scheme) with Σ|w| ≤ 60)\n")
            out2.append("| model | N | triples | set | spread Δ_σ | spread Δ_ε | spread Δ_T | spread ∂ε−ε | median Δ_σ | median Δ_ε |")
            out2.append("|---|---|---|---|---|---|---|---|---|---|")
            for key in sorted(cs, key=lambda k: (int(k.split("_")[1]), k)):
                model, N = key.split("_")
                for setname, filt in (("all", lambda r: True), ("caps ≥ 2", lambda r: min(r["caps"]) >= 2)):
                    rows_ = [r for r in cs[key] if filt(r)]
                    if len(rows_) < 2:
                        continue
                    A = {k: np.array([r[k] for r in rows_]) for k in ("sigma", "eps", "T", "depsm")}
                    out2.append(f"| {model} | {N} | {len(rows_)} | {setname} | " + " | ".join(f"{A[k].max() - A[k].min():.4f}" for k in A) +
                                f" | {np.median(A['sigma']):.4f} | {np.median(A['eps']):.4f} |")
            out2.append("")
            open(os.path.join(HERE, "tables.md"), "a").write("\n" + "\n".join(out2))
            print("\n".join(out2))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def potts_plugin():
    """3-state Potts plug-in for the fuzzy-sphere DMRG module (examples/mps_on.py, TeNPy 0.10, quantum env).

Everything model-specific that mps_on needs, in the format of twist/dmrg_twist.build_model:
  problem(N, q)        -> mode_m, charges, charge names, mods, terms, onsite, product-state occupation
  density_terms(...)   -> (k, k', coeff) lists of phi+_k phi_k' for the trial-space generators n^A_{l,m}
  jpm_terms(N, +-1)    -> J+ / J- bilinears (the M < 0 partners need explicit J-: no particle-hole parity at 1/3)
  conj_name(A)         -> generator label of C A C^-1 (C: phi_k -> phi_-k); C acts on the trial list as a permutation
  c_overlap(phi, psi)  -> <phi|C|psi> for two MPS (dense contraction; C is not Z3-neutral, so not an npc operator)
Chain: one fermion mode per site, site = ED mode k = 3a + t (orbital-major, a = m + s, t = Fourier colour), so a cap
of l orbitals is a bond at 3l from either end.  Conserved: N, 2Lz, Z3 (t mod 3).  C pairs q = 1 with q = 2.
Estimators and state labels are pdrec.NAMES / pdrec.PAIRS / pdrec.ratios (pure functions of the matrix elements).
Critical point: (V0, V1, h) = CRIT at every N, as in 2501.14320 (their h_c = 0.18 is our 0.36; their H is half ours).

[research file: eb_drec/examples/potts3/potts_plugin.py]
    """
    import os, sys
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/potts_plugin.py'))); sys.path.insert(0, HERE)
    FS = os.path.abspath(os.path.join(HERE, "..", "..", "..")); sys.path.insert(0, os.path.join(FS, "twist"))
    P = globals()['pengine']()   # was: import pengine as P
    _pengine = globals()['pengine'](); w3j = _pengine.w3j   # was: from pengine import w3j

    Q = 3
    CRIT = dict(V0=1.0, V1=0.2, h=0.36)
    NAMES_CHARGE = ["N", "2Lz", "Z3"]; MODS = [1, 1, Q]
    FL = P.flav(Q)


    def problem(N, q=0, V0=CRIT["V0"], V1=CRIT["V1"], h=CRIT["h"], shift=0.0):
        """shift: H -> H - shift, as an onsite -shift/N on every mode (N_e = N is fixed).  Excited-state DMRG needs
        shift > every targeted level, see excited_states()."""
        s = (N - 1) / 2
        mode_m = [a - s for a in range(N) for t in range(Q)]
        charges = [(1, 2 * a - (N - 1), t) for a in range(N) for t in range(Q)]
        terms = P.two_body_terms(N, Q, V0, V1)                 # v c+_k1 c+_k2 c_k3 c_k4 (all orderings), = pengine.build_H
        onsite = [(-h * (Q - 1) if t == 0 else h) - shift / N for a in range(N) for t in range(Q)]
        occ = [Q * a for a in range(N)]                        # one electron per orbital in phi_0: Lz = 0, Z3 = 0
        if q % Q:
            occ[0] = q % Q                                     # orbital 0 in colour q: Z3 = q
        return mode_m, charges, NAMES_CHARGE, MODS, terms, onsite, occ


    def density_terms(N, l, mm, A):
        """n^A_{l,mm} = sum coeff phi+_k phi_k' with the fs normalisation (identical to pengine.density_mode)."""
        s = (N - 1) / 2; A = FL[A] if isinstance(A, str) else A
        Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0); out = []
        for a1 in range(N):
            for a2 in range(N):
                m1, m2 = a1 - s, a2 - s
                if abs((m1 - m2) - mm) > 1e-9:
                    continue
                c = Nsl * (-1.0) ** (s - m1) * np.sqrt(2 * l + 1) * w3j(s, s, l, m1, -m2, -mm)
                if abs(c) < 1e-14:
                    continue
                for t in range(Q):
                    for tp in range(Q):
                        if A[t, tp] != 0.0:
                            out.append((Q * a1 + t, Q * a2 + tp, c * A[t, tp]))
        return out


    def jpm_terms(N, sign):
        s = (N - 1) / 2; out = []
        for a in range(N):
            m = a - s; b = a + sign
            if 0 <= b < N:
                amp = np.sqrt((s - sign * m) * (s + sign * m + 1))
                out += [(Q * b + t, Q * a + t, amp) for t in range(Q)]
        return out


    def conj_name(A):
        """C n^A C^-1 = n^{A^C}, A^C_{kk'} = A_{-k,-k'}."""
        if A in ("1", "x"):
            return A
        if A in ("z", "zb"):
            return {"z": "zb", "zb": "z"}[A]
        i, j = int(A[1]), int(A[2]); return f"E{(-i) % Q}{(-j) % Q}"


    # trial space of pdrec.build, as data: one-body n^{E_ij}_{L,0} psi0 (all nine E_ij, L <= 2); two-body
    # sum_m (-1)^(l1-l2) sqrt(2L+1) w3j(l1,l2,L,m,-m,0) n^a_{l1,m} n^b_{l2,-m} psi0, a,b in CH2, l1,l2,L <= 2,
    # (a,l1) <= (b,l2) in CHANS order; keep total charge 0 or 1 (q = 2 is C of q = 1); C-split q = 0 by conj_name.
    ONEB = [f"E{i}{j}" for i in range(Q) for j in range(Q)]
    CH2 = ("x", "z", "zb")
    CHANS = [(a, l) for l in range(3) for a in CH2]


    def c_overlap(phi, psi):
        """<phi|C|psi>: C swaps sites 3a+1 <-> 3a+2 with sign -1 when both are full (adjacent, so exactly pengine.cconj)."""
        L = phi.L; E = np.ones((1, 1)); sites = psi.sites
        T = lambda m, i: m.get_B(i, "A").transpose(["vL", "p", "vR"]).to_ndarray()
        i = 0
        while i < L:
            if i % Q == 1:
                f1, f2 = sites[i].state_index("full"), sites[i + 1].state_index("full")
                occ1, occ2 = {1 - f1: 0, f1: 1}, {1 - f2: 0, f2: 1}
                idx1, idx2 = {0: 1 - f1, 1: f1}, {0: 1 - f2, 1: f2}
                G = np.zeros((2, 2, 2, 2))                     # G[s1', s2', s1, s2] (bra indices first)
                for s1 in range(2):
                    for s2 in range(2):
                        n1, n2 = occ1[s1], occ2[s2]           # ket occupations; image: site i gets n2, i+1 gets n1
                        G[idx1[n2], idx2[n1], s1, s2] = -1.0 if (n1 and n2) else 1.0
                th = np.einsum("ab,bsc,ctd->astd", E, T(psi, i), T(psi, i + 1))
                th = np.einsum("uvst,astd->auvd", G, th)
                E = np.einsum("auvd,auc,cve->de", th, T(phi, i).conj(), T(phi, i + 1).conj()).T
                i += 2
            else:
                E = np.einsum("ab,bsc,asd->dc", E, T(psi, i), T(phi, i).conj())
                i += 1
        return float(np.real(E[0, 0])) * phi.norm * psi.norm


    def excited_states(model, occ, k, chi, sweeps=30, svd_min=1e-12, seed=0, rand_chi=32, max_E_err=1e-10):
        """Lowest k states in the sector of the product-state occupation `occ` (site = ED mode, see problem()).

        Two requirements, both found at N = 6:
          * The model must be built with problem(..., shift=c), c above every targeted level, so that all targeted
            energies are negative.  TeNPy imposes orthogonality by projecting H_eff -> P H_eff P, which has eigenvalue 0
            on the projected-out directions; when the next physical level is positive (q = 0 at N = 6: +0.238), the
            solver converges to that zero mode, the state collapses (E = 0, norm error 1.4-2.4) and the result is
            garbage.  A state with E >= 0 therefore raises.
          * Each excited search starts from a random superposition of the product state and up to five C-asymmetric
            variants (orbital a: phi_0 -> phi_1, orbital b: phi_0 -> phi_2, which keeps N, M and Z3).  From the C-even
            product state alone DMRG reaches C-odd states only through noise.  A random-unitary (TEBD) start does not
            help: neighbouring sites carry different conserved charges, so charge-conserving gates only add phases.
        Returns [(E, psi), ...] (energies of H - shift) in the order found."""
        from tenpy.networks.mps import MPS
        from tenpy.algorithms import dmrg
        sys.path.insert(0, os.path.join(FS, "eb_drec")); from mps_drec import lincomb
        sites = model.lat.mps_sites(); occ = set(occ); out = []
        params = dict(mixer=True, max_E_err=max_E_err, max_S_err=1e-7, min_sweeps=6, max_sweeps=sweeps, combine=True,
                      trunc_params=dict(chi_max=chi, svd_min=svd_min))
        full0 = [a for a in range(len(sites) // Q) if Q * a in occ and Q * a + 1 not in occ and Q * a + 2 not in occ]
        var = [occ]
        for a in full0:
            for b in full0:
                if a != b and len(var) < 6:
                    var.append((occ - {Q * a, Q * b}) | {Q * a + 1, Q * b + 2})
        prods = [MPS.from_product_state(sites, ["full" if i in o else "empty" for i in range(len(sites))], bc="finite") for o in var]
        for j in range(k):
            if j == 0:
                psi = prods[0].copy()
            else:
                c = np.random.default_rng(seed + j).normal(size=len(prods))
                psi = lincomb(prods, c, 4 * len(prods)); psi.canonical_form(); psi.norm = 1.0
            eng = dmrg.TwoSiteDMRGEngine(psi, model, params, orthogonal_to=[p for _, p in out])
            E, psi = eng.run()
            psi.canonical_form(); psi.norm = 1.0               # the projected sweeps can leave a norm error
            if E >= -1e-12:
                raise RuntimeError(f"state {j}: E = {E:.3e} >= 0 (zero mode of the projected H): increase shift")
            out.append((float(E), psi))
        return out
    return namespace(locals(), globals())


@section
def test_plugin():
    """Gate of potts_plugin against ED: k lowest energies per sector, C labels, orthogonality, MPO bond dimension.
usage: python -B test_plugin.py N [chi] [k0] [k1]   -> data/plugin_test_N{N}.json

[research file: eb_drec/examples/potts3/test_plugin.py]
    """
    import os, sys, time, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/test_plugin.py'))); sys.path.insert(0, HERE)
    PP = globals()['potts_plugin']()   # was: import potts_plugin as PP
    P = globals()['pengine']()   # was: import pengine as P
    _dmrg_twist = dmrg.dmrg_twist(); build_model, compress_mpo = _dmrg_twist.build_model, _dmrg_twist.compress_mpo   # was: from dmrg_twist import build_model, compress_mpo
    from tenpy.models.model import MPOModel
    from tenpy.networks.mps import MPS

    def main():
        N = int(sys.argv[1]); chi = int(sys.argv[2]) if len(sys.argv) > 2 else 300
        SHIFT = 10.0                                   # H -> H - SHIFT for the excited-state search (potts_plugin.excited_states)
        K = {0: int(sys.argv[3]) if len(sys.argv) > 3 else 6, 1: int(sys.argv[4]) if len(sys.argv) > 4 else 3}
        t0 = time.time(); out = {"N": N, "chi": chi, "shift": 10.0}; ed = {}
        for q in (0, 1):
            b = P.PBasis(N, P.M0(N), q, Q=3); H = P.build_H(b, 1.0, 0.2, 0.36)
            if b.dim <= 4000:
                e, v = np.linalg.eigh(H.toarray())
            else:
                import scipy.sparse.linalg as sla; e, v = sla.eigsh(H, k=K[q] + 4, which="SA", tol=1e-12); o = np.argsort(e); e, v = e[o], v[:, o]
            C = np.einsum("ij,ij->j", v[:, :K[q] + 2], P.cconj(b, b) @ v[:, :K[q] + 2]) if q == 0 else None
            ed[q] = (e[:K[q] + 2], C)
            print(f"ED q={q}: E {np.round(e[:K[q] + 2], 8)}" + (f" C {np.round(C, 6)}" if q == 0 else ""), flush=True)
        res = {}
        for q in (0, 1):
            mm, ch, nm, mods, terms, ons, occ = PP.problem(N, q, shift=SHIFT)
            model, order = build_model(mm, ch, nm, terms, ons, mods=mods)
            assert order == list(range(3 * N)), "site order must equal the ED mode order"
            Hc = compress_mpo(model.H_MPO); model = MPOModel(model.lat, Hc)
            prod = MPS.from_product_state(model.lat.mps_sites(), ["full" if i in set(occ) else "empty" for i in range(3 * N)], bc="finite")
            sts = PP.excited_states(model, occ, K[q], chi)
            Es = [e + SHIFT for e, _ in sts]; ps = [p for _, p in sts]
            ov = np.array([[abs(a.overlap(b)) for b in ps] for a in ps]); off = float(np.max(ov - np.diag(np.diag(ov))))
            w_prod = [float(abs(prod.overlap(p)) ** 2) for p in ps]
            Cs = [PP.c_overlap(p, p) for p in ps] if q == 0 else None
            dE = [float(a - b) for a, b in zip(sorted(Es), ed[q][0])]
            res[q] = dict(E=Es, dE=dE, C=Cs, C_ed=None if q else [float(c) for c in ed[0][1][:K[q]]], max_offdiag_overlap=off,
                          weight_on_product_state=w_prod, chi_MPO=int(max(Hc.chi)), chi_psi=[int(max(p.chi)) for p in ps])
            print(f"q={q}: E {np.round(Es, 8)}\n   dE vs ED (sorted) {np.array(dE)}\n   C {np.round(Cs, 8) if Cs else None}"
                  f"\n   max |<i|j>| {off:.1e}; |<prod|psi_j>|^2 {np.round(w_prod, 4)} ({time.time()-t0:.0f}s)", flush=True)
        out["res"] = res
        json.dump(out, open(os.path.join(HERE, "data", f"plugin_test_N{N}.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def potts_mps():
    """3-state Potts on the shared DMRG module examples/mps_on.py (D_rec + H side).  TeNPy 0.10, quantum env.

Registers CFGS['potts3'] / SPEC['potts3'] and replaces mps_on.raw_recipes by a copy with Z3 charges added mod 3 and the
exact trial space of pdrec.build (one-body: the nine E_ij; two-body: CHANS pairs (a,l1) <= (b,l2), n^a_{l1,m} n^b_{l2,-m}
psi0 with b applied first).  Sectors q = 0, 1, 2: q = 2 is the C image of q = 1 (the recipes are C-closed), which gives
f_sss = |<sigma*|n^z|sigma>| / |<sigma|n^z|0>| on both sides.
H states: pdrec.NAMES plus sigma*; their (q, M = L, index) in the DMRG sectors come from the ED labels at the same N
(state_N{N}.npz, or a direct ED for N <= 7), counting every state with L >= M of either C.  mps_on.h_side starts
every excited search from Chain.mixed_start (a random superposition of product states of the sector): from the C-even
product state DMRG reached C-odd levels only through noise (N = 6: the 4th M = 0 state came out C-odd after 30 sweeps).
h is fixed at 0.36 (data/hc_N{N}.json).
usage: python -B potts_mps.py N chi [chi_b]   -> data/pdrec_N{N}_mps{chi}.npz
       python -B potts_mps.py N chi [chi_b] --labels | --probe   (N without ED: label the L = 0 states first)

[research file: eb_drec/examples/potts3/potts_mps.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/potts_mps.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    MO = dmrg.mps_on()   # was: import mps_on as MO
    PP = globals()['potts_plugin']()   # was: import potts_plugin as PP
    P = globals()['pengine']()   # was: import pengine as P
    R = globals()['pdrec']()   # was: import pdrec as R

    FL = PP.FL


    def terms(N, h):
        mm, ch, nm, mods, two, ons, occ = PP.problem(N, 0, h=h)
        return dict(F=3, qf=[(0,), (1,), (2,)], cnames=["Z3"], cmods=[3], two=two, mu=np.asarray(ons, float))


    def ed_labels(N):
        f = os.path.join(HERE, "data", f"state_N{N}.npz")
        if os.path.exists(f):
            d = np.load(f)
            return {0: (d["H0_E"], d["H0_l"], d["H0_C"]), 1: (d["H1_E"], d["H1_l"], np.zeros(len(d["H1_E"]), int))}
        if N > 7:                                    # a direct ED here would be the full production ED (16.6M states at N = 12)
            raise RuntimeError(f"no ED labels at N = {N} (data/state_N{N}.npz); use potts_mps.py {N} chi --labels")
        S = R.Secs(N); out = {}
        for q, k in ((0, 20), (1, 14)):
            b = S(0, q); e, v = R.lowest(P.build_H(b, 1.0, 0.2, 0.36), k); ell, _ = R.ell_of(v, b, S(1, q))
            C = np.rint(np.einsum("ij,ij->j", v, P.cconj(b, b) @ v)).astype(int) if q == 0 else np.zeros(k, int)
            out[q] = (e, ell, C)
        return out


    TEMPLATE_N = 11      # ED level order of the L >= 1 H states: the same (q, M, k) at N = 8, 9, 10, 11


    def hstates_for(N):
        """(name, q, M, k, L, C) of the H states.  With ED vectors at this N: from the ED labels.  Without (N >= 12): the
        L = 0 states from data/labels_N{N}.json (label_states, measured on the DMRG states themselves); the L >= 1 states
        keep their N = 11 index, which h_side checks (C test with raise for q = 0; J- ladder ratio |J-v|/CS = 1 for L)."""
        if N > 7 and not os.path.exists(os.path.join(HERE, "data", f"state_N{N}.npz")):
            f = os.path.join(HERE, "data", f"labels_N{N}.json")
            if not os.path.exists(f):
                raise RuntimeError(f"no labels at N = {N}: run potts_mps.py {N} chi --labels first")
            lab = json.load(open(f))["assign"]
            return [(h[0], (lab[h[0]][0],), lab[h[0]][1], lab[h[0]][2], h[4], h[5]) if h[0] in lab else h
                    for h in hstates_for(TEMPLATE_N)]
        lab = ed_labels(N); out = []
        for nm, (qq, l, c, k) in R.NAMES.items():
            E, L, C = lab[qq]; order = list(np.argsort(E))
            cand = [i for i in order if L[i] == l and (qq == 1 or C[i] == c)]
            sec = [j for j in order if L[j] >= l]
            out.append((nm, (qq,), int(l), sec.index(cand[k]), int(l), int(c) if qq == 0 else 0))
        out.append(("sigma*", (2,), 0, 0, 0, 0))
        return out


    def spec(N):
        sp = spec_base(N); sp["hstates"] = hstates_for(N)
        return sp


    def spec_base(N):
        flav = {f"E{i}{j}": (FL[f"E{i}{j}"], ((i - j) % 3,)) for i in range(3) for j in range(3)}
        flav.update(x=(FL["x"], (0,)), z=(FL["z"], (1,)), zb=(FL["zb"], (2,)), y=(FL["E11"] - FL["E22"], (0,)))
        cmap = {nm: (PP.conj_name(nm), 1) for nm in flav if nm != "y"}; cmap["y"] = ("y", -1)
        probes = [("z0_01", "z", 0, 0, 1), ("x0_00", "x", 0, 0, 0), ("x0_11", "x", 0, 1, 1), ("z2_01", "z", 2, 0, 1),
                  ("x2_00", "x", 2, 0, 0), ("z0_12", "z", 0, 1, 2)]
        return dict(F=3, flav=flav, cmap=cmap, two=list(PP.CH2), skip_l0=[], Qs=[(0,), (1,), (2,)], qkey=lambda q: q[0],
                    probes=probes, hstates=[], c_even="x", c_odd="y", tune_states=[], criterion=None,
                    c_odd0="y",    # two-sided L = 0 C test in mps_on.h_side (y_00|0> != 0; one-sided let a 4.7e-4 C-odd pass)
                    # Gram ranks per (L, q, C), identical in ED at N = 6, 8, 9, 10, 11 (operator identities). At N = 10,
                    # chi = 1000 the MPS truncation lifted two null directions in each L = 1 block to 1e-6..2e-7 and the cutoff
                    # kept them (trial 34/35 vs ED 32/33), which moved D_rec dims by up to 0.055
                    ranks={(0, 0, -1): 1, (0, 0, 1): 8, (1, 0, -1): 5, (1, 0, 1): 5, (2, 0, -1): 3, (2, 0, 1): 10,
                           (0, 1, 0): 9, (1, 1, 0): 11, (2, 1, 0): 13, (0, 2, 0): 9, (1, 2, 0): 11, (2, 2, 0): 13})


    def raw_recipes_potts(sp):
        flav, cmap = sp["flav"], sp["cmap"]; Q0 = sp["Qs"][0]
        rec = [(0, Q0, [(1.0, ())], None)]
        for q in sp["Qs"]:
            for Lb in range(3):
                for nm in PP.ONEB:
                    if flav[nm][1] == q:
                        img = [(cmap[nm][1], ((cmap[nm][0], Lb, 0),))] if q == Q0 else None
                        rec.append((Lb, q, [(1.0, ((nm, Lb, 0),))], img))
        ch = PP.CHANS
        for i in range(len(ch)):
            for j in range(i, len(ch)):
                (a, l1), (b, l2) = ch[i], ch[j]
                q = ((flav[a][1][0] + flav[b][1][0]) % 3,)
                for Lb in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    terms_ = [(MO.cg(l1, l2, Lb, m), ((b, l2, -m), (a, l1, m))) for m in range(-min(l1, l2), min(l1, l2) + 1)]
                    terms_ = [t for t in terms_ if abs(t[0]) > 1e-14]
                    if not terms_:
                        continue
                    img = None
                    if q == Q0:
                        (a2, sa), (b2, sb) = cmap[a], cmap[b]
                        img = [(sa * sb * c, ((b2, l2, -m), (a2, l1, m))) for c, ((_, _, mm), (_, _, m)) in terms_]
                    rec.append((Lb, q, terms_, img))
        return rec


    MO.raw_recipes = raw_recipes_potts
    MO.CFGS["potts3"] = dict(folder="potts3", prefix="pdrec", terms=terms)

    def label_states(N, chi, chi_b, probe=False):
        """ED-free labels (N >= 12): DMRG states at M = 0, q = 0 (k = 0-5) and q = 1 (k = 0-3), pickled where MO.run finds
        them.  L from ||J+ v||^2 = L(L+1); for q = 0 the C-even test |<v|x_00|0>| (zero for a C-odd scalar).  The L = 0
        states are named in energy order: q = 0 C+ -> eps, eps'; q = 0 C- -> eps-; q = 1 -> sigma, sigma', sigma''.
        C is two-sided (|<v|x00|0>| vs |<v|y00|0>|, a factor 10 apart): at N = 10, chi = 1000 the C-odd eps- has
        |<v|x00|0>| = 4.7e-4 from truncation, which passes a one-sided 1e-4 test.
        probe: only the vacuum and the first q = 0 excited state (timing and memory).  -> data/labels_N{N}.json"""
        ch = MO.Chain("potts3", N, PP.CRIT["h"])
        sd = os.path.join(HERE, "data", f"mps_N{N}_chi{chi}"); os.makedirs(sd, exist_ok=True)
        MO.log(f"potts3 N={N} chi={chi} chi_b={chi_b} labels{' (probe)' if probe else ''}; MPO max bond {max(ch.H.H_MPO.chi)}")
        sp = spec_base(N); ks = {0: range(2), 1: range(0)} if probe else {0: range(6), 1: range(4)}
        sp["cmap"] = None              # no C test inside h_side here (placeholder C, mixed L); the test is done below
        sp["hstates"] = [(f"q{q}k{k}", (q,), 0, k, 0, 0) for q in (0, 1) for k in ks[q]]
        Hs = MO.h_side(ch, sp, chi, chi_b, sd)
        gs = Hs["q0k0"]["psi"]; Jp = ch.ladder_mpo(+1)
        x0 = MO.apply(ch.density_mpo(sp["flav"]["x"][0], 0, 0), gs, chi_b)          # C-even scalar on |0>
        y0 = MO.apply(ch.density_mpo(sp["flav"]["y"][0], 0, 0), gs, chi_b)          # C-odd scalar on |0>
        rows = {}
        for nm, h in Hs.items():
            w = MO.apply(Jp, h["psi"], chi_b); L2 = MO.ov(w, w); L = int(round((-1 + np.sqrt(1 + 4 * max(L2, 0))) / 2))
            ev, od = (abs(MO.ov(h["psi"], x0)), abs(MO.ov(h["psi"], y0))) if h["q"] == (0,) else (None, None)
            C = None if ev is None else (1 if ev > 10 * od else (-1 if od > 10 * ev else 0))     # 0 = undecided
            rows[nm] = dict(q=h["q"][0], k=int(nm.split("k")[1]), E=h["E"], L2=L2, L=L, ev=ev, od=od, C=C)
            MO.log(f"  {nm}: E={h['E']:.10f} ||J+v||^2 = {L2:.6f} (L = {L}) |<v|x00|0>| = {ev} |<v|y00|0>| = {od} C = {C}")
        for l in range(max(1, N // 2 - 3), N // 2 + 1):
            S2 = gs.get_SL(ch.F * l) ** 2
            MO.log(f"  cap {l}: Schmidt rank {len(S2)}, smallest S^2 {S2.min():.1e}, #S^2 > 1e-10: {(S2 > 1e-10).sum()}")
        if probe:
            return
        bad = [nm for nm, r in rows.items() if abs(r["L2"] - r["L"] * (r["L"] + 1)) > 0.05]
        l0 = lambda q, cond: [r["k"] for nm, r in sorted(rows.items(), key=lambda x: x[1]["E"])
                              if r["q"] == q and r["L"] == 0 and r["k"] > 0 and cond(r)]
        cp, cm, s1 = l0(0, lambda r: r["C"] == 1), l0(0, lambda r: r["C"] == -1), [0] + l0(1, lambda r: True)
        bad += [nm for nm, r in rows.items() if r["q"] == 0 and r["k"] > 0 and r["L"] == 0 and r["C"] == 0]
        rows["q1k0"]["L"] == 0 or bad.append("q1k0 not L = 0")
        if bad or len(cp) < 2 or len(cm) < 1 or len(s1) < 3:
            json.dump(dict(rows=rows), open(os.path.join(HERE, "data", f"labels_N{N}_FAILED.json"), "w"), indent=1)
            raise RuntimeError(f"labels incomplete at N = {N}: mixed {bad}, C+ L=0 {cp}, C- L=0 {cm}, q=1 L=0 {s1}")
        assign = {"eps": (0, 0, cp[0]), "eps'": (0, 0, cp[1]), "eps-": (0, 0, cm[0]),
                  "sigma": (1, 0, s1[0]), "sigma'": (1, 0, s1[1]), "sigma''": (1, 0, s1[2])}
        json.dump(dict(N=N, chi=chi, assign=assign, rows=rows), open(os.path.join(HERE, "data", f"labels_N{N}.json"), "w"), indent=1)
        MO.log(f"labels: {assign}")

    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        chi_b = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else chi
        if "--labels" in sys.argv or "--probe" in sys.argv:
            label_states(N, chi, chi_b, probe="--probe" in sys.argv); sys.exit(0)
        hc = os.path.join(HERE, "data", f"hc_N{N}.json")
        if not os.path.exists(hc):
            json.dump({"h_c": PP.CRIT["h"], "note": "fixed at the 2501.14320 point (their h_c = 0.18)"}, open(hc, "w"))
        MO.SPEC["potts3"] = lambda: spec(N)
        print("hstates:", spec(N)["hstates"], flush=True)
        MO.run("potts3", N, chi, chi_b)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def potts_mps_analyze():
    """D_rec, fidelities and OPE ratios from data/pdrec_N{N}_mps{chi}.npz (examples/mps_on.py output) in the pdrec conventions,
and the gate against ED (data/drec_N{N}.json at floor 1e-14, else data/drec_N{N}_f{floor}.json) where ED exists; the H column
is also compared with 2501.14320 (make_tables.PAPER) at the same N.  usage: python -B potts_mps_analyze.py N chi [floor] [chi_b]   (chi_b != chi reads the _b{chi_b} run)
-> data/mps_gate_N{N}_chi{chi}[_f{floor}].json (with ED) or data/mps_N{N}_chi{chi}[_f{floor}].json (without)

[research file: eb_drec/examples/potts3/potts_mps_analyze.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/potts_mps_analyze.py'))); sys.path.insert(0, HERE)
    R = globals()['pdrec']()   # was: import pdrec as R

    NAMES = dict(R.NAMES); NAMES["sigma*"] = (2, 0, 0, 0)
    DK = ("sigma", "dsigma", "d2sigma", "sigma'", "eps", "deps", "eps'", "d2eps")
    OK = ("f_ssE", "f_sss", "f_ssE[nx]", "f_EEE", "f_ssT", "f_EET")
    # 2501.14320 (V1 = 0.2, h_c = 0.18), Table I / III as in make_tables.PAPER (not imported: make_tables writes tables.md on import)
    PAPER = {"sigma": {8: .5293, 9: .5325, 10: .5353, 11: .5378, 12: .5401, 13: .5421, 14: .5439},
             "sigma'": {8: 1.5146, 9: 1.5343, 10: 1.5509, 11: 1.5648, 12: 1.5767, 13: 1.5869, 14: 1.5957},
             "eps": {8: 1.1746, 9: 1.1732, 10: 1.1714, 11: 1.1693, 12: 1.1671, 13: 1.1647, 14: 1.1622},
             "eps'": {8: 2.6573, 9: 2.6845, 10: 2.7050, 11: 2.7205, 12: 2.7321, 13: 2.7406, 14: 2.7468}}


    def rec(z, N, cc, cd, floor, vac):
        w = R.lam(cc, N, cd); st = {}
        for qi in range(3):
            D = sum(wi * z[f"kbar_{l}_{floor:g}_Q{qi}"] for l, wi in zip(cc, w)); L, C = z[f"L_Q{qi}"], z[f"C_Q{qi}"]
            n = len(L); E = np.zeros(n); U = np.zeros((n, n)); iv = None
            for key in sorted(set(zip(L.tolist(), C.tolist()))):
                ii = np.nonzero((L == key[0]) & (C == key[1]))[0]; Dk = D[np.ix_(ii, ii)]
                if vac and qi == 0 and key == (0, 1):
                    a = z["u0"][ii]; a = a / np.linalg.norm(a); Pr = np.eye(len(ii)) - np.outer(a, a)
                    e, X = np.linalg.eigh(Pr @ Dk @ Pr + 1e6 * np.outer(a, a)); X[:, -1] = a; e[-1] = a @ Dk @ a; iv = int(ii[-1])
                else:
                    e, X = np.linalg.eigh(Dk)
                E[ii] = e; U[np.ix_(ii, ii)] = X
            st[qi] = dict(E=E, L=L, C=C, U=U, vac=iv)
        out = {}
        for nm, (qq, l, c, k) in NAMES.items():
            s = st[qq]; idx = [i for i in np.argsort(s["E"]) if s["L"][i] == l and (qq != 0 or s["C"][i] == c)]
            if s["vac"] is not None and (qq, l, c) == (0, 0, 1):
                idx = [s["vac"]] + [i for i in idx if i != s["vac"]]
            if k < len(idx):
                out[nm] = (qq, s["U"][:, idx[k]], float(s["E"][idx[k]]))
        return out, w


    def dims(sts):
        E0, T = sts["0"][2], sts["T"][2]
        return {k: 3 * (x[2] - E0) / (T - E0) for k, x in sts.items()}


    def me_rec(z, sts, var):
        me = {}
        for pn, prs in R.PAIRS.items():
            M = z[f"pB_{pn}"]
            for a, b in prs:
                if a in sts and b in sts:
                    me[(var, pn, a, b)] = float(sts[a][1] @ M @ sts[b][1])
        me[(var, "sss")] = float(sts["sigma*"][1] @ z["pB_z0_12"] @ sts["sigma"][1])
        return me


    def me_H(z):
        nm = {qi: list(z[f"names_Q{qi}"]) for qi in range(3)}; me = {}
        sec = {"z0_01": (0, 1), "x0_00": (0, 0), "x0_11": (1, 1), "z2_01": (0, 1), "x2_00": (0, 0), "z0_12": (1, 2)}
        for pn, (qf, qt) in sec.items():
            P = z[f"pH_{pn}"]
            prs = R.PAIRS.get(pn, []) + ([("sigma*", "sigma")] if pn == "z0_12" else [])
            for a, b in prs:
                if a in nm[qt] and b in nm[qf]:
                    me[("H", pn, a, b)] = float(P[nm[qt].index(a), nm[qf].index(b)])
        me[("H", "sss")] = me[("H", "z0_12", "sigma*", "sigma")]
        return me


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2]); floor = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-14
        chi_b = int(sys.argv[4]) if len(sys.argv) > 4 else chi; btag = "" if chi_b == chi else f"_b{chi_b}"
        z = np.load(os.path.join(HERE, "data", f"pdrec_N{N}_mps{chi}{btag}.npz"), allow_pickle=True)
        ftag = "" if floor == 1e-14 else f"_f{floor:g}"                  # ED at the same floor (pdrec.py with EB_FLOOR)
        edf = os.path.join(HERE, "data", f"drec_N{N}{ftag}.json"); ed = json.load(open(edf)) if os.path.exists(edf) else None
        PM = globals()['potts_mps']()   # was: import potts_mps as PM
        E0_ed = float(np.min(PM.ed_labels(N)[0][0])) if ed else None
        res = {"N": N, "chi": chi, "floor": floor, "E0": float(z["E0"]), "E0_ED": E0_ed, "trial": [int(len(z[f"L_Q{i}"])) for i in range(3)],
               "trunc": json.loads(str(z["trunc"])), "ladder": json.loads(str(z["ladder"])), "gram_gaps": json.loads(str(z["gram_gaps"])),
               "rhospec_min": {str(l): float(z[f"rhospec_{l}"].min()) for l in z["caps"]}}
        eH = {qi: dict(zip(list(z[f"names_Q{qi}"]), z[f"eH_Q{qi}"])) for qi in range(3)}
        allE = {k: v for d in eH.values() for k, v in d.items()}
        dH = {k: 3 * (allE[k] - allE["0"]) / (allE["T"] - allE["0"]) for k in allE}
        res["H"] = dict(dims=dH, ope=R.ratios(me_H(z), "H"))
        for s, (cc, cd) in R.combos_for(N).items():
            for vac in (False, True):
                key = s + ("_vac" if vac else ""); sts, w = rec(z, N, cc, cd, floor, vac)
                fid = {}
                for k, (qq, x, _) in sts.items():
                    names = list(z[f"names_Q{qq}"])
                    if k in names:
                        fid[k] = float((x @ z[f"ovH_Q{qq}"][:, names.index(k)]) ** 2)
                res[key] = dict(dims=dims(sts), fid=fid, ope=R.ratios(me_rec(z, sts, key), key), w=w.tolist())
        res["H_vs_2501"] = {k: res["H"]["dims"][k] - v[N] for k, v in PAPER.items() if N in v and k in res["H"]["dims"]}
        if ed is None:
            json.dump(res, open(os.path.join(HERE, "data", f"mps_N{N}_chi{chi}{btag}{ftag}.json"), "w"), indent=1)
            print(f"N={N} chi={chi} floor={floor:g}: E0 {res['E0']:.10f}; trial sizes {res['trial']}; no ED")
            print("  H - 2501.14320: " + " ".join(f"{k} {v:+.1e}" for k, v in res["H_vs_2501"].items()))
            for key in ("H", "C", "G", "C_vac", "G_vac"):
                print(f"  {key:6s} " + " ".join(f"{k}={res[key]['dims'][k]:.4f}" for k in DK + ("eps-", "v-") if k in res[key]["dims"]))
                print(f"  {'':6s} " + " ".join(f"{k}={v:.4f}" for k, v in res[key]["ope"].items()))
                if "fid" in res[key]:
                    print(f"  {'':6s} fid " + " ".join(f"{k}={v:.4f}" for k, v in res[key]["fid"].items()))
            return
        # gate against ED
        gate = {}
        for key in ("H", "C", "G", "C_vac", "G_vac"):
            dd = {k: res[key]["dims"][k] - ed[key]["dims"][k] for k in DK if k in res[key]["dims"] and k in ed[key]["dims"]}
            do = {k: res[key]["ope"][k] / ed[key]["ope"][k] - 1 for k in OK if k in res[key]["ope"] and k in ed[key]["ope"]}
            g = dict(max_ddim=max(abs(v) for v in dd.values()), max_rel_ope=max(abs(v) for v in do.values()), ddim=dd, rel_ope=do)
            if key != "H":
                df = {k: res[key]["fid"][k] - ed[key]["fid"][k] for k in res[key]["fid"] if k in ed[key]["fid"]}
                g["max_dfid"] = max(abs(v) for v in df.values()); g["dfid"] = df
            gate[key] = g
        res["gate"] = gate
        json.dump(res, open(os.path.join(HERE, "data", f"mps_gate_N{N}_chi{chi}{btag}{ftag}.json"), "w"), indent=1)
        print(f"N={N} chi={chi}: E0 DMRG {res['E0']:.10f} ED {E0_ed:.10f} (diff {res['E0']-E0_ed:.1e}); trial sizes {res['trial']} (ED {ed['trial']})")
        for key, g in gate.items():
            print(f"  {key:6s} max|d dim| {g['max_ddim']:.1e} ({max(g['ddim'], key=lambda k: abs(g['ddim'][k]))})  "
                  f"max rel OPE {g['max_rel_ope']:.1e} ({max(g['rel_ope'], key=lambda k: abs(g['rel_ope'][k]))})"
                  + (f"  max|d fid| {g['max_dfid']:.1e}" if "max_dfid" in g else ""))

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def potts_mps_reassemble():
    """Re-run only mps_on.assemble on a finished potts_mps.py run (no MPS loaded): raw D-side data from
data/mps_N{N}_chi{chi}/drec_raw.pkl, H-state energies/L/C from the saved npz; the H probes (pH_*) and metadata are copied.
Used when the orthonormalisation changes (here: the fixed Gram ranks in potts_mps.spec).  The old npz is kept as *_prev.npz.
usage: python -B potts_mps_reassemble.py N chi

[research file: eb_drec/examples/potts3/potts_mps_reassemble.py]
    """
    import os, sys, pickle, shutil
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/potts3/potts_mps_reassemble.py')))
    sys.path.insert(0, HERE)
    PM = globals()['potts_mps']()   # was: import potts_mps as PM
    MO = PM.MO

    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        path = os.path.join(HERE, "data", f"pdrec_N{N}_mps{chi}.npz")
        old = dict(np.load(path, allow_pickle=True))
        sp = PM.spec(N)
        D = pickle.load(open(os.path.join(HERE, "data", f"mps_N{N}_chi{chi}", "drec_raw.pkl"), "rb"))
        Hs = {}
        for qi, q in enumerate(sp["Qs"]):
            for nm, E, L, C in zip(old[f"names_Q{qi}"], old[f"eH_Q{qi}"], old[f"LH_Q{qi}"], old[f"CH_Q{qi}"]):
                Hs[str(nm)] = dict(E=float(E), L=int(L), C=None if C is None else C, q=q)
        caps = [int(c) for c in old["caps"]]
        out = MO.assemble(None, sp, *D, Hs, caps, float(old["cuts"][0]), float(old["cuts"][1]))
        for k, v in old.items():
            if k not in out:
                out[k] = v
        shutil.copy(path, path.replace(".npz", "_prev.npz"))
        np.savez(path, **out)
        print("trial sizes", [len(out[f"L_Q{i}"]) for i in range(len(sp["Qs"]))])

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_potts_mps_analyse():
    """Scheme F for the Potts DMRG runs: analysis of full_modular/on_mps/potts3/data/pdrec_N{N}_mps{chi}[_b{chi_b}].npz
(written by fm_on_mps.py potts3, which adds the complement cap N - l_F to the production D side).

Same states, probes and estimators as ../examples/potts3/potts_mps_analyze.py (its rec, me_rec, me_H are reused);
scheme F = ((l_F, N - l_F), ("F",)) with weights (1/Vhat, -1/Vhat) enters pdrec.combos_for next to C and G.
Checks: C and G against the production analysis (data/mps_N{N}_chi{chi}[_b]_f{floor}.json, or mps_gate_* where ED
exists); the vacuum residual of Khat; at N = 10 the F entries against exact diagonalization (full_modular/data/
fm_potts_N10.json at the same floor).
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_potts_mps_analyse.py N chi [chi_b]
       -> full_modular/data/fm_potts_mps_N{N}_chi{chi}[_b{chi_b}].json

[research file: eb_drec/full_modular/fm_potts_mps_analyse.py]
    """
    import os, sys, json
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_potts_mps_analyse.py')))
    EB = os.path.dirname(HERE)
    PD = os.path.join(EB, "examples", "potts3")
    sys.path.insert(0, PD); sys.path.insert(0, HERE)
    PA = globals()['potts_mps_analyze']()   # was: import potts_mps_analyze as PA
    _fm_drec = bootstrap.fm_drec(); geo_hat = _fm_drec.geo_hat   # was: from fm_drec import geo_hat
    R = PA.R


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi; btag = "" if chi_b == chi else f"_b{chi_b}"
        h = N // 2; lF = h - 1 if N % 2 == 0 else h; cF = N - lF; Vh = geo_hat(lF, N)["V"]
        z = np.load(os.path.join(HERE, "on_mps", "potts3", "data", f"pdrec_N{N}_mps{chi}{btag}.npz"), allow_pickle=True)
        assert cF in z["caps"].tolist() or any(k.startswith(f"kbar_{cF}_") for k in z.files), "no complement cap in this file"
        lam0, combos0 = R.lam, R.combos_for
        R.lam = lambda cc, n, cd: np.array([1 / Vh, -1 / Vh]) if tuple(cd) == ("F",) else lam0(cc, n, cd)
        R.combos_for = lambda n: dict(combos0(n), F=((lF, cF), ("F",)))
        res = {"N": N, "chi": chi, "chi_b": chi_b, "lF": lF, "cF": cF, "Vhat": Vh, "E0": float(z["E0"])}
        eH = {qi: dict(zip(list(z[f"names_Q{qi}"]), z[f"eH_Q{qi}"])) for qi in range(3)}
        allE = {k: v for d in eH.values() for k, v in d.items()}
        dH = {k: 3 * (allE[k] - allE["0"]) / (allE["T"] - allE["0"]) for k in allE}
        ed = os.path.join(HERE, "data", f"fm_potts_N{N}.json"); ed = json.load(open(ed)) if os.path.exists(ed) else None
        for floor in (1e-10, 1e-14):
            r = {"H": dict(dims=dH, ope=R.ratios(PA.me_H(z), "H"))}
            for s, (cc, cd) in R.combos_for(N).items():
                for vac in (False, True):
                    key = s + ("_vac" if vac else ""); sts, w = PA.rec(z, N, cc, cd, floor, vac)
                    fid = {}
                    for k, (qq, x, _) in sts.items():
                        names = list(z[f"names_Q{qq}"])
                        if k in names:
                            fid[k] = float((x @ z[f"ovH_Q{qq}"][:, names.index(k)]) ** 2)
                    r[key] = dict(dims=PA.dims(sts), fid=fid, ope=R.ratios(PA.me_rec(z, sts, key), key), w=list(map(float, w)))
            Dh = (z[f"kbar_{lF}_{floor:g}_Q0"] - z[f"kbar_{cF}_{floor:g}_Q0"]) / Vh; u0 = z["u0"]
            r["F"]["vac_residual"] = float(np.linalg.norm(Dh @ u0) / (np.linalg.norm(Dh, 2) * np.linalg.norm(u0)))
            ftag = "" if floor == 1e-14 else f"_f{floor:g}"
            for nm in (f"mps_N{N}_chi{chi}{btag}{ftag}.json", f"mps_gate_N{N}_chi{chi}{btag}{ftag}.json"):
                p = os.path.join(PD, "data", nm)
                if os.path.exists(p):
                    P = json.load(open(p))
                    r["check_CG_vs_production"] = max(abs(r[s]["ope"][k] - P[s]["ope"][k]) for s in ("C", "G")
                                                      for k in P[s]["ope"] if k in r[s]["ope"])
                    r["check_source"] = nm
            if ed is not None and f"{floor:g}" in ed:
                E = ed[f"{floor:g}"]["F"]["ope"]
                r["check_F_vs_ED"] = {k: r["F"]["ope"][k] - E[k] for k in E if k in r["F"]["ope"]}
            res[f"{floor:g}"] = r
            print(f"Potts N={N} chi={chi}{btag} floor {floor:g}: F vacuum residual {r['F']['vac_residual']:.1e}, "
                  f"C/G vs production {r.get('check_CG_vs_production', 'n/a')} ({r.get('check_source', '-')})")
            if "check_F_vs_ED" in r:
                print("  F (DMRG) - F (ED): " + " ".join(f"{k} {v:+.1e}" for k, v in r["check_F_vs_ED"].items()))
            keys = ("f_ssE", "f_sss", "f_s'sE", "f_ssT", "f_EET")
            print(f"  {'':5s} " + " ".join(f"{k:>8s}" for k in keys))
            for s in ("H", "C", "G", "F"):
                print(f"  {s:5s} " + " ".join(f"{r[s]['ope'].get(k, float('nan')):8.4f}" for k in keys)
                      + ("" if s == "H" else "   fid " + " ".join(f"{k}:{v:.4f}" for k, v in r[s]["fid"].items()
                                                                  if k in ("sigma", "eps", "sigma'", "T"))))
        R.lam, R.combos_for = lam0, combos0
        path = os.path.join(HERE, "data", f"fm_potts_mps_N{N}_chi{chi}{btag}.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        print("->", os.path.relpath(path, EB))

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


STEPS = {'mps_on': dmrg.mps_on,
         'fm_on_mps': dmrg.fm_on_mps,
         'pspec': pspec,
         'pdrec': pdrec,
         'offline': offline,
         'trunc_test': trunc_test,
         'es_counts_potts': es_counts_potts,
         'fm_potts': fm_potts,
         'baseline': baseline,
         'ising_odd': ising_odd,
         'val_q2': val_q2,
         'test_q2': test_q2,
         'capscan': capscan,
         'control_E': control_E,
         'control_line': control_line,
         'control_o2': control_o2,
         'make_tables': make_tables,
         'test_plugin': test_plugin,
         'potts_mps': potts_mps,
         'potts_mps_analyze': potts_mps_analyze,
         'potts_mps_reassemble': potts_mps_reassemble,
         'fm_potts_mps_analyse': fm_potts_mps_analyse}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
