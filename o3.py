"""The 3d O(3) Wilson-Fisher CFT: OPE coefficients of the vector phi, the singlet s, the symmetric tensor t, the
current and the stress tensor from the ground state.

The model is the O(3) member of the fuzzy-sphere O(N) family of Guo et al. (config o3wf: four flavours, U = 0.264),
tuned to its critical point at each size (h_c from the defect project's on_results). o3core builds the sectors and
operators, o3_drec the cap modular Hamiltonians, trial space and schemes C, G with the estimators (f_phiphis,
f_phiphit with the vector and tensor densities, f_ttT, ...), fm_o3 adds scheme F, o3_tproj / o3_tsel / fm_o3_desc
remove d^2 s from the reconstructed stress tensor and select the primary combination on the Hamiltonian side. DMRG
covers N = 9 and 10 (o3_dmrg9; mps_on with the o3_mps plug-in; o3_mps_analyze, o3_casimir, o3_hcheck;
fm_on_mps and fm_o3_mps_analyze for scheme F).

Steps: o3_drec N, o3_tproj N, o3_tsel N, fm_o3 N, fm_o3_desc N, es_counts_o3 N..., test_core [N];
DMRG: o3_dmrg9, o3_mps N chi, o3_mps_analyze N chi [chi_b], o3_casimir N chi, o3_hcheck N chi,
fm_on_mps o3wf N chi [chi_b], fm_o3_mps_analyze N chi [chi_b]; tables: make_tables N..., make_tsel_tables N...,
make_ttable N.... All in the quantum environment (numba, TeNPy).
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
def o3core():
    """O(3) Wilson-Fisher fuzzy sphere (Guo-Zhou-Wei-He, twist/onmodel.py config 'o3wf') in an orbital-major basis.

Flavours in the charge basis of onmodel (pair (1,2) diagonalised): f = 0 psi_0 (O(3) singlet), 1 psi_+ (Q=+1),
2 psi_- (Q=-1), 3 psi_3 (unpaired, Z2 parity P3).  psi_1 = (psi_+ + psi_-)/sqrt2, psi_2 = i(psi_+ - psi_-)/sqrt2.
Mode k = 4a + f (a = m + s), so a polar cap of the top l orbitals is the top 4l bits (no Jordan-Wigner reordering).
The two-body terms are onmodel.build_terms, relabelled from its flavour-major modes.

Exact labels per sector: N_e = N, M = sum a n_a (L_z = M - s N), Q = n_+ - n_-, P3 = (-1)^{n_3}.
Within Q = 0 the reflection psi_2 -> -psi_2 (C: psi_+ <-> psi_-) is a further Z2.
O(3) content (j = SO(3) spin, eta = det parity):  P3 = eta (-1)^Q, and at Q = 0, C = eta (-1)^j.
  (Q0,P3+,C+): singlets (j0) and m=0 parts of j=2 (t), j=4 ...;  (Q0,P3+,C-): J_12 (j1, eta+);
  (Q0,P3-,C+): phi_3 (j1, eta-);  (Q2,P3+): t_{++} highest weight.
O(3) raising J+ = sqrt2 sum_a (c+_{a3} c_{a-} - c+_{a+} c_{a3}): (Q,P3) -> (Q+1,-P3); at Q=0, |J+ psi|^2 = j(j+1).

[research file: eb_drec/examples/o3_wf/o3core.py]
    """
    import os, sys, json
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3core.py')))
    FS = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
    sys.path.insert(0, FS); sys.path.insert(0, os.path.join(FS, 'twist'))
    OM = fuzzy.onmodel()   # was: import onmodel as OM
    _fs_fockfast = fuzzy; popcount, ONE, apply_ladder_vec = _fs_fockfast.popcount, _fs_fockfast.ONE, _fs_fockfast.apply_ladder_vec   # was: from fs.fockfast import popcount, ONE, apply_ladder_vec
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    CFG = dict(model='wf', Nv=3, U=0.264, pairs=[(1, 2)], twist=[1])
    QF = np.array([0, 1, -1, 0])                            # charge of flavour f
    F = 4


    def h_crit(N):
        p = os.path.join(FS, 'twist', 'on_results', f'o3wf_N{N}.json')
        return json.load(open(p))['h_c']


    # ------------------------------------------------------------------------------------------ basis
    def enumerate_sector(N, M, Q, p3, ne=None):
        """Bitmasks (mode 4a+f) with ne electrons, sum a n_a = M, n_+ - n_- = Q, (-1)^{n_3} = p3."""
        ne = N if ne is None else ne
        pats = []
        for b in range(16):
            n = bin(b).count('1'); q = ((b >> 1) & 1) - ((b >> 2) & 1); t = (b >> 3) & 1
            pats.append((b, n, q, t))
        cur = {(0, 0, 0, 0): np.zeros(1, np.int64)}
        for a in range(N):
            rem = N - 1 - a
            nxt = {}
            for (n, m, q, t), arr in cur.items():
                for (b, dn, dq, dt) in pats:
                    n2, m2 = n + dn, m + a * dn
                    if n2 > ne or m2 > M:
                        continue
                    need = ne - n2
                    if need > 4 * rem:
                        continue
                    # min / max of sum a over `need` particles in orbitals a+1..N-1 (<= 4 per orbital)
                    lo = hi = 0; left = need
                    for o in range(a + 1, N):
                        tk = min(4, left); lo += tk * o; left -= tk
                        if not left: break
                    left = need
                    for o in range(N - 1, a, -1):
                        tk = min(4, left); hi += tk * o; left -= tk
                        if not left: break
                    if m2 + lo > M or m2 + hi < M:
                        continue
                    if abs(q + dq - Q) > need:
                        continue
                    key = (n2, m2, q + dq, (t + dt) & 1)
                    nxt.setdefault(key, []).append(arr + np.int64(b << (4 * a)))
            cur = {k: (v[0] if len(v) == 1 else np.concatenate(v)) for k, v in nxt.items()}
        out = cur.get((ne, M, Q, 0 if p3 > 0 else 1), np.zeros(0, np.int64))
        out.sort()
        return out


    class Sector:
        def __init__(self, N, dM, Q, p3):
            self.N, self.s = N, (N - 1) / 2
            self.M = N * (N - 1) // 2 + dM
            self.dM, self.Q, self.p3 = dM, Q, p3
            self.states = enumerate_sector(N, self.M, Q, p3)
            self.dim = len(self.states)
            self.nmodes = 4 * N

        def lookup(self, masks, valid=None):
            pos = np.searchsorted(self.states, masks)
            pc = np.clip(pos, 0, max(self.dim - 1, 0))
            found = (pos < self.dim) & (self.states[pc] == masks)
            if valid is not None:
                found &= valid
            return pc, found


    class Sectors(dict):
        """Lazy cache of sectors keyed (dM, Q, p3)."""

        def __init__(self, N):
            super().__init__(); self.N = N

        def __missing__(self, key):
            s = Sector(self.N, *key); self[key] = s; return s


    # ------------------------------------------------------------------------------------------ operators
    def onebody(b_from, b_to, pairs):
        """sum coef c+_{k1} c_{k2} over pairs (k1, k2, coef), sparse (b_to.dim x b_from.dim)."""
        st = b_from.states
        col = np.arange(b_from.dim, dtype=np.int64)
        R, C, V = [], [], []
        for (k1, k2, coef) in pairs:
            if coef == 0:
                continue
            new, sgn, alive = apply_ladder_vec(st, [('d', k1), ('c', k2)])
            if not alive.any():
                continue
            idx, found = b_to.lookup(new, alive)
            if not found.any():
                continue
            R.append(idx[found]); C.append(col[found]); V.append(coef * sgn[found].astype(float))
        if not R:
            return sp.csr_matrix((b_to.dim, b_from.dim))
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                             shape=(b_to.dim, b_from.dim))


    def density_pairs(N, l, mm, A):
        """n^A_{l,mm} = sum c(m1,m2) c+_{m1,f} A_{ff'} c_{m2,f'} (fs.opsfast convention), A real 4x4 (charge basis)."""
        s = (N - 1) / 2
        Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0)
        out = []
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
                        if A[f, g] != 0:
                            out.append((4 * a1 + f, 4 * a2 + g, c * A[f, g]))
        return out


    def density(b_from, b_to, l, mm, A):
        return onebody(b_from, b_to, density_pairs(b_from.N, l, mm, A))


    def jplus(b_from, b_to):
        """orbital L_+ (M -> M+1)."""
        s = b_from.s
        pairs = [(4 * (a + 1) + f, 4 * a + f, float(np.sqrt((s - (a - s)) * (s + (a - s) + 1))))
                 for a in range(b_from.N - 1) for f in range(F)]
        return onebody(b_from, b_to, pairs)


    def jminus(b_from, b_to):
        return jplus(b_to, b_from).T.tocsr()


    def o3_raise(b_from, b_to):
        """J+ = G_23 + i G_31 = sqrt2 sum_a (c+_{a3} c_{a-} - c+_{a+} c_{a3}), (Q,P3) -> (Q+1,-P3)."""
        r2 = np.sqrt(2)
        pairs = [(4 * a + 1, 4 * a + 3, -r2) for a in range(b_from.N)] + [(4 * a + 3, 4 * a + 2, r2) for a in range(b_from.N)]
        return onebody(b_from, b_to, pairs)


    def cflip_vec(b, v):
        """C (psi_+ <-> psi_-) on a Q = 0 sector vector: swap bits 4a+1 <-> 4a+2, sign (-1)^{#a with both}."""
        st = b.states
        m1 = np.int64(sum(1 << (4 * a + 1) for a in range(b.N)))
        m2 = np.int64(sum(1 << (4 * a + 2) for a in range(b.N)))
        x1, x2 = st & m1, st & m2
        new = (st & ~(m1 | m2)) | (x1 << ONE) | (x2 >> ONE)
        both = popcount((x1 << ONE) & x2)
        sgn = 1 - 2 * (both & 1)
        idx, found = b.lookup(new)
        assert found.all()
        out = np.zeros_like(v)
        out[idx] = sgn[:, None] * v if v.ndim == 2 else sgn * v
        return out


    # ------------------------------------------------------------------------------------------ flavour matrices
    def E(f, g):
        A = np.zeros((F, F)); A[f, g] = 1.0; return A


    def charge_of(A):
        q = {int(QF[f] - QF[g]) for f in range(F) for g in range(F) if A[f, g] != 0}
        assert len(q) == 1, q
        return q.pop()


    def p3_of(A):
        p = {(-1) ** (int(f == 3) + int(g == 3)) for f in range(F) for g in range(F) if A[f, g] != 0}
        assert len(p) == 1, p
        return p.pop()


    def two_body_flavours():
        """O(3)-closed real charge-basis set: singlet E00, vector X (psi_0^+ psi_a + h.c.), sym-traceless S."""
        out = {'s0': E(0, 0),
               'X0': E(0, 3) + E(3, 0),                     # X_3
               'X+': E(1, 0) + E(0, 2),                     # raises Q by 1
               'X-': E(0, 1) + E(2, 0),
               'S0': 2 * E(3, 3) - E(1, 1) - E(2, 2),       # (2 t33 - t11 - t22)
               'S+': E(1, 3) + E(3, 2), 'S-': E(3, 1) + E(2, 3),
               'S++': E(1, 2), 'S--': E(2, 1)}
        return out


    def one_body_flavours():
        return {f'E{f}{g}': E(f, g) for f in range(F) for g in range(F)}


    # ------------------------------------------------------------------------------------------ Hamiltonian
    class Model:
        def __init__(self, N, h=None, U=None):
            self.N = N
            self.h = h_crit(N) if h is None else h
            U = CFG['U'] if U is None else U
            fl, orbs, koff, two, mu = OM.build_terms(CFG['model'], CFG['Nv'], N, 0.0, U, self.h,
                                                    pairs=CFG['pairs'], twist=CFG['twist'])
            assert [len(o) for o in orbs] == [N] * 4 and list(fl.qpair.ravel()) == [0, 1, -1, 0]
            rm = lambda k: 4 * (k % N) + k // N               # flavour-major off[f]+i -> 4i+f
            self.two = [(rm(a), rm(b), rm(c), rm(d), v) for (a, b, c, d, v) in two]
            self.mu = np.zeros(4 * N)
            for k in range(4 * N):
                self.mu[rm(k)] = mu[k]
            self.secs = Sectors(N)

        def H(self, sec):
            return OM.build_H(sec, self.two, self.mu)


    def lowest(H, k, tol=1e-12):
        if H.shape[0] <= 3000:
            e, v = np.linalg.eigh(H.toarray()); return e[:k], v[:, :k]
        rng = np.random.default_rng(1)
        e, v = sla.eigsh(H, k=k, which='SA', tol=tol, v0=rng.standard_normal(H.shape[0]))
        o = np.argsort(e); return e[o], v[:, o]
    return namespace(locals(), globals())


@section
def test_core():
    """Gates for o3core: flavour-set spans, H vs onmodel spectrum, symmetries commute with H, labels of low states.

[research file: eb_drec/examples/o3_wf/test_core.py]
    """
    import sys, time, numpy as np
    sys.path.insert(0, '.')
    C = globals()['o3core']()   # was: import o3core as C
    OM = fuzzy.onmodel()   # was: import onmodel as OM

    def main():
        N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
        t0 = time.time()
        # 1. flavour set = charge-basis image of Cartesian {E00, X_a, S_ab}
        fl = OM.Flavours(3, [(1, 2)], [1]); U = fl.U
        cart = [np.eye(4)[:, [0]] @ np.eye(4)[[0], :]]
        for a in (1, 2, 3):
            A = np.zeros((4, 4)); A[0, a] = A[a, 0] = 1; cart.append(A)
        for a in (1, 2, 3):
            for b in (1, 2, 3):
                if a <= b:
                    A = np.zeros((4, 4)); A[a, b] += 1; A[b, a] += 1
                    if a == b: A[1:, 1:] -= (2 / 3) * np.eye(3)
                    cart.append(A)
        im = np.array([(U.conj().T @ A @ U).ravel() for A in cart])
        mine = np.array([A.ravel() for A in C.two_body_flavours().values()])
        r = np.linalg.matrix_rank
        print("ranks cart/mine/joint:", r(im, 1e-10), r(mine, 1e-10), r(np.vstack([im, mine]), 1e-10))
        # 2. sector dims
        for n in range(6, 11):
            if n > N + 2: break
            t = time.time(); d = C.enumerate_sector(n, n * (n - 1) // 2, 0, 1).size
            print(f"N={n} dim(Q0,P3+,M0)={d}  ({time.time()-t:.1f}s)", flush=True)
        # 3. H spectrum vs onmodel
        mod = C.Model(N); secs = mod.secs
        b = secs[(0, 0, 1)]; H = mod.H(b)
        e, v = C.lowest(H, 12)
        fl2, orbs, koff, two, mu = OM.build_terms('wf', 3, N, 0.0, 0.264, mod.h, pairs=[(1, 2)], twist=[1])
        bo = OM.Basis(fl2, orbs, koff, N, [0], 0, (1,))
        eo = OM.lowest(OM.build_H(bo, two, mu), 12)
        print("dims", b.dim, bo.dim, " max|dE| vs onmodel:", np.abs(e - eo).max())
        # 4. symmetries
        b1 = secs[(1, 0, 1)]; Jp = C.jplus(b, b1); H1 = mod.H(b1)
        print("|[H,L+]| :", abs(H1 @ Jp - Jp @ H).max())
        bq = secs[(0, 1, -1)]; O = C.o3_raise(b, bq); Hq = mod.H(bq)
        print("|[H,J+O3]|:", abs(Hq @ O - O @ H).max())
        x = np.random.default_rng(0).standard_normal(b.dim)
        print("|[H,C]|  :", np.abs(C.cflip_vec(b, H @ x) - H @ C.cflip_vec(b, x)).max(), " C^2=1:", np.abs(C.cflip_vec(b, C.cflip_vec(b, x)) - x).max())
        L = np.sum((Jp @ v) ** 2, 0); j = np.sum((O @ v) ** 2, 0); cc = np.einsum('ij,ij->j', v, C.cflip_vec(b, v))
        for i in range(12):
            print(f"  E={e[i]:.6f}  L(L+1)={L[i]:.4f}  j(j+1)={j[i]:.4f}  C={cc[i]:+.3f}")
        print(f"done {time.time()-t0:.0f}s")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o3_drec():
    """Ground-state-only D_rec and OPE ratios for the O(3) Wilson-Fisher fuzzy sphere (generalises eb_drec/ope_gs.py).

Trial space B per final sector (Q, P3) at L_z = 0, built from |0> only:
  |0>, n^{E_fg}_{L0}|0> for all 16 flavour matrices E_fg (u(4), charge basis), L <= 2;
  sum_m <l1 m; l2 -m|L 0> n^A_{l1 m} n^B_{l2 -m}|0>, (A,l1) <= (B,l2), A, B in the O(3)-closed set
  {E00 (singlet), X (vector), S (symmetric traceless)}, l1, l2, L <= 2.
The span is O(3) invariant, so D_rec in B commutes with the O(3) Casimir; Q = 0 sectors are split by C.
Caps: top l orbitals, all four flavours; K blocks keyed by (n_A, m_A, Q_A, P3_A).  Rotation average over the
2L+1 components with explicit M = -2..2 sectors (no particle-hole P in this model).
usage: python -B o3_drec.py N [nev0=40]  -> data/o3_drec_N{N}.json (+ .npz with spectra)
env: EB_FLOOR (1e-14), EB_TWO (two-body set: 'sXS' default; 'sXS1' adds the total density)

[research file: eb_drec/examples/o3_wf/o3_drec.py]
    """
    import os, sys, json, time, resource
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_drec.py'))); sys.path.insert(0, HERE)
    C = globals()['o3core']()   # was: import o3core as C
    _fs_fockfast = fuzzy; popcount, ONE = _fs_fockfast.popcount, _fs_fockfast.ONE   # was: from fs.fockfast import popcount, ONE
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    FLOOR = float(os.environ.get("EB_FLOOR", "1e-14"))
    TWO = os.environ.get("EB_TWO", "sXS")
    S15 = np.sqrt(15 / 8)
    FINAL = [(0, 1), (0, -1), (2, 1)]          # (Q, P3) sectors: singlets/t0/J12, phi_3, t_{++}


    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30   # GB (macOS: bytes)


    # ------------------------------------------------------------------------------------------ caps
    def a_keys(lA):
        a = np.arange(16 ** lA, dtype=np.int64)
        n = popcount(a); mA = np.zeros_like(a); q = np.zeros_like(a); t = np.zeros_like(a)
        for j in range(lA):
            o = (a >> np.int64(4 * j)) & np.int64(15)
            mA += j * popcount(o)
            q += ((o >> ONE) & ONE) - ((o >> np.int64(2)) & ONE)
            t += (o >> np.int64(3)) & ONE
        return ((n * 1000 + mA) * 100 + (q + 50)) * 2 + (t & ONE)


    def block_index(states, N, lA, keys_a):
        shift = np.int64(4 * (N - lA))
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


    def cap_K_blocks(psi, bidx):
        Kb, rho_w = {}, []
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            w, U = np.linalg.eigh(Psi @ Psi.T)
            rho_w.append(w); Kb[k] = (U, w)
        tr = sum(w.sum() for w in rho_w)
        out = {}
        for k, (U, w) in Kb.items():
            ww = np.clip(w / tr, FLOOR, None)
            out[k] = (U * (-np.log(ww))) @ U.T
        allw = np.concatenate(rho_w) / tr
        S = float(-(allw[allw > 1e-300] * np.log(allw[allw > 1e-300])).sum())
        return out, S


    def gram_K(V, bidx, Kb):
        n = V.shape[1]; G = np.zeros((n, n))
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            K = Kb[k] if k in Kb else -np.log(FLOOR) * np.eye(dA)
            KV = (K @ Vb.reshape(dA, dB * n)).reshape(dA, dB, n)
            G += np.tensordot(Vb, KV, axes=([0, 1], [0, 1]))
        return G


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)


    # ------------------------------------------------------------------------------------------ trial space
    def chans_two():
        F2 = C.two_body_flavours()
        if TWO.endswith('1'):
            F2 = dict(F2); F2['tot'] = np.eye(4)
        out = []
        for l in range(3):
            for name, A in F2.items():
                if name == 'tot' and l == 0:
                    continue
                out.append((name, A, l, C.charge_of(A), C.p3_of(A)))
        return out


    def trial_space(S, psi0, Qt, pt, cvac, log):
        """Orthonormal trial vectors in sector (0, Qt, pt) with labels L and c (C eigenvalue rel. to vacuum)."""
        N = S.N; b0 = S[(0, 0, 1)]; bt = S[(0, Qt, pt)]
        blocks = {}

        def add(v, L):
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return
            if Qt == 0:
                Cv = cvac * C.cflip_vec(bt, v)
                for c in (1, -1):
                    w = (v + c * Cv) / 2
                    if np.linalg.norm(w) > 1e-8 * nv:
                        blocks.setdefault((L, c), []).append(w / np.linalg.norm(w))
            else:
                blocks.setdefault((L, 0), []).append(v / nv)

        if (Qt, pt) == (0, 1):
            add(psi0.copy(), 0)
        for name, A in C.one_body_flavours().items():
            if C.charge_of(A) != Qt or C.p3_of(A) != pt:
                continue
            for L in range(3):
                add(C.density(b0, bt, L, 0, A) @ psi0, L)
        ch = chans_two()
        inner = {}
        for (nb, B, l2, qB, pB) in ch:
            for m in range(-l2, l2 + 1):
                inner[(nb, l2, -m)] = C.density(b0, S[(-m, qB, pB)], l2, -m, B) @ psi0
        acc = {}
        for ia, (na, A, l1, qA, pA) in enumerate(ch):
            for m in range(-l1, l1 + 1):
                ops = {}
                for (nb, B, l2, qB, pB) in ch[ia:]:
                    if qA + qB != Qt or pA * pB != pt or abs(m) > l2:
                        continue
                    for L in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) < 1e-14:
                            continue
                        if (qB, pB) not in ops:
                            ops[(qB, pB)] = C.density(S[(-m, qB, pB)], bt, l1, m, A)
                        key = (na, l1, nb, l2, L)
                        acc[key] = acc.get(key, 0) + cg * (ops[(qB, pB)] @ inner[(nb, l2, -m)])
        del inner
        for key in list(acc):
            add(acc.pop(key), key[4])
        S1 = S[(1, Qt, pt)]; Jp = C.jplus(bt, S1)
        Vs, Ls, cs = [], [], []
        for key in sorted(blocks):
            X = np.array(blocks[key]).T
            w, U = np.linalg.eigh(X.T @ X)
            k = w > 1e-10 * w.max()
            Y = X @ (U[:, k] / np.sqrt(w[k]))
            ell2 = np.sum((Jp @ Y) ** 2, axis=0)
            assert np.allclose(ell2, key[0] * (key[0] + 1), atol=1e-6), (key, ell2[:5])
            Vs.append(Y); Ls += [key[0]] * Y.shape[1]; cs += [key[1]] * Y.shape[1]
            log(f"    (Q{Qt},P{pt:+d}) block L={key[0]} c={key[1]:+d}: {Y.shape[1]} (raw {X.shape[1]})")
        return np.hstack(Vs), np.array(Ls), np.array(cs)


    def rot_avg(S, V, L, Qt, pt, caps, Kb, keys):
        n = V.shape[1]; N = S.N
        tot = {c: np.zeros((n, n)) for c in caps}
        for direction in (+1, -1):
            ix = np.arange(n); Vm = V
            for mabs in range(0, 3):
                m = direction * mabs
                if mabs > 0:
                    keep = np.nonzero(L[ix] >= mabs)[0]; Ls = L[ix[keep]]
                    mp = m - direction
                    if direction > 0:
                        Op = C.jplus(S[(mp, Qt, pt)], S[(m, Qt, pt)])
                    else:
                        Op = C.jminus(S[(mp, Qt, pt)], S[(m, Qt, pt)])
                    Vm = (Op @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - mp * m)[None, :]; ix = ix[keep]
                elif direction < 0:
                    continue                                   # m = 0 counted once
                if Vm.shape[1] == 0:
                    break
                st = S[(m, Qt, pt)].states
                for c in caps:
                    tot[c][np.ix_(ix, ix)] += gram_K(Vm, block_index(st, N, c, keys[c]), Kb[c])
        same = (L[:, None] == L[None, :])
        return {c: (lambda t: (t + t.T) / 2)(tot[c] * same / (2 * L[:, None] + 1)) for c in caps}


    # ------------------------------------------------------------------------------------------ main
    def combos_for(N):
        h = N // 2
        c = {"grow_C": ((h - 2, h - 1, h), ("V", "dA", "C")), "grow_G": ((h - 2, h - 1, h), ("V", "dA", "G"))}
        if h - 3 >= 1:
            c["shift_C"] = ((h - 3, h - 2, h - 1), ("V", "dA", "C"))
            c["four_CG"] = ((h - 3, h - 2, h - 1, h), ("V", "dA", "C", "G"))
        return c


    def main():
        N = int(sys.argv[1]); nev0 = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s {rss():5.2f}GB] {m}", flush=True)
        mod = C.Model(N); S = mod.secs
        b0 = S[(0, 0, 1)]
        log(f"N={N} h_c={mod.h:.6f} dim(Q0,P3+)={b0.dim}")
        # ---- H eigenstates (comparison only) per final sector, with O(3) labels
        nevs = {(0, 1): nev0, (0, -1): max(12, nev0 // 2), (2, 1): 8}
        Hst = {}
        for (Qt, pt) in FINAL:
            bt = S[(0, Qt, pt)]
            e, v = C.lowest(mod.H(bt), nevs[(Qt, pt)])
            Ll = np.sum((C.jplus(bt, S[(1, Qt, pt)]) @ v) ** 2, 0)
            O = C.o3_raise(bt, S[(0, Qt + 1, -pt)])
            jp = np.sum((O @ v) ** 2, 0)
            j2 = jp + Qt * (Qt + 1)                            # j(j+1) = |J+ psi|^2 + Q(Q+1)
            cc = np.einsum('ij,ij->j', v, C.cflip_vec(bt, v)) if Qt == 0 else np.zeros(len(e))
            Hst[(Qt, pt)] = dict(e=e, v=v, L2=Ll, j2=j2, c=cc)
            log(f"  H (Q{Qt},P{pt:+d}) dim {bt.dim}: {len(e)} states")
        E0 = Hst[(0, 1)]['e'][0]; psi0 = Hst[(0, 1)]['v'][:, 0].copy()
        cvac = float(psi0 @ C.cflip_vec(b0, psi0))
        for k in Hst:
            if k[0] == 0:
                Hst[k]['c'] = Hst[k]['c'] * cvac
        assert abs(Hst[(0, 1)]['L2'][0]) < 1e-8 and abs(Hst[(0, 1)]['j2'][0]) < 1e-8 and abs(abs(cvac) - 1) < 1e-8
        # ---- caps from the vacuum
        caps = list(range(1, N // 2 + 1)); keys = {c: a_keys(c) for c in caps}; Kb, SA = {}, {}
        for c in caps:
            Kb[c], SA[c] = cap_K_blocks(psi0, block_index(b0.states, N, c, keys[c]))
        log(f"  caps {caps} built; S_A = " + ", ".join(f"{SA[c]:.4f}" for c in caps))
        # ---- trial spaces and rotation-averaged caps
        TS = {}
        for (Qt, pt) in FINAL:
            V, L, cl = trial_space(S, psi0, Qt, pt, cvac, log)
            kb = rot_avg(S, V, L, Qt, pt, caps, Kb, keys)
            cross = max(np.abs(kb[c][np.ix_(cl == 1, cl == -1)]).max() if (cl == 1).any() and (cl == -1).any() else 0 for c in caps)
            TS[(Qt, pt)] = dict(V=V, L=L, c=cl, kb=kb)
            log(f"  trial (Q{Qt},P{pt:+d}): {V.shape[1]} vectors, kbar built, max |C-cross| = {cross:.1e}")
        # ---- save the raw ingredients
        np.savez(os.path.join(HERE, "data", f"o3_kbar_N{N}{tag()}.npz"),
                 **{f"kb_{Qt}_{pt}_{c}": TS[(Qt, pt)]['kb'][c] for (Qt, pt) in FINAL for c in caps},
                 **{f"L_{Qt}_{pt}": TS[(Qt, pt)]['L'] for (Qt, pt) in FINAL},
                 **{f"c_{Qt}_{pt}": TS[(Qt, pt)]['c'] for (Qt, pt) in FINAL},
                 **{f"HE_{Qt}_{pt}": Hst[(Qt, pt)]['e'] for (Qt, pt) in FINAL},
                 **{f"HV_{Qt}_{pt}": Hst[(Qt, pt)]['v'].T @ TS[(Qt, pt)]['V'] for (Qt, pt) in FINAL})
        res = analyse(N, mod, S, Hst, TS, caps, SA, E0, cvac, log)
        path = os.path.join(HERE, "data", f"o3_drec_N{N}{tag()}.json")
        json.dump(res, open(path, "w"), indent=1)
        log(f"done -> {os.path.basename(path)}")


    def tag():
        return ("" if FLOOR == 1e-14 else f"_f{FLOOR:g}") + ("" if TWO == "sXS" else f"_{TWO}")


    # ------------------------------------------------------------------------------------------ analysis
    NAMES = {  # name: (sector, L, c, j(j+1), index among matches)
        "0": ((0, 1), 0, 1, 0, 0), "s": ((0, 1), 0, 1, 0, 1), "t": ((0, 1), 0, 1, 6, 0), "T": ((0, 1), 2, 1, 0, 0),
        "J": ((0, 1), 1, -1, 2, 0), "phi": ((0, -1), 0, 1, 2, 0), "t++": ((2, 1), 0, 0, 6, 0),
        "s'": ((0, 1), 0, 1, 0, 2), "t4": ((0, 1), 0, 1, 20, 0), "dphi": ((0, -1), 1, 1, 2, 0),
        "ds": ((0, 1), 1, 1, 0, 0), "dt": ((0, 1), 1, 1, 6, 0),
    }


    def pick(E, L2, cc, j2, sec, Lw, cw, jw, k):
        idx = [i for i in np.argsort(E) if abs(L2[i] - Lw * (Lw + 1)) < 0.05 and (cw == 0 or abs(cc[i] - cw) < 0.05)
               and abs(j2[i] - jw) < 0.05]
        return idx[k] if len(idx) > k else None


    def ope(st, ops, vac=None):
        """st: name -> vector (full space of its sector); ops: probe matrices.  vac: override vacuum vector."""
        v = dict(st)
        if vac is not None:
            v["0"] = vac
        me = lambda a, op, b: float(v[a] @ (ops[op] @ v[b]))
        out = {}
        try:
            X = me("phi", "X00", "0"); Sd = me("t", "S00", "0"); Sg = me("s", "s00", "0")
            out["f_phiphis"] = abs(me("phi", "X00", "s") / X)
            out["f_phiphit[nX]"] = abs(me("phi", "X00", "t") / X)
            out["f_phiphit[nS]"] = abs(me("phi", "S00p", "phi") / Sd)
            out["f_ttt[nS]"] = abs(me("t", "S00", "t") / Sd)
            out["f_tts[nS]"] = abs(me("t", "S00", "s") / Sd)
            out["f_phiphiT"] = abs(S15 * me("phi", "X20", "T") / X)
            out["f_ttT"] = abs(S15 * me("t", "S20", "T") / Sd)
            out["f_ssT"] = abs(S15 * me("s", "s20", "T") / Sg)
            out["f_sss[diag]"] = abs((me("s", "s00", "s") - me("0", "s00", "0")) / Sg)
            out["f_tts[diag]"] = abs((me("t", "s00", "t") - me("0", "s00", "0")) / Sg)
            out["f_phiphis[diag]"] = abs((me("phi", "s00p", "phi") - me("0", "s00", "0")) / Sg)
        except KeyError:
            pass
        return out


    # bootstrap / exact values (2011.14647 Table 1; Chester normalisation converted to unit-component ratios).
    D_PHI, D_S, D_T = 0.518942, 1.59489, 1.20954
    REF_D = {"phi": D_PHI, "t": D_T, "s": D_S, "J": 2.0, "T": 3.0}


    def ref_ope(ct_ratio):
        """ct_ratio = C_T / C_T^free(3 free scalars)."""
        cfree1 = 3 * ct_ratio                      # C_T in units of one free real scalar
        g = lambda D: 0.75 * D / np.sqrt(1.5 * cfree1)
        return {"f_phiphis": 0.524261, "f_phiphit[nX]": 2 / np.sqrt(3) * 0.87451, "f_phiphit[nS]": 2 / np.sqrt(3) * 0.87451,
                "f_ttt[nS]": 1.49957 / np.sqrt(3), "f_tts[nS]": 0.98348, "f_phiphiT": g(D_PHI), "f_ttT": g(D_T),
                "f_ssT": g(D_S), "f_sss[diag]": 0.5055, "f_tts[diag]": 0.98348, "f_phiphis[diag]": 0.524261}


    def analyse(N, mod, S, Hst, TS, caps, SA, E0, cvac, log):
        b0 = S[(0, 0, 1)]; bm = S[(0, 0, -1)]
        A = C.two_body_flavours()
        ops = {"X00": C.density(b0, bm, 0, 0, A['X0']), "X20": C.density(b0, bm, 2, 0, A['X0']),
               "S00": C.density(b0, b0, 0, 0, A['S0']), "S20": C.density(b0, b0, 2, 0, A['S0']),
               "S00p": C.density(bm, bm, 0, 0, A['S0']), "s00": C.density(b0, b0, 0, 0, A['s0']),
               "s20": C.density(b0, b0, 2, 0, A['s0']), "s00p": C.density(bm, bm, 0, 0, A['s0'])}
        # X ops map P3+ -> P3-; use them as <phi| X |state in P3+>  => store transpose-free: me(a,op,b)= v_a . op v_b
        # with v_a in P3- and v_b in P3+.  For "X00" with (phi, 0) and (phi, s/t) this is right.
        res = {"N": N, "h_c": mod.h, "dims": {f"{k[0]}_{k[1]}": S[(0,) + k].dim for k in FINAL},
               "S_A": {str(c): SA[c] for c in caps}, "cvac": cvac, "floor": FLOOR, "two": TWO}
        # ---- H states
        def states_from(src):
            st, lab = {}, {}
            for name, (sec, Lw, cw, jw, k) in NAMES.items():
                d = src[sec]
                i = pick(d['e'], d['L2'], d['c'], d['j2'], sec, Lw, cw, jw, k)
                if i is not None:
                    st[name] = d['v'][:, i]; lab[name] = (sec, i, float(d['e'][i]))
            return st, lab
        Hs, Hlab = states_from(Hst)
        eH = {k: v[2] - E0 for k, v in Hlab.items()}
        res["H"] = {"E": eH, "Delta_T": {k: 3 * e / eH["T"] for k, e in eH.items()},
                    "Delta_J": {k: 2 * e / eH["J"] for k, e in eH.items()}, "ope": ope(Hs, ops)}
        res["H_spectrum"] = {f"{k[0]}_{k[1]}": [[float(Hst[k]['e'][i] - E0), float(Hst[k]['L2'][i]), float(Hst[k]['j2'][i]),
                                                float(Hst[k]['c'][i])] for i in range(len(Hst[k]['e']))] for k in FINAL}
        # trial-space capture of H states
        res["capture"] = {}
        for name, v in Hs.items():
            sec = Hlab[name][0]; V = TS[sec]['V']
            res["capture"][name] = float(np.sum((V.T @ v) ** 2))
        log("  H: " + "  ".join(f"{k}={res['H']['Delta_T'][k]:.4f}" for k in ("phi", "t", "s", "J", "T") if k in eH))
        log("  capture |P_B a_H|^2: " + "  ".join(f"{k}={v:.5f}" for k, v in res["capture"].items()))
        for name, (cc, cd) in combos_for(N).items():
            if not all(x in caps for x in cc):
                continue
            w = lam(cc, N, cd)
            src = {}
            for sec in FINAL:
                T = TS[sec]; L, cl, V = T['L'], T['c'], T['V']
                D = sum(wi * T['kb'][x] for x, wi in zip(cc, w))
                n = len(L); ev = np.zeros(n); U = np.zeros((n, n))
                for key in set(zip(L.tolist(), cl.tolist())):
                    ii = np.nonzero((L == key[0]) & (cl == key[1]))[0]
                    e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
                Phi = V @ U
                Qt, pt = sec; bt = S[(0, Qt, pt)]
                O = C.o3_raise(bt, S[(0, Qt + 1, -pt)])
                j2 = np.sum((O @ Phi) ** 2, 0) + Qt * (Qt + 1)
                L2 = (L * (L + 1)).astype(float)
                src[sec] = dict(e=ev, v=Phi, L2=L2, j2=j2, c=cl.astype(float))
            Rs, Rlab = states_from(src)
            lam0 = Rlab["0"][2]
            eR = {k: v[2] - lam0 for k, v in Rlab.items()}
            fid = {k: float((Rs[k] @ Hs[k]) ** 2) for k in Rs if k in Hs}
            jres = {k: float(np.min(np.abs(src[Rlab[k][0]]['j2'][Rlab[k][1]] - np.array([0, 2, 6, 12, 20])))) for k in Rs}
            out = {"caps": list(cc), "conds": list(cd), "w": w.tolist(), "sum_abs_w": float(np.abs(w).sum()),
                   "E": eR, "Delta_T": {k: 3 * e / eR["T"] for k, e in eR.items()} if "T" in eR else {},
                   "Delta_J": {k: 2 * e / eR["J"] for k, e in eR.items()} if "J" in eR else {},
                   "fid": fid, "j_residual": jres, "ope_recvac": ope(Rs, ops), "ope_H0vac": ope(Rs, ops, vac=Hs["0"])}
            # low reconstructed spectrum per block, for the record
            out["spectrum"] = {f"{s[0]}_{s[1]}": sorted([[float(src[s]['e'][i] - lam0), float(src[s]['L2'][i]),
                                                          float(src[s]['j2'][i]), float(src[s]['c'][i])]
                                                         for i in range(len(src[s]['e']))])[:30] for s in FINAL}
            res[name] = out
            log(f"  {name} caps {cc} sum|w|={out['sum_abs_w']:.2f}: " +
                "  ".join(f"{k}={out['Delta_T'].get(k, float('nan')):.4f}(F{fid.get(k, float('nan')):.3f})"
                          for k in ("phi", "t", "s", "J", "T", "t++")))
        return res

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def es_counts_o3():
    """Cap Schmidt counts of the O(3) GZWH ground state (exact ED), i.e. the MPS bond dimension needed at each cap bond
(orbital-major chain, cap = top l orbitals, 4 flavours per orbital).  O(3) analogue of eb_drec/es_counts.py.
usage: python -B es_counts_o3.py N [N ...]   ->  data/es_counts_N{N}.json

[research file: eb_drec/examples/o3_wf/es_counts_o3.py]
    """
    import os, sys, json, time
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/es_counts_o3.py'))); sys.path.insert(0, HERE)
    C = globals()['o3core']()   # was: import o3core as C
    _o3_drec = globals()['o3_drec'](); a_keys, block_index, rss = _o3_drec.a_keys, _o3_drec.block_index, _o3_drec.rss   # was: from o3_drec import a_keys, block_index, rss

    TH = (1e-6, 1e-8, 1e-10, 1e-12, 1e-14)

    def main():
        for N in map(int, sys.argv[1:]):
            t0 = time.time()
            mod = C.Model(N); b0 = mod.secs[(0, 0, 1)]
            e, v = C.lowest(mod.H(b0), 1); psi = v[:, 0]
            out = dict(N=N, h_c=mod.h, dim=int(b0.dim), E0=float(e[0]), caps={})
            print(f"N={N} h_c={mod.h:.6f} dim={b0.dim}  [{time.time()-t0:.0f}s {rss():.2f}GB]", flush=True)
            print("  l: #w > " + " ".join(f"{t:.0e}" for t in TH) + " | rank | largest charge block > 1e-12 | S_A | weight < 1e-8, 1e-10, 1e-12")
            for l in range(1, (N + 1) // 2 + 1):
                bi = block_index(b0.states, N, l, a_keys(l)); ws = []
                for k, (idx, ia, ib, dA, dB) in bi.items():
                    P = np.zeros((dA, dB)); P[ia, ib] = psi[idx]
                    ws.append(np.linalg.eigvalsh(P @ P.T if dA <= dB else P.T @ P))
                tr = sum(w.sum() for w in ws); ws = [np.clip(w / tr, 0, None) for w in ws]
                w = np.sort(np.concatenate(ws))[::-1]
                c = [int(np.sum(w > t)) for t in TH]
                blk = max(int(np.sum(x > 1e-12)) for x in ws)
                S = float(-(w[w > 1e-300] * np.log(w[w > 1e-300])).sum())
                disc = [float(w[w < t].sum()) for t in (1e-8, 1e-10, 1e-12)]
                out['caps'][l] = dict(counts=dict(zip([f"{t:.0e}" for t in TH], c)), rank=len(w), max_block_1e12=blk, S=S,
                                      discarded=dict(zip(("1e-08", "1e-10", "1e-12"), disc)))
                print(f"  {l}: " + " ".join(f"{x:6d}" for x in c) + f" | {len(w):7d} | {blk:5d} | {S:.4f} | "
                      + " ".join(f"{x:.1e}" for x in disc), flush=True)
            json.dump(out, open(os.path.join(HERE, 'data', f'es_counts_N{N}.json'), 'w'), indent=1)
            print(f"  done [{time.time()-t0:.0f}s {rss():.2f}GB]", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o3_tproj():
    """Descendant projection of the reconstructed stress tensor (the letter's T_proj), O(3) version.

Generator: Lam = (K_A - K_B)^(1), the k = 1, q = 0 part of the difference of the modular Hamiltonians of the top cap
A (l = N//2 orbitals) and its complement B.  The rotation by pi about x maps the bottom N-l orbitals onto the top
N-l orbitals and flips odd-k components, so Lam = K_l^(1) + K_{N-l}^(1) (= 2 K_h^(1) at even N, as in the letter).
(K_A - K_B)|0> = 0 exactly for a pure state.  In the continuum Lam ~ pi int cos(theta) T_tautau ~ P_z + K_z.
Matrix elements in the trial space B by Wigner-Eckart from the M = -1, 0, +1 Gram matrices.

Projection: d = (j = 0, L = 2, C+) part of Lam |ds_rec>, with ds_rec the lowest (L = 1, j = 0, C+) eigenvector of
D_rec in (Q0,P3+); T_proj = lowest eigenvector of D_rec in the (L = 2, j = 0, C+) subspace orthogonal to d.
The j = 0 subspaces come from the exact O(3) Casimir in B.  H eigenstates enter only the diagnostics and the
Hamiltonian-side K-primary selection T_sel (letter Eq. projected-primary), with d2s_H = second (L=2, j=0, C+) H state.
usage: python -B o3_tproj.py N [nev0=40]  -> data/o3_tproj_N{N}.json

[research file: eb_drec/examples/o3_wf/o3_tproj.py]
    """
    import os, sys, json, time
    import numpy as np
    from sympy.physics.quantum.cg import CG
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_tproj.py'))); sys.path.insert(0, HERE)
    C = globals()['o3core']()   # was: import o3core as C
    R = globals()['o3_drec']()   # was: import o3_drec as R

    cg = lambda j1, m1, j2, m2, J, Mm: float(CG(j1, m1, j2, m2, J, Mm).doit())
    A21 = np.array([[cg(1, Mm, k, 0, 2, Mm) for k in (1, 2, 3)] for Mm in (-1, 0, 1)]); A21i = np.linalg.inv(A21)
    C21 = cg(1, 0, 1, 0, 2, 0)


    def dipole(S, V, L, Qt, pt, caps, Kb, keys):
        """k=1, q=0 matrix of sum_c K_c in B (entries L1<->L0 and L2<->L1 only)."""
        N = S.N; n = V.shape[1]; b0 = S[(0, Qt, pt)]
        ix = np.nonzero(L >= 1)[0]; Ls = L[ix]; nrm = np.sqrt(Ls * (Ls + 1))[None, :]
        Vp = (C.jplus(b0, S[(1, Qt, pt)]) @ V[:, ix]) / nrm
        Vm = (C.jminus(b0, S[(-1, Qt, pt)]) @ V[:, ix]) / nrm
        G0 = sum(R.gram_K(V, R.block_index(b0.states, N, c, keys[c]), Kb[c]) for c in caps)
        Gp = sum(R.gram_K(Vp, R.block_index(S[(1, Qt, pt)].states, N, c, keys[c]), Kb[c]) for c in caps)
        Gm = sum(R.gram_K(Vm, R.block_index(S[(-1, Qt, pt)].states, N, c, keys[c]), Kb[c]) for c in caps)
        pos = {g: k for k, g in enumerate(ix)}
        Lam = np.zeros((n, n))
        i1, i0, i2 = np.nonzero(L == 1)[0], np.nonzero(L == 0)[0], np.nonzero(L == 2)[0]
        for i in i1:
            for j in i0:
                Lam[i, j] = Lam[j, i] = 0.5 * (G0[i, j] + G0[j, i])
        for i in i2:
            for j in i1:
                e = np.array([Gm[pos[i], pos[j]], G0[i, j], Gp[pos[i], pos[j]]])
                Lam[i, j] = Lam[j, i] = C21 * (A21i @ e)[0]
        return Lam


    def casimir(S, V, Qt, pt):
        O = C.o3_raise(S[(0, Qt, pt)], S[(0, Qt + 1, -pt)])
        Y = O @ V
        return Y.T @ Y + Qt * (Qt + 1) * np.eye(V.shape[1])


    def jsub(Cas, ii, jw):
        """Orthonormal basis (in B coordinates restricted to index set ii) of the j(j+1) = jw subspace."""
        e, U = np.linalg.eigh(Cas[np.ix_(ii, ii)])
        k = np.abs(e - jw) < 1e-6
        return U[:, k], float(np.max(np.abs(e - np.round(e))))


    def lowest_orth(Dsec, dsec):
        Q = np.eye(len(dsec)) - np.outer(dsec, dsec); U, sv, _ = np.linalg.svd(Q); Cm = U[:, sv > 0.5]
        e, W = np.linalg.eigh(Cm.T @ Dsec @ Cm); return Cm @ W[:, 0], e[0]


    def main():
        N = int(sys.argv[1]); nev0 = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s {R.rss():5.2f}GB] {m}", flush=True)
        mod = C.Model(N); S = mod.secs; b0 = S[(0, 0, 1)]; bm = S[(0, 0, -1)]
        SECS = [(0, 1), (0, -1)]
        nevs = {(0, 1): nev0, (0, -1): max(12, nev0 // 2)}
        Hst = {}
        for (Qt, pt) in SECS:
            bt = S[(0, Qt, pt)]
            e, v = C.lowest(mod.H(bt), nevs[(Qt, pt)])
            L2 = np.sum((C.jplus(bt, S[(1, Qt, pt)]) @ v) ** 2, 0)
            j2 = np.sum((C.o3_raise(bt, S[(0, Qt + 1, -pt)]) @ v) ** 2, 0)
            cc = np.einsum('ij,ij->j', v, C.cflip_vec(bt, v))
            Hst[(Qt, pt)] = dict(e=e, v=v, L2=L2, j2=j2, c=cc)
        psi0 = Hst[(0, 1)]['v'][:, 0].copy(); E0 = Hst[(0, 1)]['e'][0]
        cvac = float(psi0 @ C.cflip_vec(b0, psi0))
        for k in Hst:
            Hst[k]['c'] = Hst[k]['c'] * cvac
        log(f"N={N}: H states done")
        h = N // 2
        caps = list(range(1, h + 1)); dcaps = sorted({h, N - h})
        keys = {c: R.a_keys(c) for c in set(caps) | set(dcaps)}; Kb = {}
        for c in keys:
            Kb[c], _ = R.cap_K_blocks(psi0, R.block_index(b0.states, N, c, keys[c]))
        log(f"  caps {caps}, generator caps {dcaps}")
        TS = {}
        for (Qt, pt) in SECS:
            V, L, cl = R.trial_space(S, psi0, Qt, pt, cvac, lambda m: None)
            kb = R.rot_avg(S, V, L, Qt, pt, caps, Kb, keys)
            TS[(Qt, pt)] = dict(V=V, L=L, c=cl, kb=kb, Cas=casimir(S, V, Qt, pt))
            if (Qt, pt) == (0, 1):
                TS[(Qt, pt)]['Lam'] = dipole(S, V, L, Qt, pt, dcaps, Kb, keys)
            log(f"  sector (Q{Qt},P{pt:+d}): {V.shape[1]} vectors, kbar{', Lam' if (Qt, pt) == (0, 1) else ''} built")
        A = C.two_body_flavours()
        ops = {"X00": C.density(b0, bm, 0, 0, A['X0']), "X20": C.density(b0, bm, 2, 0, A['X0']),
               "S00": C.density(b0, b0, 0, 0, A['S0']), "S20": C.density(b0, b0, 2, 0, A['S0']),
               "S00p": C.density(bm, bm, 0, 0, A['S0']), "s00": C.density(b0, b0, 0, 0, A['s0']),
               "s20": C.density(b0, b0, 2, 0, A['s0']), "s00p": C.density(bm, bm, 0, 0, A['s0'])}
        T = TS[(0, 1)]; V, L, cl, Lam, Cas = T['V'], T['L'], T['c'], T['Lam'], T['Cas']
        H = Hst[(0, 1)]; Hm = Hst[(0, -1)]
        cH = V.T @ H['v']                                       # H states in B coordinates (capture < 1)
        Ecal = 3 / (H['e'][R.pick(H['e'], H['L2'], H['c'], H['j2'], None, 2, 1, 0, 0)] - E0)
        DH = (H['e'] - E0) * Ecal
        hp = lambda Lw, cw, jw, k: R.pick(H['e'], H['L2'], H['c'], H['j2'], None, Lw, cw, jw, k)
        iH = {"0": hp(0, 1, 0, 0), "s": hp(0, 1, 0, 1), "t": hp(0, 1, 6, 0), "T": hp(2, 1, 0, 0), "d2s": hp(2, 1, 0, 1),
              "ds": hp(1, 1, 0, 0), "dt": hp(1, 1, 6, 0)}
        iphi = R.pick(Hm['e'], Hm['L2'], Hm['c'], Hm['j2'], None, 0, 1, 2, 0)
        vH = {k: H['v'][:, i] for k, i in iH.items()}; vH["phi"] = Hm['v'][:, iphi]
        res = {"N": N, "gen_caps": dcaps, "DH": {k: float(DH[i]) for k, i in iH.items()}}
        # ---- generator checks on H states (B coordinates)
        jsT, jres_T = jsub(Cas, np.nonzero((L == 2) & (cl == 1))[0], 0)
        iiT = np.nonzero((L == 2) & (cl == 1))[0]
        iiL1 = np.nonzero((L == 1) & (cl == 1))[0]; js1, _ = jsub(Cas, iiL1, 0); jt1, _ = jsub(Cas, iiL1, 6)
        def frac(u, ii, sub, target):                           # fidelity of the (ii, sub) part of u with target (B coords)
            w = sub @ (sub.T @ u[ii]); x = np.zeros(len(u)); x[ii] = w
            return float((x @ target) ** 2 / ((x @ x) * (target @ target)))
        c0 = V.T @ psi0
        vac = np.linalg.norm((Lam @ c0)[iiL1]) / np.linalg.norm((Lam @ cH[:, iH["s"]])[iiL1])
        res["gen_checks_H"] = {"vac_ratio": float(vac),
                               "s->ds": frac(Lam @ cH[:, iH["s"]], iiL1, js1, cH[:, iH["ds"]]),
                               "t->dt": frac(Lam @ cH[:, iH["t"]], iiL1, jt1, cH[:, iH["dt"]]),
                               "ds->d2s(L2 j0)": frac(Lam @ cH[:, iH["ds"]], iiT, jsT, cH[:, iH["d2s"]]),
                               "ds->T(L2 j0)": frac(Lam @ cH[:, iH["ds"]], iiT, jsT, cH[:, iH["T"]]),
                               "capture_d2s": float(cH[:, iH["d2s"]] @ cH[:, iH["d2s"]]), "casimir_residual": jres_T}
        log("  generator on H states: " + "  ".join(f"{k} {v:.4f}" for k, v in res["gen_checks_H"].items()))
        # ---- K-primary T_sel in span{T_H, d2s_H} (Hamiltonian side, letter's second prescription)
        LdT = cH[:, iH["ds"]] @ Lam @ cH[:, iH["T"]]; Ldd = cH[:, iH["ds"]] @ Lam @ cH[:, iH["d2s"]]
        kT = LdT * (1 - DH[iH["ds"]] + DH[iH["T"]]) / 2; kd = Ldd * (1 - DH[iH["ds"]] + DH[iH["d2s"]]) / 2
        ph = np.arctan2(-kT, kd); Tsel = np.cos(ph) * vH["T"] + np.sin(ph) * vH["d2s"]
        res["H"] = R.ope(vH, ops); res["T_sel"] = dict(R.ope(dict(vH, T=Tsel), ops), w_d2s=float(np.sin(ph) ** 2))
        # ---- reconstructed side
        for name, (cc, cd) in R.combos_for(N).items():
            if name not in ("grow_C", "grow_G"):
                continue
            w = R.lam(cc, N, cd); out = {}
            Phi = {}; st = {}
            for sec in SECS:
                Tq = TS[sec]; Lq, cq, Vq = Tq['L'], Tq['c'], Tq['V']
                D = sum(wi * Tq['kb'][x] for x, wi in zip(cc, w))
                n = len(Lq); ev = np.zeros(n); U = np.zeros((n, n))
                for key in set(zip(Lq.tolist(), cq.tolist())):
                    ii = np.nonzero((Lq == key[0]) & (cq == key[1]))[0]
                    e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
                jj = np.einsum('ij,ij->j', U, Tq['Cas'] @ U)
                Phi[sec] = dict(ev=ev, U=U, j2=jj, D=D)
            P0, Pm = Phi[(0, 1)], Phi[(0, -1)]
            rp = lambda Pq, Lq, cq, Lw, cw, jw, k: R.pick(Pq['ev'], (Lq * (Lq + 1)).astype(float), cq.astype(float), Pq['j2'], None, Lw, cw, jw, k)
            Lm, cm = TS[(0, -1)]['L'], TS[(0, -1)]['c']
            ir = {"0": rp(P0, L, cl, 0, 1, 0, 0), "s": rp(P0, L, cl, 0, 1, 0, 1), "t": rp(P0, L, cl, 0, 1, 6, 0),
                  "T": rp(P0, L, cl, 2, 1, 0, 0), "ds": rp(P0, L, cl, 1, 1, 0, 0), "dt": rp(P0, L, cl, 1, 1, 6, 0)}
            coords = {k: P0['U'][:, i] for k, i in ir.items()}
            coords_phi = Pm['U'][:, rp(Pm, Lm, cm, 0, 1, 2, 0)]
            vec = lambda x: V @ x
            Rs = {k: vec(x) for k, x in coords.items()}; Rs["phi"] = TS[(0, -1)]['V'] @ coords_phi
            # generator checks on reconstructed states
            gchk = {"s->ds": frac(Lam @ coords["s"], iiL1, js1, coords["ds"]), "t->dt": frac(Lam @ coords["t"], iiL1, jt1, coords["dt"])}
            # descendant direction from ds_rec, inside the (L2, j0, C+) subspace
            dvec = jsT.T @ (Lam @ coords["ds"])[iiT]; dnorm = np.linalg.norm(dvec); dvec /= dnorm
            DT = jsT.T @ P0['D'][np.ix_(iiT, iiT)] @ jsT
            t, _ = lowest_orth(DT, dvec); xT = np.zeros(len(L)); xT[iiT] = jsT @ t; Tp = vec(xT)
            dfull = np.zeros(len(L)); dfull[iiT] = jsT @ dvec
            # oracle: project out the exact d2s_H (its B projection)
            do = jsT.T @ cH[iiT, iH["d2s"]]; do /= np.linalg.norm(do)
            to, _ = lowest_orth(DT, do); xo = np.zeros(len(L)); xo[iiT] = jsT @ to; To = vec(xo)
            def tinfo(Tv):
                return dict(F_T=float((vH["T"] @ Tv) ** 2), w_d2s=float((vH["d2s"] @ Tv) ** 2))
            out["old"] = dict(R.ope(Rs, ops), **tinfo(Rs["T"])); out["old_H0vac"] = R.ope(Rs, ops, vac=vH["0"])
            out["proj"] = dict(R.ope(dict(Rs, T=Tp), ops), **tinfo(Tp)); out["proj_H0vac"] = R.ope(dict(Rs, T=Tp), ops, vac=vH["0"])
            out["oracle"] = dict(R.ope(dict(Rs, T=To), ops), **tinfo(To))
            out["d_vs_d2sH"] = float((vec(dfull) @ vH["d2s"]) ** 2)
            out["d_vs_TH"] = float((vec(dfull) @ vH["T"]) ** 2)
            out["gen_checks_rec"] = gchk
            out["F_ds_rec"] = float((Rs["ds"] @ vH["ds"]) ** 2)
            res[name] = out
            log(f"  {name}: F_T old {out['old']['F_T']:.4f} -> proj {out['proj']['F_T']:.4f} (oracle {out['oracle']['F_T']:.4f}); "
                f"w(d2s) {out['old']['w_d2s']:.4f} -> {out['proj']['w_d2s']:.4f}; d~d2sH {out['d_vs_d2sH']:.4f}; "
                f"s->ds {gchk['s->ds']:.4f} t->dt {gchk['t->dt']:.4f}")
            for k in ("f_phiphiT", "f_ttT", "f_ssT"):
                log(f"     {k:10s} H {res['H'][k]:.4f}  T_sel {res['T_sel'][k]:.4f}  old {out['old'][k]:.4f}  proj {out['proj'][k]:.4f}  oracle {out['oracle'][k]:.4f}")
        path = os.path.join(HERE, "data", f"o3_tproj_N{N}.json"); json.dump(res, open(path, "w"), indent=1)
        log(f"done -> {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def o3_tsel():
    """Stress-tensor selection and descendant projection with three dipole generators (Ising letter, Tables "T primary" and
"generators", O(3) version).

Generators Lam ~ P_z + K_z, all in the trial space B of (Q0,P3+):
  hemi      (K_A - K_B)^(1) = K_l^(1) + K_{N-l}^(1), l = N//2 (o3_tproj.py); annihilates |0> exactly.
  pair      sum_a w_a K_{l_a}^(1), two top caps, w from (V1, pc) (Ising ope_desc.lam1), pair minimising sum |w|.
  H_density int cos(theta) h(r): the GZWH interaction rebuilt with cos-weighted orbital tensors (Ising audit_C_hgen
            quadrature; onmodel's four_orbital fitted to its T0, T1), the field term h psi_0^+ psi_0 weighted by
            <cos theta>_m = m/(s+1), and the cos-weighted ordering term.  "+n00": + alpha n^{psi0+psi0}_{1,0}, alpha
            minimising |Lam|0>| on L = 1 in B (the analogue of Ising's n^x_{1,0}).
Per generator:
  - H-input diagnostics: |Lam|0>|/|Lam|s>| (L=1), F(s -> ds), F(ds -> d2s) in the (L2, j0, C+) subspace.
  - T_sel: K-primary combination of T_H and d2s_H, <ds_H|K^app|T_sel> = 0, K^app_ij = (1 - D_i + D_j) Lam_ij / 2 with
    H gaps calibrated by Delta_T = 3 (H states in B coordinates, capture >= 0.997).
  - T_proj (schemes C, G): d = (L2, j0, C+) part of Lam|ds_rec>, T_proj = lowest D_rec state orthogonal to d.
usage: python -B o3_tsel.py N [nev0=40]  -> data/o3_tsel_N{N}.json

[research file: eb_drec/examples/o3_wf/o3_tsel.py]
    """
    import os, sys, json, time, itertools
    import numpy as np
    from math import comb
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_tsel.py'))); sys.path.insert(0, HERE)
    C = globals()['o3core']()   # was: import o3core as C
    R = globals()['o3_drec']()   # was: import o3_drec as R
    _o3_tproj = globals()['o3_tproj'](); dipole, casimir, jsub, lowest_orth = _o3_tproj.dipole, _o3_tproj.casimir, _o3_tproj.jsub, _o3_tproj.lowest_orth   # was: from o3_tproj import dipole, casimir, jsub, lowest_orth
    OM = C.OM


    def geo1(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V1=(np.pi / (2 * s)) * (1 - c) ** 2 * (2 + c), pc=s * c)


    def lam1(caps, n, conds):
        A = np.array([[geo1(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(A, r)


    def tensors(s, nq=600):
        """Copied from eb_drec/open_items/audit_C_hgen.py: T0, T1 (delta, grad^2 delta) and the cos-weighted,
        symmetrised L0, L1, indices a = m + s, pairs (1,4) at r and (2,3) at r'."""
        norb = int(round(2 * s)) + 1; ms = np.arange(norb) - s
        x, wq = np.polynomial.legendre.leggauss(nq); th = 0.5 * np.pi * (x + 1); wq = wq * 0.5 * np.pi
        c, sn = np.cos(th / 2), np.sin(th / 2); st, ct = np.sin(th), np.cos(th)
        Nm = np.sqrt((2 * s + 1) / (4 * np.pi) * np.array([comb(int(2 * s), int(s + m)) for m in ms]))
        pw = lambda base, e: base ** e if e > 0 else np.ones_like(base)
        Rr, dR = {}, {}
        for i in range(norb):
            for j in range(norb):
                a = int(round(2 * s + ms[i] + ms[j])); b = int(round(2 * s - ms[i] - ms[j])); nn = Nm[i] * Nm[j]
                Rr[i, j] = nn * pw(c, a) * pw(sn, b)
                dR[i, j] = 0.5 * nn * ((-a * pw(c, a - 1) * pw(sn, b + 1) if a > 0 else 0) + (b * pw(c, a + 1) * pw(sn, b - 1) if b > 0 else 0))
        T0 = np.zeros((norb,) * 4); T1 = np.zeros_like(T0); L0 = np.zeros_like(T0); L1 = np.zeros_like(T0)
        I = lambda f: 2 * np.pi * float(np.sum(wq * st * f))
        for a1, a2, a3, a4 in itertools.product(range(norb), repeat=4):
            if abs(ms[a1] + ms[a2] - ms[a3] - ms[a4]) > 1e-9: continue
            k = ms[a4] - ms[a1]; A, dA, B, dB = Rr[a1, a4], dR[a1, a4], Rr[a2, a3], dR[a2, a3]
            T0[a1, a2, a3, a4] = I(A * B); L0[a1, a2, a3, a4] = I(ct * A * B)
            grad = lambda P, dP, Q, dQ: I(dP * dQ + k * k * P * Q / st ** 2)
            T1[a1, a2, a3, a4] = -grad(A, dA, B, dB)
            L1[a1, a2, a3, a4] = -0.5 * (grad(ct * A, ct * dA - st * A, B, dB) + grad(A, dA, ct * B, ct * dB - st * B))
        return T0, T1, L0, L1


    def lambda_H(mod, b0):
        """int cos(theta) h(r) on sector b0, plus fit info."""
        N = mod.N; s = (N - 1) / 2
        T0, T1, L0, L1 = tensors(s)
        a4 = lambda m: int(round(m + s))
        rows = []
        for m1, m2, m3 in itertools.product(np.arange(N) - s, repeat=3):
            m4 = m1 + m2 - m3
            if abs(m4) > s + 1e-9: continue
            Id, Il = OM.four_orbital(s, m1, m2, m3, m4); ix = (a4(m1), a4(m2), a4(m3), a4(m4))
            rows.append((Id, Il, T0[ix], T1[ix]))
        X = np.array(rows)
        al = float(X[:, 0] @ X[:, 2] / (X[:, 2] @ X[:, 2])); be = float(X[:, 1] @ X[:, 3] / (X[:, 3] @ X[:, 3]))
        res_d = float(np.max(np.abs(X[:, 0] - al * X[:, 2])) / np.max(np.abs(X[:, 0])))
        res_l = float(np.max(np.abs(X[:, 1] - be * X[:, 3])) / np.max(np.abs(X[:, 1])))
        orig = OM.four_orbital
        OM.four_orbital = lambda s_, m1, m2, m3, m4: (al * L0[a4(m1), a4(m2), a4(m3), a4(m4)], be * L1[a4(m1), a4(m2), a4(m3), a4(m4)])
        try:
            fl, orbs, koff, two, mu = OM.build_terms(C.CFG['model'], 3, N, 0.0, C.CFG['U'], 0.0, pairs=C.CFG['pairs'], twist=C.CFG['twist'])
        finally:
            OM.four_orbital = orig
        rm = lambda k: 4 * (k % N) + k // N
        two = [(rm(a), rm(b), rm(c), rm(d), v) for (a, b, c, d, v) in two]
        mu2 = np.zeros(4 * N)
        for k in range(4 * N):
            mu2[rm(k)] = mu[k]
        for i in range(N):                                       # field term h psi_0^+ psi_0, weight <cos theta>_m
            mu2[4 * i] += mod.h * (i - s) / (s + 1)
        return OM.build_H(b0, two, mu2), dict(alpha=al, beta=be, resid_delta=res_d, resid_lap=res_l)


    def main():
        N = int(sys.argv[1]); nev0 = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s {R.rss():5.2f}GB] {m}", flush=True)
        mod = C.Model(N); S = mod.secs; b0 = S[(0, 0, 1)]; bm = S[(0, 0, -1)]
        SECS = [(0, 1), (0, -1)]
        Hst = {}
        for (Qt, pt) in SECS:
            bt = S[(0, Qt, pt)]
            e, v = C.lowest(mod.H(bt), nev0 if pt > 0 else max(12, nev0 // 2))
            Hst[(Qt, pt)] = dict(e=e, v=v, L2=np.sum((C.jplus(bt, S[(1, Qt, pt)]) @ v) ** 2, 0),
                                 j2=np.sum((C.o3_raise(bt, S[(0, Qt + 1, -pt)]) @ v) ** 2, 0),
                                 c=np.einsum('ij,ij->j', v, C.cflip_vec(bt, v)))
        psi0 = Hst[(0, 1)]['v'][:, 0].copy(); E0 = Hst[(0, 1)]['e'][0]
        cvac = float(psi0 @ C.cflip_vec(b0, psi0))
        for k in Hst:
            Hst[k]['c'] = Hst[k]['c'] * cvac
        log(f"N={N}: H states done")
        h = N // 2; caps = list(range(1, h + 1)); dcaps = sorted({h, N - h})
        pair = min(((float(np.sum(np.abs(lam1(cc, N, ("V1", "pc"))))), cc) for cc in itertools.combinations(range(1, h), 2)))[1]
        wpair = lam1(pair, N, ("V1", "pc"))
        keys = {c: R.a_keys(c) for c in set(caps) | set(dcaps)}; Kb = {}
        for c in keys:
            Kb[c], _ = R.cap_K_blocks(psi0, R.block_index(b0.states, N, c, keys[c]))
        TS = {}
        for (Qt, pt) in SECS:
            V, L, cl = R.trial_space(S, psi0, Qt, pt, cvac, lambda m: None)
            TS[(Qt, pt)] = dict(V=V, L=L, c=cl, kb=R.rot_avg(S, V, L, Qt, pt, caps, Kb, keys), Cas=casimir(S, V, Qt, pt))
        T = TS[(0, 1)]; V, L, cl, Cas = T['V'], T['L'], T['c'], T['Cas']
        log(f"  trial spaces and kbar built; pair {pair} weights {np.round(wpair, 3).tolist()}")
        # ---- generators in B
        sym = lambda X: 0.5 * (X + X.T)
        gens = {"hemi": dipole(S, V, L, 0, 1, dcaps, Kb, keys),
                f"pair{pair}": sum(w * dipole(S, V, L, 0, 1, [x], Kb, keys) for x, w in zip(pair, wpair))}
        LH, fit = lambda_H(mod, b0)
        LamH = sym(V.T @ (LH @ V)); N00 = sym(V.T @ (C.density(b0, b0, 1, 0, C.E(0, 0)) @ V))
        c0 = V.T @ psi0
        r_ = (LamH @ c0) * (L == 1); u_ = (N00 @ c0) * (L == 1); alpha = -float(u_ @ r_ / (u_ @ u_))
        gens["H_density"] = LamH; gens["H_density+n00"] = LamH + alpha * N00
        log(f"  generators built; four_orbital = (a T0, b T1) fit: a={fit['alpha']:.6f} b={fit['beta']:.6f} "
            f"resid {fit['resid_delta']:.1e}/{fit['resid_lap']:.1e}; alpha(n00) = {alpha:.5f}")
        A = C.two_body_flavours()
        ops = {"X00": C.density(b0, bm, 0, 0, A['X0']), "X20": C.density(b0, bm, 2, 0, A['X0']),
               "S00": C.density(b0, b0, 0, 0, A['S0']), "S20": C.density(b0, b0, 2, 0, A['S0']),
               "S00p": C.density(bm, bm, 0, 0, A['S0']), "s00": C.density(b0, b0, 0, 0, A['s0']),
               "s20": C.density(b0, b0, 2, 0, A['s0']), "s00p": C.density(bm, bm, 0, 0, A['s0'])}
        H = Hst[(0, 1)]; Hm = Hst[(0, -1)]
        cH = V.T @ H['v']
        hp = lambda Lw, cw, jw, k: R.pick(H['e'], H['L2'], H['c'], H['j2'], None, Lw, cw, jw, k)
        iH = {"0": hp(0, 1, 0, 0), "s": hp(0, 1, 0, 1), "t": hp(0, 1, 6, 0), "T": hp(2, 1, 0, 0), "d2s": hp(2, 1, 0, 1),
              "ds": hp(1, 1, 0, 0)}
        DH = 3 * (H['e'] - E0) / (H['e'][iH["T"]] - E0)
        vH = {k: H['v'][:, i] for k, i in iH.items()}
        vH["phi"] = Hm['v'][:, R.pick(Hm['e'], Hm['L2'], Hm['c'], Hm['j2'], None, 0, 1, 2, 0)]
        iiT = np.nonzero((L == 2) & (cl == 1))[0]; jsT, _ = jsub(Cas, iiT, 0)
        iiL1 = np.nonzero((L == 1) & (cl == 1))[0]; js1, _ = jsub(Cas, iiL1, 0)

        def frac(u, ii, sub, target):
            w = sub @ (sub.T @ u[ii]); x = np.zeros(len(u)); x[ii] = w
            return float((x @ target) ** 2 / ((x @ x) * (target @ target)))

        res = {"N": N, "pair": list(pair), "w_pair": wpair.tolist(), "fit": fit, "alpha_n00": alpha,
               "DH": {k: float(DH[i]) for k, i in iH.items()}, "H": R.ope(vH, ops),
               "capture_d2s": float(cH[:, iH["d2s"]] @ cH[:, iH["d2s"]]), "gens": {}}
        # ---- reconstructed states per scheme (generator independent)
        REC = {}
        for name, (cc, cd) in R.combos_for(N).items():
            if name not in ("grow_C", "grow_G"):
                continue
            w = R.lam(cc, N, cd); P = {}
            for sec in SECS:
                Tq = TS[sec]; Lq, cq = Tq['L'], Tq['c']
                D = sum(wi * Tq['kb'][x] for x, wi in zip(cc, w)); n = len(Lq); ev = np.zeros(n); U = np.zeros((n, n))
                for key in set(zip(Lq.tolist(), cq.tolist())):
                    ii = np.nonzero((Lq == key[0]) & (cq == key[1]))[0]
                    e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
                P[sec] = dict(ev=ev, U=U, j2=np.einsum('ij,ij->j', U, Tq['Cas'] @ U), D=D, L=Lq, c=cq)
            rp = lambda Pq, Lw, cw, jw, k: R.pick(Pq['ev'], (Pq['L'] * (Pq['L'] + 1)).astype(float), Pq['c'].astype(float), Pq['j2'], None, Lw, cw, jw, k)
            P0, Pm = P[(0, 1)], P[(0, -1)]
            ir = {k: rp(P0, *a) for k, a in {"0": (0, 1, 0, 0), "s": (0, 1, 0, 1), "t": (0, 1, 6, 0), "T": (2, 1, 0, 0), "ds": (1, 1, 0, 0)}.items()}
            co = {k: P0['U'][:, i] for k, i in ir.items()}
            Rs = {k: V @ x for k, x in co.items()}; Rs["phi"] = TS[(0, -1)]['V'] @ Pm['U'][:, rp(Pm, 0, 1, 2, 0)]
            REC[name] = dict(co=co, Rs=Rs, DT=jsT.T @ P0['D'][np.ix_(iiT, iiT)] @ jsT)
        for g, Lam in gens.items():
            row = {"vac": float(np.linalg.norm((Lam @ c0)[iiL1]) / np.linalg.norm((Lam @ cH[:, iH["s"]])[iiL1])),
                   "F_s_ds_Hinput": frac(Lam @ cH[:, iH["s"]], iiL1, js1, cH[:, iH["ds"]]),
                   "F_d_Hinput": frac(Lam @ cH[:, iH["ds"]], iiT, jsT, cH[:, iH["d2s"]])}
            LdT = cH[:, iH["ds"]] @ Lam @ cH[:, iH["T"]]; Ldd = cH[:, iH["ds"]] @ Lam @ cH[:, iH["d2s"]]
            kT = LdT * (1 - DH[iH["ds"]] + DH[iH["T"]]) / 2; kd = Ldd * (1 - DH[iH["ds"]] + DH[iH["d2s"]]) / 2
            ph = np.arctan2(-kT, kd); Tsel = np.cos(ph) * vH["T"] + np.sin(ph) * vH["d2s"]
            row["T_sel"] = dict(R.ope(dict(vH, T=Tsel), ops), w_d2s=float(np.sin(ph) ** 2))
            for name, rc in REC.items():
                dv = jsT.T @ (Lam @ rc['co']["ds"])[iiT]; dv /= np.linalg.norm(dv)
                dfull = np.zeros(len(L)); dfull[iiT] = jsT @ dv
                t, _ = lowest_orth(rc['DT'], dv); xT = np.zeros(len(L)); xT[iiT] = jsT @ t; Tp = V @ xT
                row[name] = dict(R.ope(dict(rc['Rs'], T=Tp), ops), F_d=float(((V @ dfull) @ vH["d2s"]) ** 2),
                                 F_T=float((vH["T"] @ Tp) ** 2), w_d2s=float((vH["d2s"] @ Tp) ** 2),
                                 before=dict(R.ope(rc['Rs'], ops), F_T=float((vH["T"] @ rc['Rs']["T"]) ** 2),
                                             w_d2s=float((vH["d2s"] @ rc['Rs']["T"]) ** 2)))
            res["gens"][g] = row
            log(f"  {g:14s} |L0|/|Ls| {row['vac']:.3f} s->ds {row['F_s_ds_Hinput']:.4f} F_d(H) {row['F_d_Hinput']:.4f} | "
                f"T_sel w {row['T_sel']['w_d2s']:.4f} f_phiphiT {row['T_sel']['f_phiphiT']:.4f} | proj C {row['grow_C']['f_phiphiT']:.4f} "
                f"G {row['grow_G']['f_phiphiT']:.4f} (w {row['grow_C']['w_d2s']:.4f}/{row['grow_G']['w_d2s']:.4f}) | T_H {res['H']['f_phiphiT']:.4f}")
        path = os.path.join(HERE, "data", f"o3_tsel_N{N}.json"); json.dump(res, open(path, "w"), indent=1)
        log(f"done -> {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def fm_o3():
    """Scheme F (full modular Hamiltonian) for the O(3) Wilson-Fisher example of the Letter (exact diagonalization).

Runs the production pipeline of examples/o3_wf/o3_drec.py (H states, trial spaces, dense caps <= N/2, analysis)
and adds the complement cap N - l_F in low-rank form (fm_drec.cap_lowrank / gram_lowrank), rotation-averaged with
the same M = -2..2 ladders.  Scheme F enters o3_drec.analyse as a third combination with
    D = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F),  Vhat = -2 pi cot theta,
l_F = N/2 - 1 (even N), (N-1)/2 (odd N).  Schemes C and G (grow_C, grow_G) are recomputed at each floor.
The estimators of Table III are f_phiphit[nX] (vector probe n^phi) and f_phiphit[nS] (tensor probe n^t).
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_o3.py N [nev0=40]
       -> full_modular/data/fm_o3_N{N}.json

[research file: eb_drec/full_modular/fm_o3.py]
    """
    import os, sys, json, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_o3.py')))
    EB = os.path.dirname(HERE)
    O3 = os.path.join(EB, "examples", "o3_wf")
    sys.path.insert(0, O3)
    D3 = globals()['o3_drec']()   # was: import o3_drec as D3
    C = globals()['o3core']()   # was: import o3core as C
    sys.path.insert(0, HERE)
    _fm_drec = bootstrap.fm_drec(); cap_lowrank, gram_lowrank, geo_hat = _fm_drec.cap_lowrank, _fm_drec.gram_lowrank, _fm_drec.geo_hat   # was: from fm_drec import cap_lowrank, gram_lowrank, geo_hat

    FLOORS = (1e-10, 1e-14, 1e-16)


    def rot_avg_lowrank(S, V, L, Qt, pt, c, LR, kmin, keys):
        """Rotation average of a low-rank cap (and of its kernel projector), as o3_drec.rot_avg."""
        n = V.shape[1]; N = S.N
        tot = np.zeros((n, n)); ker = np.zeros((n, n))
        for direction in (+1, -1):
            ix = np.arange(n); Vm = V
            for mabs in range(0, 3):
                m = direction * mabs
                if mabs > 0:
                    keep = np.nonzero(L[ix] >= mabs)[0]; Ls = L[ix[keep]]
                    mp = m - direction
                    Op = C.jplus(S[(mp, Qt, pt)], S[(m, Qt, pt)]) if direction > 0 else C.jminus(S[(mp, Qt, pt)], S[(m, Qt, pt)])
                    Vm = (Op @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - mp * m)[None, :]; ix = ix[keep]
                elif direction < 0:
                    continue
                if Vm.shape[1] == 0:
                    break
                GK, GKer = gram_lowrank(Vm, D3.block_index(S[(m, Qt, pt)].states, N, c, keys), LR, kmin)
                tot[np.ix_(ix, ix)] += GK; ker[np.ix_(ix, ix)] += GKer
        nrm = (L[:, None] == L[None, :]) / (2 * L[:, None] + 1)
        sym = lambda t: (t + t.T) / 2
        return sym(tot * nrm), sym(ker * nrm)


    def main():
        N = int(sys.argv[1]); nev0 = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s {D3.rss():5.2f}GB] {m}", flush=True)
        h = N // 2; lF = h - 1 if N % 2 == 0 else h; cF = N - lF
        Vh = geo_hat(lF, N)["V"]
        mod = C.Model(N); S = mod.secs; b0 = S[(0, 0, 1)]
        log(f"N={N} h_c={mod.h:.6f} dim(Q0,P3+)={b0.dim}; scheme F caps ({lF}, {cF}), Vhat {Vh:.4f}")
        nevs = {(0, 1): nev0, (0, -1): max(12, nev0 // 2), (2, 1): 8}
        Hst = {}
        for (Qt, pt) in D3.FINAL:                              # as o3_drec.main
            bt = S[(0, Qt, pt)]
            e, v = C.lowest(mod.H(bt), nevs[(Qt, pt)])
            Ll = np.sum((C.jplus(bt, S[(1, Qt, pt)]) @ v) ** 2, 0)
            O = C.o3_raise(bt, S[(0, Qt + 1, -pt)])
            j2 = np.sum((O @ v) ** 2, 0) + Qt * (Qt + 1)
            cc = np.einsum('ij,ij->j', v, C.cflip_vec(bt, v)) if Qt == 0 else np.zeros(len(e))
            Hst[(Qt, pt)] = dict(e=e, v=v, L2=Ll, j2=j2, c=cc)
            log(f"  H (Q{Qt},P{pt:+d}) dim {bt.dim}: {len(e)} states")
        E0 = Hst[(0, 1)]['e'][0]; psi0 = Hst[(0, 1)]['v'][:, 0].copy()
        cvac = float(psi0 @ C.cflip_vec(b0, psi0))
        for k in Hst:
            if k[0] == 0:
                Hst[k]['c'] = Hst[k]['c'] * cvac
        small = sorted({h - 2, h - 1, h, lF})
        keys = {c: D3.a_keys(c) for c in small + [cF]}
        trial = {}
        for (Qt, pt) in D3.FINAL:
            trial[(Qt, pt)] = D3.trial_space(S, psi0, Qt, pt, cvac, log)
        orig_lam, orig_combos = D3.lam, D3.combos_for
        D3.lam = lambda cc, n, cd: (np.array([1 / Vh, -1 / Vh]) if tuple(cd) == ("F",) else orig_lam(cc, n, cd))
        D3.combos_for = lambda n: {"grow_C": ((h - 2, h - 1, h), ("V", "dA", "C")),
                                   "grow_G": ((h - 2, h - 1, h), ("V", "dA", "G")), "F": ((lF, cF), ("F",))}
        out = {"N": N, "lF": lF, "cF": cF, "Vhat": Vh}
        for f in FLOORS:
            D3.FLOOR = f
            Kb, SA = {}, {}
            for c in small:
                Kb[c], SA[c] = D3.cap_K_blocks(psi0, D3.block_index(b0.states, N, c, keys[c]))
            LR, kmin = cap_lowrank(psi0, D3.block_index(b0.states, N, cF, keys[cF]), f)
            SA[cF] = SA[lF]                                    # purity: same Schmidt spectrum
            TS, kers = {}, {}
            for sec in D3.FINAL:
                V, L, cl = trial[sec]
                kb = D3.rot_avg(S, V, L, sec[0], sec[1], small, Kb, keys)
                kb[cF], kers[sec] = rot_avg_lowrank(S, V, L, sec[0], sec[1], cF, LR, kmin, keys[cF])
                TS[sec] = dict(V=V, L=L, c=cl, kb=kb)
            u0 = TS[(0, 1)]['V'].T @ psi0
            khat0 = TS[(0, 1)]['kb'][lF] - TS[(0, 1)]['kb'][cF]
            vac_res = float(np.linalg.norm(khat0 @ u0) / np.linalg.norm(khat0, 2))
            log(f"floor {f:g}: caps built, vacuum residual of Khat {vac_res:.1e}")
            res = D3.analyse(N, mod, S, Hst, TS, small + [cF], SA, E0, cvac, log)
            res["F"]["vac_residual"] = vac_res
            out[f"{f:g}"] = res
        D3.lam, D3.combos_for = orig_lam, orig_combos
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        path = os.path.join(HERE, "data", f"fm_o3_N{N}.json")
        json.dump(out, open(path, "w"), indent=1, default=float)
        keys_o = ["f_phiphit[nX]", "f_phiphit[nS]", "f_phiphis", "f_ttt[nS]", "f_tts[nS]", "f_phiphiT"]
        print(f"\nO(3) N={N}: |f| (vacuum rec)")
        print(f"{'':14s} " + " ".join(f"{k:>14s}" for k in keys_o))
        r0 = out["1e-14"]
        print(f"{'H':14s} " + " ".join(f"{r0['H']['ope'].get(k, np.nan):14.4f}" for k in keys_o))
        for f in FLOORS:
            for s in ("grow_C", "grow_G", "F"):
                r = out[f"{f:g}"][s]
                print(f"{s+' '+format(f,'g'):14s} " + " ".join(f"{r['ope_recvac'].get(k, np.nan):14.4f}" for k in keys_o))
        print("levels (T-calibrated; F also raw = E in D units)")
        lv = ["phi", "t", "s", "J", "T"]
        print(f"{'H':14s} " + " ".join(f"{r0['H']['Delta_T'].get(k, np.nan):8.3f}" for k in lv))
        for f in FLOORS:
            r = out[f"{f:g}"]
            print(f"{'G '+format(f,'g'):14s} " + " ".join(f"{r['grow_G']['Delta_T'].get(k, np.nan):8.3f}" for k in lv))
            print(f"{'F '+format(f,'g'):14s} " + " ".join(f"{r['F']['Delta_T'].get(k, np.nan):8.3f}" for k in lv))
            print(f"{'F raw '+format(f,'g'):14s} " + " ".join(f"{r['F']['E'].get(k, np.nan):8.3f}" for k in lv)
                  + "   fid " + " ".join(f"{k}:{r['F']['fid'].get(k, np.nan):.4f}" for k in lv))
        log(f"-> {os.path.relpath(path, EB)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def fm_o3_desc():
    """Descendant-projected stress tensor with scheme F for the O(3) Wilson-Fisher example (Letter App. C, Table III).

The production numbers (Table III, rows 'projected') come from ../examples/o3_wf/o3_tsel.py with the generator
'hemi' = (K_A - K_Abar)^(1) = K_h^(1) + K_{N-h}^(1), h = N//2.  This script repeats that branch of o3_tsel.main line by
line (H states, trial spaces (Q0, P+-), T_sel, d = (L2, j0, C+) part of B_z|ds_rec>, T_proj = lowest D_rec state
orthogonal to d) for the schemes C, G and F{pmin}:
  D_F = (Kbar_{l_F} - Kbar_{N-l_F}) / Vhat(l_F),  l_F = N/2 - 1 (even N), (N-1)/2 (odd N),
with cap l_F dense (o3_drec.cap_K_blocks at floor pmin) and cap N - l_F in low-rank form (fm_o3.rot_avg_lowrank).
The other generators of o3_tsel (pair, H_density) are not computed.
Checks: C, G (T_sel and T_proj) against examples/o3_wf/data/o3_tsel_N{N}.json 'hemi'; F before projection against
full_modular/data/fm_o3_N{N}.json.
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_o3_desc.py N [nev0=40]
       -> full_modular/data/fm_o3_tsel_N{N}.json

[research file: eb_drec/full_modular/fm_o3_desc.py]
    """
    import os, sys, json, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_o3_desc.py')))
    EB = os.path.dirname(HERE)
    O3 = os.path.join(EB, "examples", "o3_wf")
    sys.path.insert(0, O3); sys.path.insert(0, HERE)
    C = globals()['o3core']()   # was: import o3core as C
    R = globals()['o3_drec']()   # was: import o3_drec as R
    _o3_tproj = globals()['o3_tproj'](); dipole, casimir, jsub, lowest_orth = _o3_tproj.dipole, _o3_tproj.casimir, _o3_tproj.jsub, _o3_tproj.lowest_orth   # was: from o3_tproj import dipole, casimir, jsub, lowest_orth
    _fm_o3 = globals()['fm_o3'](); rot_avg_lowrank = _fm_o3.rot_avg_lowrank   # was: from fm_o3 import rot_avg_lowrank
    _fm_drec = bootstrap.fm_drec(); cap_lowrank, geo_hat = _fm_drec.cap_lowrank, _fm_drec.geo_hat   # was: from fm_drec import cap_lowrank, geo_hat

    FLOORS = (1e-10, 1e-14, 1e-16)
    KEYS = ("f_phiphiT", "f_ttT", "f_ssT")


    def main():
        N = int(sys.argv[1]); nev0 = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s {R.rss():5.2f}GB] {m}", flush=True)
        assert R.FLOOR == 1e-14
        h = N // 2; lF = h - 1 if N % 2 == 0 else h; cF = N - lF; VH = geo_hat(lF, N)["V"]
        mod = C.Model(N); S = mod.secs; b0 = S[(0, 0, 1)]; bm = S[(0, 0, -1)]
        SECS = [(0, 1), (0, -1)]
        Hst = {}
        for (Qt, pt) in SECS:                                     # as o3_tsel.main
            bt = S[(0, Qt, pt)]
            e, v = C.lowest(mod.H(bt), nev0 if pt > 0 else max(12, nev0 // 2))
            Hst[(Qt, pt)] = dict(e=e, v=v, L2=np.sum((C.jplus(bt, S[(1, Qt, pt)]) @ v) ** 2, 0),
                                 j2=np.sum((C.o3_raise(bt, S[(0, Qt + 1, -pt)]) @ v) ** 2, 0),
                                 c=np.einsum('ij,ij->j', v, C.cflip_vec(bt, v)))
        psi0 = Hst[(0, 1)]['v'][:, 0].copy(); E0 = Hst[(0, 1)]['e'][0]
        cvac = float(psi0 @ C.cflip_vec(b0, psi0))
        for k in Hst:
            Hst[k]['c'] = Hst[k]['c'] * cvac
        log(f"N={N}: H states done; scheme F caps ({lF}, {cF}), Vhat {VH:.4f}")
        kcaps = sorted({h - 2, h - 1, h, lF}); dcaps = sorted({h, N - h})
        keys = {c: R.a_keys(c) for c in set(kcaps) | set(dcaps) | {cF}}
        Kb = {c: R.cap_K_blocks(psi0, R.block_index(b0.states, N, c, keys[c]))[0] for c in set(kcaps) | set(dcaps)}
        TS = {}
        for (Qt, pt) in SECS:
            V, L, cl = R.trial_space(S, psi0, Qt, pt, cvac, lambda m: None)
            TS[(Qt, pt)] = dict(V=V, L=L, c=cl, kb=R.rot_avg(S, V, L, Qt, pt, kcaps, Kb, keys), Cas=casimir(S, V, Qt, pt))
        log("trial spaces and Kbar (C, G) built")
        # scheme F at each floor
        DF, chk = {f: {} for f in FLOORS}, {}
        for f in FLOORS:
            R.FLOOR = f
            KbF = {lF: R.cap_K_blocks(psi0, R.block_index(b0.states, N, lF, keys[lF]))[0]}
            LR, kmin = cap_lowrank(psi0, R.block_index(b0.states, N, cF, keys[cF]), f)
            for sec in SECS:
                Tq = TS[sec]
                kl = R.rot_avg(S, Tq['V'], Tq['L'], sec[0], sec[1], [lF], KbF, keys)[lF]
                kc, _ = rot_avg_lowrank(S, Tq['V'], Tq['L'], sec[0], sec[1], cF, LR, kmin, keys[cF])
                DF[f][sec] = (kl - kc) / VH
                if f == 1e-14:
                    chk[str(sec)] = float(np.abs(kl - Tq['kb'][lF]).max() / np.abs(Tq['kb'][lF]).max())
            log(f"scheme F at floor {f:g} built")
        R.FLOOR = 1e-14
        T = TS[(0, 1)]; V, L, cl, Cas = T['V'], T['L'], T['c'], T['Cas']
        Lam = dipole(S, V, L, 0, 1, dcaps, Kb, keys)                 # 'hemi'
        A = C.two_body_flavours()
        ops = {"X00": C.density(b0, bm, 0, 0, A['X0']), "X20": C.density(b0, bm, 2, 0, A['X0']),
               "S00": C.density(b0, b0, 0, 0, A['S0']), "S20": C.density(b0, b0, 2, 0, A['S0']),
               "S00p": C.density(bm, bm, 0, 0, A['S0']), "s00": C.density(b0, b0, 0, 0, A['s0']),
               "s20": C.density(b0, b0, 2, 0, A['s0']), "s00p": C.density(bm, bm, 0, 0, A['s0'])}
        H = Hst[(0, 1)]; Hm = Hst[(0, -1)]
        cH = V.T @ H['v']
        hp = lambda Lw, cw, jw, k: R.pick(H['e'], H['L2'], H['c'], H['j2'], None, Lw, cw, jw, k)
        iH = {"0": hp(0, 1, 0, 0), "s": hp(0, 1, 0, 1), "t": hp(0, 1, 6, 0), "T": hp(2, 1, 0, 0), "d2s": hp(2, 1, 0, 1),
              "ds": hp(1, 1, 0, 0)}
        DH = 3 * (H['e'] - E0) / (H['e'][iH["T"]] - E0)
        vH = {k: H['v'][:, i] for k, i in iH.items()}
        vH["phi"] = Hm['v'][:, R.pick(Hm['e'], Hm['L2'], Hm['c'], Hm['j2'], None, 0, 1, 2, 0)]
        iiT = np.nonzero((L == 2) & (cl == 1))[0]; jsT, _ = jsub(Cas, iiT, 0)
        iiL1 = np.nonzero((L == 1) & (cl == 1))[0]
        c0 = V.T @ psi0
        res = {"N": N, "lF": lF, "cF": cF, "Vhat": VH, "check_lowrank_lF": chk,
               "DH": {k: float(DH[i]) for k, i in iH.items()}, "H": R.ope(vH, ops),
               "vac_hemi": float(np.linalg.norm((Lam @ c0)[iiL1]) / np.linalg.norm((Lam @ cH[:, iH["s"]])[iiL1]))}
        LdT = cH[:, iH["ds"]] @ Lam @ cH[:, iH["T"]]; Ldd = cH[:, iH["ds"]] @ Lam @ cH[:, iH["d2s"]]
        kT = LdT * (1 - DH[iH["ds"]] + DH[iH["T"]]) / 2; kd = Ldd * (1 - DH[iH["ds"]] + DH[iH["d2s"]]) / 2
        ph = np.arctan2(-kT, kd); Tsel = np.cos(ph) * vH["T"] + np.sin(ph) * vH["d2s"]
        res["T_sel"] = dict(R.ope(dict(vH, T=Tsel), ops), w_d2s=float(np.sin(ph) ** 2))
        schemes = {}
        for name, (cc, cd) in R.combos_for(N).items():
            if name in ("grow_C", "grow_G"):
                w = R.lam(cc, N, cd)
                schemes[name] = {sec: sum(wi * TS[sec]['kb'][x] for x, wi in zip(cc, w)) for sec in SECS}
        for f in FLOORS:
            schemes[f"F{f:g}"] = DF[f]
        for name, Dd in schemes.items():
            P = {}
            for sec in SECS:
                Tq = TS[sec]; Lq, cq = Tq['L'], Tq['c']; D = Dd[sec]; n = len(Lq)
                ev = np.zeros(n); U = np.zeros((n, n))
                for key in set(zip(Lq.tolist(), cq.tolist())):
                    ii = np.nonzero((Lq == key[0]) & (cq == key[1]))[0]
                    e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
                P[sec] = dict(ev=ev, U=U, j2=np.einsum('ij,ij->j', U, Tq['Cas'] @ U), D=D, L=Lq, c=cq)
            rp = lambda Pq, Lw, cw, jw, k: R.pick(Pq['ev'], (Pq['L'] * (Pq['L'] + 1)).astype(float), Pq['c'].astype(float),
                                                  Pq['j2'], None, Lw, cw, jw, k)
            P0, Pm = P[(0, 1)], P[(0, -1)]
            ir = {k: rp(P0, *a) for k, a in {"0": (0, 1, 0, 0), "s": (0, 1, 0, 1), "t": (0, 1, 6, 0), "T": (2, 1, 0, 0),
                                             "ds": (1, 1, 0, 0)}.items()}
            co = {k: P0['U'][:, i] for k, i in ir.items()}
            Rs = {k: V @ x for k, x in co.items()}; Rs["phi"] = TS[(0, -1)]['V'] @ Pm['U'][:, rp(Pm, 0, 1, 2, 0)]
            DT = jsT.T @ P0['D'][np.ix_(iiT, iiT)] @ jsT
            dv = jsT.T @ (Lam @ co["ds"])[iiT]; dv /= np.linalg.norm(dv)
            dfull = np.zeros(len(L)); dfull[iiT] = jsT @ dv
            t, _ = lowest_orth(DT, dv); xT = np.zeros(len(L)); xT[iiT] = jsT @ t; Tp = V @ xT
            res[name] = dict(R.ope(dict(Rs, T=Tp), ops), F_d=float(((V @ dfull) @ vH["d2s"]) ** 2),
                             F_T=float((vH["T"] @ Tp) ** 2), w_d2s=float((vH["d2s"] @ Tp) ** 2),
                             F_Tsel=float((Tsel @ Tp) ** 2),
                             before=dict(R.ope(Rs, ops), F_T=float((vH["T"] @ Rs["T"]) ** 2),
                                         w_d2s=float((vH["d2s"] @ Rs["T"]) ** 2), F_Tsel=float((Tsel @ Rs["T"]) ** 2)))
        # checks against production o3_tsel (hemi) and the unprojected scheme-F run
        pth = os.path.join(O3, "data", f"o3_tsel_N{N}.json")
        if os.path.exists(pth):
            g = json.load(open(pth))["gens"]["hemi"]
            res["check_vs_o3_tsel"] = max(abs(abs(res[s][k]) - abs(g[s][k])) for s in ("grow_C", "grow_G") for k in KEYS)
            res["check_Tsel_vs_o3_tsel"] = max(abs(abs(res["T_sel"][k]) - abs(g["T_sel"][k])) for k in KEYS)
        pth = os.path.join(HERE, "data", f"fm_o3_N{N}.json")
        if os.path.exists(pth):
            fo = json.load(open(pth))
            try:
                res["check_F_before_vs_fm_o3"] = max(abs(abs(res[f"F{f:g}"]["before"][k]) - abs(fo[f"{f:g}"]["F"]["ope_recvac"][k]))
                                                     for f in FLOORS for k in KEYS)
            except (KeyError, TypeError):
                res["check_F_before_vs_fm_o3"] = "layout differs"
        path = os.path.join(HERE, "data", f"fm_o3_tsel_N{N}.json")
        json.dump(res, open(path, "w"), indent=1, default=float)
        print(f"\n=== O(3) N={N}, scheme F caps ({lF}, {cF}); checks: low-rank l_F {chk}, "
              f"C/G vs o3_tsel {res.get('check_vs_o3_tsel')}, T_sel vs o3_tsel {res.get('check_Tsel_vs_o3_tsel')}, "
              f"F before vs fm_o3 {res.get('check_F_before_vs_fm_o3')}")
        print(f"  {'':12s} " + " ".join(f"{k:>10s}" for k in KEYS) + "   F_T    w_d2s  F(Tsel)")
        print(f"  {'H':12s} " + " ".join(f"{abs(res['H'][k]):10.4f}" for k in KEYS))
        print(f"  {'T_sel':12s} " + " ".join(f"{abs(res['T_sel'][k]):10.4f}" for k in KEYS) + f"          {res['T_sel']['w_d2s']:.4f}")
        for name in schemes:
            for lab, r in (("before", res[name]["before"]), ("proj", res[name])):
                print(f"  {name[:8] + ' ' + lab:12s} " + " ".join(f"{abs(r[k]):10.4f}" for k in KEYS)
                      + f"  {r['F_T']:.4f} {r['w_d2s']:.4f} {r['F_Tsel']:.4f}")
        log(f"-> {os.path.relpath(path, EB)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def o3_dmrg9():
    """DMRG validation of the O(3) D_rec route against ED (N = 9).

gs    : DMRG ground state on the orbital-major chain of twist/dmrg_twist.py (site 4a+f = o3core mode), then
        the cap Schmidt data at the top-cap bonds as dense vectors, then the o3_drec pipeline with the cap K
        taken from DMRG.  The trial space still comes from the ED vacuum, so this isolates the cap-K step
        (the one that needs the deep entanglement spectrum).  Compares rho_A with ED block by block.
hside : DMRG lowest states per (Q, L_z, P3) sector; gaps against the ED gaps in data/o3_drec_N{N}.json.
usage: python -B o3_dmrg9.py gs N chi floor1,floor2,...   |   python -B o3_dmrg9.py hside N chi
       python -B o3_dmrg9.py save N chi name[:k] [ortho1.pkl,...]   (name in SECTORS; pickles the MPS)
outputs: data/o3_dmrg_N{N}_chi{chi}_{mode}.json, data/o3_drec_N{N}_dmrg{chi}_f{floor}.json

[research file: eb_drec/examples/o3_wf/o3_dmrg9.py]
    """
    import os, sys, json, time, gc, resource
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_dmrg9.py'))); FS = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
    sys.path[:0] = [HERE, os.path.join(FS, 'twist'), FS]
    C = globals()['o3core']()   # was: import o3core as C

    rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    T0 = time.time()
    log = lambda m: print(f"[{time.time()-T0:6.0f}s {rss():5.2f}GB] {m}", flush=True)
    SW = [int(x) for x in os.environ.get('EB_SWEEPS', '14,22,30').split(',')]   # mixer off after, min, max sweeps
    MPO_TOL = float(os.environ.get('EB_MPO_TOL', '0'))     # 0: exact MPO, no SVD compression
    SECTORS = {'vac': [[0], 0, [1]], 'phi': [[0], 0, [-1]], 'dphi': [[0], 1, [-1]], 't++': [[2], 0, [1]], 'J': [[0], 1, [1]]}


    def dmrg(N, chi, sector, ortho=()):
        from tenpy.models.model import MPOModel
        from tenpy.networks.mps import MPS
        from tenpy.algorithms import dmrg as tdmrg
        _dmrg_jobs = dmrg.dmrg_jobs(); on_problem = _dmrg_jobs.on_problem   # was: from dmrg_jobs import on_problem
        _dmrg_twist = dmrg.dmrg_twist(); build_model, compress_mpo, product_state = _dmrg_twist.build_model, _dmrg_twist.compress_mpo, _dmrg_twist.product_state   # was: from dmrg_twist import build_model, compress_mpo, product_state
        mode_m, charges, names, mods, terms, onsite, occ = on_problem('o3wf', N, 0.0, sector, C.h_crit(N))
        shift = 2.0 if ortho else 0.0                 # projected-out directions sit at 0: push the sector below it
        onsite = [v - shift for v in onsite]
        model, order = build_model(mode_m, charges, names, terms, onsite, mods=mods)
        assert all(p == 4 * (k % N) + k // N for p, k in enumerate(order)), "chain is not o3core mode order"
        mc = MPOModel(model.lat, model.H_MPO if MPO_TOL == 0 else compress_mpo(model.H_MPO, MPO_TOL))
        psi = MPS.from_product_state(mc.lat.mps_sites(), product_state(order, set(occ)), bc='finite')
        params = {'mixer': True, 'mixer_params': {'amplitude': 1e-5, 'decay': 1.5, 'disable_after': SW[0]},
                  'max_E_err': 1e-13, 'max_S_err': 1e-10, 'min_sweeps': SW[1], 'max_sweeps': SW[2],
                  'lanczos_params': {'N_min': 4, 'N_max': 60, 'P_tol': 1e-15, 'reortho': True},
                  'trunc_params': {'chi_max': chi, 'svd_min': 1e-12, 'trunc_cut': None},
                  'chi_list': {0: min(64, chi), 2: min(200, chi), 4: chi}, 'combine': True}
        eng = tdmrg.TwoSiteDMRGEngine(psi, mc, params, orthogonal_to=list(ortho))
        E, psi = eng.run()
        E = E + shift * len(occ)
        st = eng.sweep_stats
        info = dict(sector=sector, chain_charges=[list(map(int, charges[k])) for k in order], E=float(E), sweeps=len(st['E']), max_trunc_err=float(st['max_trunc_err'][-1]),
                    chi_max_reached=int(max(psi.chi)), E_sweeps=[float(x) for x in st['E']])
        return psi, info


    def cap_vectors(psi, N, l):
        """Schmidt values^2 w and dense right Schmidt vectors R[alpha, A] at the bond after the bottom N-l orbitals;
        A = sum_j n_j 2^j over the cap modes 4(N-l)+j, the o3core cap index."""
        b = 4 * (N - l); L = psi.L
        R = None
        for i in range(L - 1, b - 1, -1):
            B = psi.get_B(i, 'B').itranspose(['vL', 'p', 'vR']).to_ndarray()
            R = B[:, :, 0] if R is None else np.tensordot(B, R, axes=(2, 0))
        R = R.transpose([0] + list(range(R.ndim - 1, 0, -1))).reshape(R.shape[0], -1)
        s = psi.get_SL(b); w = np.asarray(s) ** 2
        imag = float(np.abs(R.imag).max()) if np.iscomplexobj(R) else 0.0
        return w / w.sum(), np.real(R), imag


    def gs_mode(N, chi, floors):
        psi, info = dmrg(N, chi, SECTORS['vac'])
        info['E_ED'] = json.load(open(os.path.join(HERE, 'data', f'es_counts_N{N}.json')))['E0']
        info['rss_after_dmrg'] = rss()
        log(f"DMRG chi={chi}: E={info['E']:.12f} (ED {info['E_ED']:.12f}, diff {info['E']-info['E_ED']:.2e}), "
            f"sweeps {info['sweeps']}, trunc {info['max_trunc_err']:.1e}, chi reached {info['chi_max_reached']}")
        CAP = {}
        for l in range(1, N // 2 + 1):
            w, R, im = cap_vectors(psi, N, l)
            orth = float(np.abs(R @ R.T - np.eye(len(w))).max())
            CAP[l] = (w, R); info.setdefault('caps', {})[l] = dict(chi=len(w), orth_err=orth, imag=im)
            log(f"  cap l={l}: chi {len(w)}, |RR^T - 1| {orth:.1e}, imag {im:.1e}")
        del psi; gc.collect()

        D = globals()['o3_drec']()   # was: import o3_drec as D
        keysc = {l: D.a_keys(l) for l in CAP}
        last = {}; _bi = D.block_index
        def bi(states, N_, lA, keys_a):
            last['l'] = lA
            return _bi(states, N_, lA, keys_a)

        def capK(psi_ed, bidx):
            l = last['l']; w, R = CAP[l]; c = -np.log(D.FLOOR)
            Kb, wed, wdm, tdist, nsel = {}, [], [], 0.0, 0
            for k, (idx, ia, ib, dA, dB) in bidx.items():
                alist = np.nonzero(keysc[l] == k)[0]
                Rk = R[:, alist]; sel = np.sum(Rk ** 2, 1) > 0.5
                U = Rk[sel].T; ww = w[sel]; nsel += int(sel.sum())
                Kb[k] = c * np.eye(dA) + (U * (-np.log(np.clip(ww, D.FLOOR, None)) - c)) @ U.T
                P = np.zeros((dA, dB)); P[ia, ib] = psi_ed[idx]; red = P @ P.T
                tdist += float(np.abs(np.linalg.eigvalsh(red - (U * ww) @ U.T)).sum())
                wed.append(np.linalg.eigvalsh(red)); wdm.append(ww)
            wed = np.sort(np.concatenate(wed))[::-1]; wed /= wed.sum()
            wdm = np.sort(np.concatenate(wdm))[::-1]; wdm = np.pad(wdm, (0, max(0, len(wed) - len(wdm))))[:len(wed)]
            rel = {f"{t:.0e}": float(np.max(np.abs(wdm[wed > t] / wed[wed > t] - 1))) for t in (1e-6, 1e-8, 1e-10)}
            info['caps'][l].update(trace_dist=tdist, rel_err_eigs=rel, n_in_blocks=nsel)
            log(f"  cap l={l}: ||rho_DMRG - rho_ED||_1 = {tdist:.2e}; max rel. error of eigenvalues above "
                + ", ".join(f"{t}: {v:.1e}" for t, v in rel.items()))
            S = float(-(w[w > 1e-300] * np.log(w[w > 1e-300])).sum())
            return Kb, S

        D.block_index = bi; D.cap_K_blocks = capK
        for f in floors:
            D.FLOOR = f
            D.tag = lambda: f"_dmrg{chi}_f{D.FLOOR:g}"
            sys.argv = ['o3_drec.py', str(N), '40']
            log(f"--- o3_drec with DMRG cap K, p_min = {f:g}")
            D.main()
        info['rss_peak'] = rss()
        json.dump(info, open(os.path.join(HERE, 'data', f'o3_dmrg_N{N}_chi{chi}_gs.json'), 'w'), indent=1)


    def hside_mode(N, chi):
        ref = json.load(open(os.path.join(HERE, 'data', f'o3_drec_N{N}.json')))['H']['E']
        out = {}
        for name, sec in SECTORS.items():
            _, info = dmrg(N, chi, sec); out[name] = info
            log(f"  {name:5s} sector {sec}: E = {info['E']:.12f}, trunc {info['max_trunc_err']:.1e}, sweeps {info['sweeps']}")
        E0 = out['vac']['E']
        for name in out:
            if name != 'vac':
                g = out[name]['E'] - E0; out[name].update(gap=g, gap_ED=ref[name], rel=g / ref[name] - 1)
                log(f"  gap {name:5s}: DMRG {g:.8f}  ED {ref[name]:.8f}  rel {g/ref[name]-1:+.1e}")
        d = lambda x: out[x]['gap']
        out['Delta_phi_from_dphi'] = d('phi') / (d('dphi') - d('phi'))
        out['rss_peak'] = rss()
        log(f"  Delta_phi = phi/(dphi-phi) = {out['Delta_phi_from_dphi']:.6f}")
        json.dump(out, open(os.path.join(HERE, 'data', f'o3_dmrg_N{N}_chi{chi}_hside.json'), 'w'), indent=1)


    def save_mode(N, chi, name, ortho):
        """DMRG state of sector SECTORS[name.split(':')[0]] (':k' = k-th state, orthogonal to the pickles in ortho);
        pickles the MPS and writes E, truncation, cost and the top-cap Schmidt counts."""
        import pickle
        orth = [pickle.load(open(f, 'rb')) for f in ortho]
        psi, info = dmrg(N, chi, SECTORS[name.split(':')[0]], orth)
        info.update(rss=rss(), time=time.time() - T0, caps={})
        for l in range(1, N // 2 + 1):
            w = np.asarray(psi.get_SL(4 * (N - l))) ** 2; w /= w.sum()
            info['caps'][l] = {f"{t:.0e}": int(np.sum(w > t)) for t in (1e-6, 1e-8, 1e-10, 1e-12)}
            info['caps'][l]['chi'] = len(w)
        tagn = name.replace(':', '_x')
        pickle.dump(psi, open(os.path.join(HERE, 'data', f'mps_N{N}_{tagn}_chi{chi}.pkl'), 'wb'))
        json.dump(info, open(os.path.join(HERE, 'data', f'o3_dmrg_N{N}_{tagn}_chi{chi}.json'), 'w'), indent=1)
        log(f"{name}: E = {info['E']:.12f}, sweeps {info['sweeps']}, trunc {info['max_trunc_err']:.1e}, "
            f"chi {info['chi_max_reached']}; caps " + "; ".join(f"l={l}: {c}" for l, c in info['caps'].items()))

    def main():
        mode, N, chi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        if mode == 'save':
            save_mode(N, chi, sys.argv[4], sys.argv[5].split(',') if len(sys.argv) > 5 else [])
        elif mode == 'gs':
            gs_mode(N, chi, [float(x) for x in sys.argv[4].split(',')])
        else:
            hside_mode(N, chi)
        log("done")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o3_mps():
    """O(3) plug-in for the shared DMRG module ../mps_on.py (imported, not edited): SPEC['o3wf'] carries the trial space of
o3_drec.py (one-body: all 16 E_fg; two-body: {s0, X, S} x l <= 2, the same operator order), its probes and H states.

Two local overrides of mps_on (module attributes, set here only):
  raw_recipes : the shared one adds charge tuples without the mod 2 of the P3 parity, and may swap the operator order of a
                pair; this version reduces Z2 components mod 2, uses only the 16 E_fg as one-body generators, and keeps the
                o3_drec.py order (the later channel is applied first).
  FLOORS      : adds p_min = 1e-8 (the floor at which the N = 9 DMRG validation passed at chi = 2 x #(S^2 > 1e-8)).
usage:  python -B o3_mps.py run N chi [chi_b]      ->  data/o3drec_N{N}_mps{chi}.npz   (then o3_mps_analyze.py)
        python -B o3_mps.py tune N chi h_guess

[research file: eb_drec/examples/o3_wf/o3_mps.py]
    """
    import os, sys
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_mps.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    import numpy as np
    C = globals()['o3core']()   # was: import o3core as C
    MO = dmrg.mps_on()   # was: import mps_on as MO

    MO.FLOORS = (1e-8, 1e-10, 1e-12, 1e-14)
    SIG = [0, 2, 1, 3]                                   # C: psi_+ <-> psi_- (charge-basis flavours 1, 2)


    def _o3_spec():
        one, two = C.one_body_flavours(), C.two_body_flavours()
        q = lambda A: (int(C.charge_of(A)), 0 if C.p3_of(A) == 1 else 1)
        flav = {f"e{k}": (np.asarray(A, float), q(A)) for k, A in one.items()}
        flav.update({k: (np.asarray(A, float), q(A)) for k, A in two.items()})
        flav["Jc"] = (MO._E(4, 1, 1) - MO._E(4, 2, 2), (0, 0))           # C-odd Q = 0 density, for the C test of H states
        cmap = {}
        for nm, (A, _) in flav.items():
            img = A[np.ix_(SIG, SIG)]
            hit = [(k, s) for k, (B, _) in flav.items() for s in (1, -1) if np.allclose(img, s * B) and np.abs(B).sum() > 0]
            cmap[nm] = hit[0]
        probes = [("X00", "X0", 0, 0, 1), ("X20", "X0", 2, 0, 1), ("S00", "S0", 0, 0, 0), ("S20", "S0", 2, 0, 0),
                  ("S00p", "S0", 0, 1, 1), ("s00", "s0", 0, 0, 0), ("s20", "s0", 2, 0, 0), ("s00p", "s0", 0, 1, 1)]
        # H states: name, charge (Q, P3 bit), M of the DMRG sector, index in it, L, expected C (Q = 0, P3 +; 0 = not tested)
        hst = [("0", (0, 0), 0, 0, 0, 1), ("t", (0, 0), 0, 1, 0, 1), ("s", (0, 0), 0, 2, 0, 1), ("phi", (0, 1), 0, 0, 0, 0),
               ("dphi", (0, 1), 1, 0, 1, 0), ("t++", (2, 0), 0, 0, 0, 0), ("J", (0, 0), 1, 0, 1, -1), ("T", (0, 0), 2, 0, 2, 1)]
        tgt = 0.518942 / 1.518942
        return dict(F=4, flav=flav, cmap=cmap, one=[f"e{k}" for k in one], two=list(two), Qs=[(0, 0), (0, 1), (2, 0)],
                    casimir_blocks=[(L, (0, 0), 1) for L in (0, 2)],
                    cmods=[1, 2], skip_l0=["s0"],  # t is an O(3) tensor: <t|s0_00|0> = 0 by O(3), so the one-sided C test cannot apply
                     probes=probes, hstates=hst, c_even="s0", c_odd="Jc", qkey=lambda qq: 0,
                    tune_states=[("0", (0, 0), 0), ("phi", (0, 1), 0), ("dphi", (0, 1), 1)],
                    criterion=lambda E: (E["phi"] - E["0"]) / (E["dphi"] - E["0"]) - tgt)


    def raw_recipes(sp):
        flav, cmap, Q0, mods = sp["flav"], sp.get("cmap"), sp["Qs"][0], sp["cmods"]
        add = lambda a, b: tuple((x + y) % m if m > 1 else x + y for x, y, m in zip(a, b, mods))
        rec = [(0, Q0, [(1.0, ())], None)]
        for q in sp["Qs"]:
            for Lb in range(3):
                for nm in sp["one"]:
                    if flav[nm][1] == q:
                        img = [(cmap[nm][1], ((cmap[nm][0], Lb, 0),))] if (q == Q0 and cmap) else None
                        rec.append((Lb, q, [(1.0, ((nm, Lb, 0),))], img))
        chans = [(a, l) for l in range(3) for a in sp["two"]]
        for i in range(len(chans)):
            for j in range(i, len(chans)):
                (a, l1), (b, l2) = chans[i], chans[j]
                q = add(flav[a][1], flav[b][1])
                if q not in sp["Qs"]:
                    continue
                for Lb in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    terms = [(MO.cg(l1, l2, Lb, m), ((b, l2, -m), (a, l1, m))) for m in range(-min(l1, l2), min(l1, l2) + 1)]
                    terms = [t for t in terms if abs(t[0]) > 1e-14]
                    if not terms:
                        continue
                    img = None
                    if q == Q0 and cmap:
                        (a2, sa), (b2, sb) = cmap[a], cmap[b]
                        img = [(sa * sb * c, ((b2, l2, mm), (a2, l1, m))) for c, ((_, _, mm), (_, _, m)) in terms]
                    rec.append((Lb, q, terms, img))
        return rec


    _apply0, _lincomb0 = MO.apply, MO.lincomb   # exact zeros: TeNPy's SVD fails on them (e.g. the total charge on |0>).
    def _zero(psi):                              # A zero is kept as a norm-0 MPS that is never added or acted on, since
        z = psi.copy(); z.norm = 0.0; return z   # its tensors carry the input's charge; d_side drops norm-0 vectors.
    def _apply(mpo, psi, chi, *a, **k):
        if psi.norm == 0:
            return psi
        try:
            return _apply0(mpo, psi, chi, *a, **k)
        except RuntimeError as e:
            if "singluar" not in str(e) and "singular" not in str(e):
                raise
            return _zero(psi)
    def _lincomb(states, coefs, chi, *a, **k):
        sc = [(st, c) for st, c in zip(states, coefs) if st.norm != 0 and c != 0]
        if not sc:
            return _zero(states[0])
        try:
            return _lincomb0([x for x, _ in sc], [c for _, c in sc], chi, *a, **k)
        except RuntimeError as e:
            if "singluar" not in str(e) and "singular" not in str(e):
                raise
            return _zero(sc[0][0])
    MO.apply, MO.lincomb = _apply, _lincomb
    # excited-state starts: mps_on.Chain.mixed_start (random product-state superposition) handles the C-even trap.
    MO.SPEC["o3wf"] = _o3_spec
    MO.raw_recipes = raw_recipes

    def main():
        cmd, N, chi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        if cmd == "tune":
            MO.tune("o3wf", N, chi, float(sys.argv[4]))
        elif cmd == "count":                                   # recipe count per (L, sector), no DMRG
            from collections import Counter
            print(Counter((r[0], r[1]) for r in raw_recipes(_o3_spec())))
        else:
            MO.run("o3wf", N, chi, int(sys.argv[4]) if len(sys.argv) > 4 else chi)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o3_mps_analyze():
    """Analysis of the mps_on O(3) output data/o3drec_N{N}_mps{chi}.npz with the o3_drec.py schemes and estimators.
States are named by the O(3) Casimir j(j+1) of the D_rec eigenvectors, as in ED (t: j = 2 partner of t++; s, T: lowest
j = 0 at L = 0, 2), from o3_casimir.py's overlaps and the saved Gram basis (drec_raw.pkl for older runs). Without these the
fallback is one-to-one energy matching against the (2,+) levels, which fails on accidental near-degeneracies
(~2e-3 gap_t at N = 8, as close as true partners).  If ED of the same N exists, prints the deviations from it at the same p_min.
usage: python -B o3_mps_analyze.py N chi [chi_b]   ->  data/o3drec_N{N}_mps{chi}[_b{chi_b}]_an.json

[research file: eb_drec/examples/o3_wf/o3_mps_analyze.py]
    """
    import os, sys, json
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_mps_analyze.py'))); sys.path.insert(0, HERE)
    _o3_drec = globals()['o3_drec'](); combos_for, lam, ope = _o3_drec.combos_for, _o3_drec.lam, _o3_drec.ope   # was: from o3_drec import combos_for, lam, ope

    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2]); chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        TAG = "" if chi_b == chi else f"_b{chi_b}"                     # mps_on.run tags chi_b != chi outputs this way
        Z = np.load(os.path.join(HERE, "data", f"o3drec_N{N}_mps{chi}{TAG}.npz"), allow_pickle=True)
        caps, floors = [int(c) for c in Z["caps"]], [float(f) for f in Z["floors"]]
        PROBES = [k[3:] for k in Z.files if k.startswith("pB_")]
        B = {k: Z["pB_" + k] for k in PROBES}
        Hn = {qi: [str(x) for x in Z[f"names_Q{qi}"]] for qi in range(3)}
        E0 = float(Z["E0"])
        CAS = None                                            # {L: (M_t, S_t, trial indices)} in the (0,+) C+ trial basis
        _cf = os.path.join(HERE, "data", f"o3_cas_N{N}_chi{chi}{TAG}.npz"); _rf = os.path.join(HERE, "data", f"mps_N{N}_chi{chi}", f"drec_raw{TAG}.pkl")


        def legacy_basis(g, raw_caps, sub, idx):
            """Recover relative signs from a saved cap. A common sign cancels in the Casimir."""
            w, U = np.linalg.eigh(g)
            keep = w > Z["cuts"][0] * w.max()
            Cb = U[:, keep] / np.sqrt(w[keep])
            (l, f), K = next(iter(raw_caps.items()))
            saved = Z[f"kbar_{l}_{f:g}_Q0"][np.ix_(idx, idx)]
            rebuilt = Cb.T @ ((K + K.T) / 2)[np.ix_(sub, sub)] @ Cb
            # Pick the row with the largest minimum magnitude to avoid near-zero entries.
            i = np.argmax(np.min(abs(saved), axis=1))
            signs = np.sign(saved[i] * rebuilt[i])
            error = np.linalg.norm(signs[:, None] * rebuilt * signs - saved)
            if not np.all(signs) or not error <= 1e-7 * np.linalg.norm(saved):
                raise ValueError("Cannot align the archived Gram basis. Reassemble the cap matrices from drec_raw.pkl.")
            return Cb * signs


        _saved = "gram_basis_L0" in Z
        if os.path.exists(_cf) and (_saved or os.path.exists(_rf)):
            if not _saved:
                import pickle
                with open(_rf, "rb") as stream:
                    _lab, _xn, _G0, _Kt = pickle.load(stream)[:4]
            _Zc = np.load(_cf); CAS = {"gphi": float(_Zc["gphi"])}
            for _L in (0, 2):
                _key = (_L, (0, 0), 1)
                _idx = np.flatnonzero((Z["L_Q0"] == _L) & (Z["C_Q0"] == 1))
                _nx = Z[f"gram_norms_L{_L}"] if _saved else np.asarray(_xn)[[i for i, x in enumerate(_lab) if x == _key]]
                np.testing.assert_allclose(_nx, _Zc[f"nx_{_L}"], rtol=1e-6, atol=1e-12)
                _sub = np.flatnonzero(_nx >= Z["cuts"][1])
                if _saved:
                    _Cb, _trace = Z[f"gram_basis_L{_L}"], Z[f"gram_trace_L{_L}"]
                else:
                    _g = _G0[_key][np.ix_(_sub, _sub)]
                    _Cb, _trace = legacy_basis(_g, _Kt[_key], _sub, _idx), np.trace(_g)
                _S = _Zc[f"S_{_L}"][np.ix_(_sub, _sub)]; _M = _Zc[f"M_{_L}"][np.ix_(_sub, _sub)]
                assert _Cb.shape == (len(_sub), len(_idx)), "trial basis mismatch"
                CAS[_L] = (_Cb.T @ _M @ _Cb, _Cb.T @ _S @ _Cb, _idx, float(_trace / np.trace(_S)))
            print(f"Casimir: tr G0 / tr S = {CAS[0][3]:.4f} (L=0), {CAS[2][3]:.4f} (L=2) (G0 is the M-averaged Gram: expect 1)")


        def jj_of(u, L):
            Mt, St, idx, _ = CAS[L]; ub = u[idx]
            return float(2 * (ub @ Mt @ ub) / (ub @ St @ ub) / CAS["gphi"])


        def block_eigs(D, L, Cl):
            out = {}
            for key in sorted(set(zip(L.tolist(), Cl.tolist()))):
                ii = np.nonzero((L == key[0]) & (Cl == key[1]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)])
                U = np.zeros((len(L), len(ii))); U[ii] = u
                out[key] = (e, U)
            return out


        def analyse_one(f, cc, cd):
            w = lam(cc, N, cd); BL = {}
            for qi in range(3):
                D = sum(wi * Z[f"kbar_{c}_{f:g}_Q{qi}"] for c, wi in zip(cc, w))
                BL[qi] = block_eigs(D, Z[f"L_Q{qi}"], Z[f"C_Q{qi}"])
                if qi == 0:
                    DQ0 = D
            get = lambda qi, L, C: BL[qi][(L, C)]
            st, ev, chk = {}, {}, {}
            def put(nm, qi, key, i):
                e, U = BL[qi][key]; st[nm] = U[:, i]; ev[nm] = float(e[i])
            e0, _ = get(0, 0, 1); put("0", 0, (0, 1), 0)
            q2 = {L: BL[2][(L, 0)][0] for L in (0, 1, 2)}
            put("t++", 2, (0, 0), 0)
            gap_t = ev["t++"] - ev["0"]
            def match(e, L):   # one-to-one: each (2,+) level claims its nearest unclaimed Q = 0 level (O(3) partners, j >= 2);
                d = np.full(len(e), np.inf); used = set()   # unclaimed Q = 0 levels are singlets (C-even in (0,+), see o3_hcheck)
                pairs = sorted((abs(a - b) / gap_t, i, j) for i, a in enumerate(e) for j, b in enumerate(q2[L]))
                for x, i, j in pairs:
                    if np.isinf(d[i]) and j not in used:
                        d[i] = x; used.add(j)
                return d
            THR = 2e-3                                       # partners agree to <= 2e-4 gap_t at N = 8 chi 1100
            d0 = match(e0, 0); e2, _ = get(0, 2, 1); d2 = match(e2, 2); rest = list(range(1, len(e0)))
            if CAS is not None:                    # D_rec inside Casimir eigenspaces of the (0,+) C+ block, as ED (exact commutation)
                def jsec(L, jv):
                    Mt, St, idx, _ = CAS[L]; Ct = Mt / CAS["gphi"] * 2; Ct = (Ct + Ct.T) / 2
                    c, W = np.linalg.eigh(Ct); jl = np.array([0, 6, 20, 42])
                    P = W[:, jl[np.argmin(np.abs(c[:, None] - jl[None, :]), axis=1)] == jv]   # nearest class (N = 6: matches ED
                    # better than a +-0.3 window: one direction at 0.60, a partner lost to the Gram cut, belongs with the singlets)
                    e, u = np.linalg.eigh(P.T @ DQ0[np.ix_(idx, idx)] @ P)
                    V = np.zeros((len(Z["L_Q0"]), len(e))); V[idx] = P @ u
                    jl = np.array([0, 6, 20, 42]); dev = float(np.max(np.min(np.abs(c[:, None] - jl[None, :]), axis=1)))
                    return e, V, dev, float(np.max(np.abs(St - np.eye(len(St)))))
                (es0, Vs0, dv0, so0), (et0, Vt0, _, _), (es2, Vs2, dv2, so2) = jsec(0, 0), jsec(0, 6), jsec(2, 0)
                def putv(nm, e, V, i):
                    st[nm] = V[:, i]; ev[nm] = float(e[i])
                putv("0", es0, Vs0, 0); putv("t", et0, Vt0, 0); putv("s", es0, Vs0, 1); putv("T", es2, Vs2, 0)
                it, is_, iT = 0, 1, 0
                chk["jj"] = dict(vac=0.0, t=6.0, s=0.0, T=0.0, cas_dev_L0=dv0, cas_dev_L2=dv2, S_minus_1=max(so0, so2),
                                 L0_singlets=[round(float(x - es0[0]), 4) for x in es0[:4]], L2_singlets=[round(float(x - es0[0]), 4) for x in es2[:3]],
                                 t_vs_e0=float(np.min(np.abs(e0 - ev["t"])) / gap_t))
                d0 = np.full(len(e0), np.inf); d2 = np.full(len(e2), np.inf)
            else:
                it = min(rest, key=lambda i: abs(e0[i] - ev["t++"])); put("t", 0, (0, 1), it)   # t = the Q = 0 partner of t++
                is_ = min((i for i in rest if i != it and d0[i] > THR), key=lambda i: e0[i]); put("s", 0, (0, 1), is_)
                iT = min((i for i in range(len(e2)) if d2[i] > THR), key=lambda i: e2[i]); put("T", 0, (2, 1), iT)
            fin = lambda d: [float(x) for x in d if np.isfinite(x)]
            pmax = max(fin([d0[i] for i in range(len(e0)) if d0[i] <= THR]) + fin([x for x in d2 if x <= THR]) or [0.0])
            smin = min(fin([d0[i] for i in range(1, len(e0)) if d0[i] > THR]) + fin([x for x in d2 if x > THR]) or [np.inf])
            put("J", 0, (1, -1), 0); put("phi", 1, (0, 0), 0); put("dphi", 1, (1, 0), 0)
            chk.update(t_partner=float(d0[it]), s_partner=float(d0[is_]), T_partner=float(d2[iT]), T_index=int(iT), s_index=int(is_),
                       max_partner=pmax, min_unpartnered_finite=smin,
                       t_vs_tpp=(ev["t"] - ev["t++"]) / gap_t)
            gap = {k: v - ev["0"] for k, v in ev.items() if k != "0"}
            sec = {"0": 0, "t": 0, "s": 0, "T": 0, "J": 0, "phi": 1, "dphi": 1, "t++": 2}
            fid = {}
            for k in st:
                if k in Hn[sec[k]]:
                    fid[k] = float((st[k] @ Z[f"ovH_Q{sec[k]}"][:, Hn[sec[k]].index(k)]) ** 2)
            return dict(uncal=gap, Delta_T={k: 3 * v / gap["T"] for k, v in gap.items()},
                        Delta_J={k: 2 * v / gap["J"] for k, v in gap.items()}, ope_recvac=ope(st, B), fid=fid, checks=chk)


        res = {"N": N, "chi": chi, "h_c": float(Z["h_c"]), "trunc": json.loads(str(Z["trunc"])),
               "S_A": {l: float(Z[f"SA_{l}"]) for l in caps}}
        # H side: one-hot states over the DMRG H states of each sector, pH probes
        eH = {nm: float(e) - E0 for qi in range(3) for nm, e in zip(Hn[qi], Z[f"eH_Q{qi}"])}
        oh = {}
        for qi in range(3):
            for i, nm in enumerate(Hn[qi]):
                v = np.zeros(len(Hn[qi])); v[i] = 1.0; oh[nm] = v
        HB = {k: Z["pH_" + k] for k in PROBES}
        res["H"] = dict(E=eH, Delta_T={k: 3 * v / eH["T"] for k, v in eH.items()}, Delta_J={k: 2 * v / eH["J"] for k, v in eH.items()},
                        ope=ope(oh, HB))
        for f in floors:
            res[f"{f:g}"] = {nm: analyse_one(f, cc, cd) for nm, (cc, cd) in combos_for(N).items() if all(c in caps for c in cc)}
        out = os.path.join(HERE, "data", f"o3drec_N{N}_mps{chi}{TAG}_an.json")
        json.dump(res, open(out, "w"), indent=1)

        KD = ("phi", "t", "s", "J", "T")
        KO = ("f_phiphis", "f_phiphit[nX]", "f_phiphit[nS]", "f_ttt[nS]", "f_tts[nS]", "f_phiphiT")
        print(f"N={N} chi={chi} h_c={res['h_c']:.6f}  H Delta_J: " + " ".join(f"{k} {res['H']['Delta_J'][k]:.4f}" for k in KD))
        print("  H ope: " + " ".join(f"{k} {res['H']['ope'].get(k, float('nan')):.4f}" for k in KO))
        for f in floors:
            for nm, r in res[f"{f:g}"].items():
                print(f"  p_min {f:g} {nm:8s} J-cal: " + " ".join(f"{k} {r['Delta_J'][k]:.4f}" for k in KD) + " | ope: "
                      + " ".join(f"{r['ope_recvac'].get(k, float('nan')):.4f}" for k in KO)
                      + f" | fid T {r['fid'].get('T', float('nan')):.3f} | partners t {r['checks']['t_partner']:.1e} "
                      f"s {r['checks']['s_partner']:.2f} T {r['checks']['T_partner']:.2f} (T idx {r['checks']['T_index']}) "
                      f"| matched max {r['checks']['max_partner']:.1e} unmatched min {r['checks']['min_unpartnered_finite']:.1e}"
                      + (f" | Casimir dev L0 {r['checks']['jj']['cas_dev_L0']:.1e} L2 {r['checks']['jj']['cas_dev_L2']:.1e}"
                         f" |S-1| {r['checks']['jj']['S_minus_1']:.0e} t-vs-raw {r['checks']['jj']['t_vs_e0']:.0e}"
                         if 'jj' in r['checks'] else ""))
        # deviations from ED at the same N and floor
        for f in floors:
            tag = "" if f == 1e-14 else f"_f{f:g}"
            p = os.path.join(HERE, "data", f"o3_drec_N{N}{tag}.json")
            if not os.path.exists(p):
                continue
            E = json.load(open(p))
            for nm in res[f"{f:g}"]:
                if nm not in E:
                    continue
                a, b = res[f"{f:g}"][nm], E[nm]
                dJ = lambda d, k: 2 * d["Delta_T"][k] / d["Delta_T"]["J"]
                sp_ = " ".join(f"{k} {100 * (a['Delta_J'][k] / dJ(b, k) - 1):+.2f}" for k in ("phi", "t", "s", "T"))
                op_ = " ".join(f"{100 * (a['ope_recvac'][k] / b['ope_recvac'][k] - 1):+.2f}" for k in KO)
                print(f"  vs ED p_min {f:g} {nm:8s} J-cal %: {sp_} | ope %: {op_}")
        EH = os.path.join(HERE, "data", f"o3_drec_N{N}.json")
        if os.path.exists(EH):
            b = json.load(open(EH))["H"]
            print("  H vs ED %: " + " ".join(f"{k} {100 * (res['H']['Delta_J'][k] / (2 * b['Delta_T'][k] / b['Delta_T']['J']) - 1):+.3f}"
                                             for k in ("phi", "t", "s", "T"))
                  + " | ope " + " ".join(f"{100 * (res['H']['ope'][k] / b['ope'][k] - 1):+.2f}" for k in KO if k in b["ope"]))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o3_casimir():
    """O(3) Casimir in the D_rec trial space of the (Q, P3) = (0, +) C-even blocks at L = 0 and 2 (MPS route).

usage: python -B o3_casimir.py N chi [chi_b]   -> data/o3_cas_N{N}_chi{chi}[_b{chi_b}].npz

ED names s and T by the exact O(3) Casimir of the D_rec eigenvectors (the trial span is O(3) invariant), while energy
matching against (2,+) levels fails: accidental near-degeneracies in the dense D_rec spectra (~2e-3 gap_t at N = 8)
are as close as true partners. mps_on deletes its raw MPS vectors after a run, so this script rebuilds the raw C+
vectors of the two blocks exactly as mps_on.d_side does (same recipes, normalisation and C split) and stores, at M = 0,
  S_L[i, j] = <v_i|v_j>,  M_L[i, j] = <G v_i|G v_j>,  G = c+_{psi+} c_{psi3} + s c+_{psi3} c_{psi-} at l = 0,
with the sign s that annihilates the vacuum and gphi = ||G phi||^2. For a vector psi = sum_i a_i v_i in the Q = 0
weight, j(j+1) = 2 (a.M.a) / (a.S.a) / gphi. o3_mps_analyze.py maps D_rec eigenvectors to a through the trial
basis saved with the cap matrices and names t (j = 2), s and T (j = 0) by it.

[research file: eb_drec/examples/o3_wf/o3_casimir.py]
    """
    import os, sys, time, pickle
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_casimir.py'))); sys.path.insert(0, HERE)
    import numpy as np
    P = globals()['o3_mps']()   # was: import o3_mps as P
    MO = dmrg.mps_on()   # was: import mps_on as MO

    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2]); chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        t0 = time.time()
        log = lambda s: print(f"[{time.time()-t0:7.0f}s] {s}", flush=True)
        sp = MO.SPEC["o3wf"](); hc, _ = MO.h_crit("o3wf", N); ch = MO.Chain("o3wf", N, hc)
        sd = os.path.join(HERE, "data", f"mps_N{N}_chi{chi}")
        ld = lambda f: pickle.load(open(os.path.join(sd, f), "rb"))[1]
        gs, phi = ld("H_q0_0_M0_k0.pkl"), ld("H_q0_1_M0_k0.pkl")
        Q0, cmap = sp["Qs"][0], sp.get("cmap")
        ov, nrm2 = MO.ov, (lambda v: max(MO.ov(v, v), 0.0))


        def Gmpo(s):
            A = np.zeros((4, 4)); A[1, 3] = 1.0; A[3, 2] = s
            return ch.density_mpo(A, 0, 0)


        g0 = {s: nrm2(MO.apply(Gmpo(s), gs, chi_b)) for s in (1, -1)}
        sgn = min(g0, key=g0.get); G = Gmpo(sgn); gphi = nrm2(MO.apply(G, phi, chi_b))
        log(f"G sign {sgn:+d} (||G|0>||^2 = {g0[1]:.1e}, {g0[-1]:.1e}); gphi = {gphi:.6f}")

        B = MO.Builder(ch, sp, gs, chi_b)
        out = dict(sign=sgn, gphi=gphi, G_vac=g0[sgn])
        for Lt in (0, 2):
            V, NX = [], []
            for i, (Lb, q, terms, img) in enumerate(P.raw_recipes(sp)):       # replay of mps_on.d_side, C = +1 only
                if Lb != Lt or q != Q0:
                    continue
                v = B.vec(terms); nv = np.sqrt(max(ov(v, v), 0))
                if nv < 1e-6:
                    continue
                v.norm /= nv
                if img is None:
                    cand = [(1 if (q == Q0 and cmap) else 0, v, 1.0)]
                elif img == [(c, o) for c, o in terms] or img == [(-c, o) for c, o in terms]:
                    cand = [(1 if img[0][0] == terms[0][0] else -1, v, 1.0)]
                else:
                    w = B.vec(img); w.norm /= nv; cand = []
                    x = MO.lincomb([v, w], [0.5, 0.5], chi_b); nx = np.sqrt(max(ov(x, x), 0))
                    if nx > 1e-8:
                        x.norm /= nx; cand.append((1, x, nx))
                for cs, x, nx in cand:
                    if cs == 1:
                        V.append(x); NX.append(nx)
            log(f"L={Lt}: {len(V)} raw C+ vectors")
            GV = [MO.apply(G, v, chi_b) for v in V]
            n = len(V); S = np.zeros((n, n)); M = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    S[i, j] = S[j, i] = ov(V[i], V[j]); M[i, j] = M[j, i] = ov(GV[i], GV[j])
            log(f"L={Lt}: overlaps done")
            out[f"S_{Lt}"], out[f"M_{Lt}"], out[f"nx_{Lt}"] = S, M, np.array(NX)
            B.inner.clear()
        tag = "" if chi_b == chi else f"_b{chi_b}"
        np.savez(os.path.join(HERE, "data", f"o3_cas_N{N}_chi{chi}{tag}.npz"), **out)
        log("saved")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def o3_hcheck():
    """O(3) and spin labels of the mps_on H-side states, read from their pickles (no DMRG).

usage: python -B o3_hcheck.py N chi   -> data/o3_hcheck_N{N}_chi{chi}.json

For every SPEC['hstates'] entry (name, q, M, k, L, C):
  spin:  ||J_+ v||^2 = L(L+1) - M(M+1)   (0 for the top component; h_side checks L only through J_- from M > 0)
  O(3):  j(j+1) from the O(3) raising generator G = c+_{psi+} c_{psi3} + s c+_{psi3} c_{psi-} at l = 0, as
         j(j+1) = 2 ||G v||^2 / ||G phi||^2 (phi = the Q = 0 component of the vector, j = 1); the relative sign s is
         the one that annihilates the vacuum.
In (Q, P3) = (0, +) every O(3) singlet is C-even (a pseudoscalar is odd under every reflection, so it has P3 = -),
so j = 0 for vac, s and T certifies their C label; t needs j = 2 (and its t++ partner). The printed number is
j(j+1) - Q(Q+1) for the O(3) weight m = Q: t++ (m = 2, the top of j = 2) gives 0.
N = 6 chi 300 (12-08): vac 0, t 6, s 0, phi 2, dphi 2, J 2 (the C-odd adjoint), T 0, t++ 0; ||J+ v||^2 < 4e-6.

[research file: eb_drec/examples/o3_wf/o3_hcheck.py]
    """
    import os, sys, json, pickle
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/o3_hcheck.py'))); sys.path.insert(0, HERE)
    import numpy as np
    o3_mps = globals()['o3_mps']()   # was: import o3_mps
    MO = dmrg.mps_on()   # was: import mps_on as MO

    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        sp = MO.SPEC["o3wf"](); hc, _ = MO.h_crit("o3wf", N)
        ch = MO.Chain("o3wf", N, hc)
        sd = os.path.join(HERE, "data", f"mps_N{N}_chi{chi}")
        chi_b = chi
        st = {}
        for (name, q, M, k, L, C) in sp["hstates"]:
            f = os.path.join(sd, f"H_q{'_'.join(map(str, q))}_M{M}_k{k}.pkl")
            st[name] = (pickle.load(open(f, "rb"))[1], M, L)
        nrm2 = lambda v: max(MO.ov(v, v), 0.0)
        Jp = ch.ladder_mpo(+1)


        def Gmpo(s):
            A = np.zeros((4, 4)); A[1, 3] = 1.0; A[3, 2] = s
            return ch.density_mpo(A, 0, 0)


        g0 = {s: nrm2(MO.apply(Gmpo(s), st["0"][0], chi_b)) for s in (1, -1)}
        s = min(g0, key=g0.get); G = Gmpo(s)
        gphi = nrm2(MO.apply(G, st["phi"][0], chi_b))
        out = dict(N=N, chi=chi, sign=s, G_vac={str(k): v for k, v in g0.items()}, states={})
        for name, (v, M, L) in st.items():
            a = MO.apply(Jp, v, chi_b) if M < 4 else None
            nj = nrm2(a) if a is not None else float("nan")
            jj = 2 * nrm2(MO.apply(G, v, chi_b)) / gphi
            out["states"][name] = dict(M=M, L=L, Jp2=nj, Jp2_expected=L * (L + 1) - M * (M + 1), O3_jj=jj)
            print(f"{name:5s} M={M} L={L}  ||J+ v||^2 = {nj:.2e} (expect {L*(L+1)-M*(M+1)})   O(3) j(j+1) = {jj:.4f}", flush=True)
        print(f"G sign {s:+d}; ||G|0>||^2 for s=+1,-1: {g0[1]:.2e} {g0[-1]:.2e}")
        json.dump(out, open(os.path.join(HERE, "data", f"o3_hcheck_N{N}_chi{chi}.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_o3_mps_analyze():
    """GENERATED from ../examples/o3_wf/o3_mps_analyze.py (do not edit by hand; see make_fm_o3_mps_analyze in fm_on_mps_analyse.py).
Changes: input npz from full_modular/on_mps/o3_wf/data (fm_on_mps.py run, with the complement cap), output json to
full_modular/data/fm_o3_mps_*, caps read from the kbar keys, and scheme F = ((l_F, N - l_F), ("F",)) with weights
(1, -1) / Vhat(l_F) added to combos_for.  Casimir data and drec_raw replay are read from the production folder.
Original docstring follows.
Analysis of the mps_on O(3) output data/o3drec_N{N}_mps{chi}.npz with the o3_drec.py schemes and estimators.
States are named by the O(3) Casimir j(j+1) of the D_rec eigenvectors, as in ED (t: j = 2 partner of t++; s, T: lowest
j = 0 at L = 0, 2), from o3_casimir.py's overlaps and the saved Gram basis (drec_raw.pkl for older runs). Without these the
fallback is one-to-one energy matching against the (2,+) levels, which fails on accidental near-degeneracies
(~2e-3 gap_t at N = 8, as close as true partners).  If ED of the same N exists, prints the deviations from it at the same p_min.
usage: python -B o3_mps_analyze.py N chi [chi_b]   ->  data/o3drec_N{N}_mps{chi}[_b{chi_b}]_an.json

[research file: eb_drec/full_modular/fm_o3_mps_analyze.py]
    """
    import os, sys, json
    import numpy as np
    FM = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_o3_mps_analyze.py'))); HERE = os.path.join(os.path.dirname(FM), "examples", "o3_wf"); sys.path.insert(0, HERE); sys.path.insert(0, FM)
    _o3_drec = globals()['o3_drec'](); combos_for, lam, ope = _o3_drec.combos_for, _o3_drec.lam, _o3_drec.ope   # was: from o3_drec import combos_for, lam, ope

    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2]); chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        TAG = "" if chi_b == chi else f"_b{chi_b}"                     # mps_on.run tags chi_b != chi outputs this way
        Z = np.load(os.path.join(FM, "on_mps", "o3_wf", "data", f"o3drec_N{N}_mps{chi}{TAG}.npz"), allow_pickle=True)
        _fm_drec = bootstrap.fm_drec(); _gh = _fm_drec.geo_hat   # was: from fm_drec import geo_hat as _gh
        _lF = N // 2 - 1 if N % 2 == 0 else N // 2; _cF = N - _lF; _VH = _gh(_lF, N)["V"]
        _lam0, _combos0 = lam, combos_for
        lam = lambda cc, n, cd: (np.array([1 / _VH, -1 / _VH]) if tuple(cd) == ("F",) else _lam0(cc, n, cd))
        combos_for = lambda n: dict(_combos0(n), F=((_lF, _cF), ("F",)))
        caps, floors = sorted({int(k.split("_")[1]) for k in Z.files if k.startswith("kbar_")}), [float(f) for f in Z["floors"]]
        PROBES = [k[3:] for k in Z.files if k.startswith("pB_")]
        B = {k: Z["pB_" + k] for k in PROBES}
        Hn = {qi: [str(x) for x in Z[f"names_Q{qi}"]] for qi in range(3)}
        E0 = float(Z["E0"])
        CAS = None                                            # {L: (M_t, S_t, trial indices)} in the (0,+) C+ trial basis
        _cf = os.path.join(HERE, "data", f"o3_cas_N{N}_chi{chi}{TAG}.npz"); _rf = os.path.join(HERE, "data", f"mps_N{N}_chi{chi}", f"drec_raw{TAG}.pkl")


        def legacy_basis(g, raw_caps, sub, idx):
            """Recover relative signs from a saved cap. A common sign cancels in the Casimir."""
            w, U = np.linalg.eigh(g)
            keep = w > Z["cuts"][0] * w.max()
            Cb = U[:, keep] / np.sqrt(w[keep])
            (l, f), K = next(iter(raw_caps.items()))
            saved = Z[f"kbar_{l}_{f:g}_Q0"][np.ix_(idx, idx)]
            rebuilt = Cb.T @ ((K + K.T) / 2)[np.ix_(sub, sub)] @ Cb
            # Pick the row with the largest minimum magnitude to avoid near-zero entries.
            i = np.argmax(np.min(abs(saved), axis=1))
            signs = np.sign(saved[i] * rebuilt[i])
            error = np.linalg.norm(signs[:, None] * rebuilt * signs - saved)
            if not np.all(signs) or not error <= 1e-7 * np.linalg.norm(saved):
                raise ValueError("Cannot align the archived Gram basis. Reassemble the cap matrices from drec_raw.pkl.")
            return Cb * signs


        _saved = "gram_basis_L0" in Z
        if os.path.exists(_cf) and (_saved or os.path.exists(_rf)):
            if not _saved:
                import pickle
                with open(_rf, "rb") as stream:
                    _lab, _xn, _G0, _Kt = pickle.load(stream)[:4]
            _Zc = np.load(_cf); CAS = {"gphi": float(_Zc["gphi"])}
            for _L in (0, 2):
                _key = (_L, (0, 0), 1)
                _idx = np.flatnonzero((Z["L_Q0"] == _L) & (Z["C_Q0"] == 1))
                _nx = Z[f"gram_norms_L{_L}"] if _saved else np.asarray(_xn)[[i for i, x in enumerate(_lab) if x == _key]]
                np.testing.assert_allclose(_nx, _Zc[f"nx_{_L}"], rtol=1e-6, atol=1e-12)
                _sub = np.flatnonzero(_nx >= Z["cuts"][1])
                if _saved:
                    _Cb, _trace = Z[f"gram_basis_L{_L}"], Z[f"gram_trace_L{_L}"]
                else:
                    _g = _G0[_key][np.ix_(_sub, _sub)]
                    _Cb, _trace = legacy_basis(_g, _Kt[_key], _sub, _idx), np.trace(_g)
                _S = _Zc[f"S_{_L}"][np.ix_(_sub, _sub)]; _M = _Zc[f"M_{_L}"][np.ix_(_sub, _sub)]
                assert _Cb.shape == (len(_sub), len(_idx)), "trial basis mismatch"
                CAS[_L] = (_Cb.T @ _M @ _Cb, _Cb.T @ _S @ _Cb, _idx, float(_trace / np.trace(_S)))
            print(f"Casimir: tr G0 / tr S = {CAS[0][3]:.4f} (L=0), {CAS[2][3]:.4f} (L=2) (G0 is the M-averaged Gram: expect 1)")


        def jj_of(u, L):
            Mt, St, idx, _ = CAS[L]; ub = u[idx]
            return float(2 * (ub @ Mt @ ub) / (ub @ St @ ub) / CAS["gphi"])


        def block_eigs(D, L, Cl):
            out = {}
            for key in sorted(set(zip(L.tolist(), Cl.tolist()))):
                ii = np.nonzero((L == key[0]) & (Cl == key[1]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)])
                U = np.zeros((len(L), len(ii))); U[ii] = u
                out[key] = (e, U)
            return out


        def analyse_one(f, cc, cd):
            w = lam(cc, N, cd); BL = {}
            for qi in range(3):
                D = sum(wi * Z[f"kbar_{c}_{f:g}_Q{qi}"] for c, wi in zip(cc, w))
                BL[qi] = block_eigs(D, Z[f"L_Q{qi}"], Z[f"C_Q{qi}"])
                if qi == 0:
                    DQ0 = D
            get = lambda qi, L, C: BL[qi][(L, C)]
            st, ev, chk = {}, {}, {}
            def put(nm, qi, key, i):
                e, U = BL[qi][key]; st[nm] = U[:, i]; ev[nm] = float(e[i])
            e0, _ = get(0, 0, 1); put("0", 0, (0, 1), 0)
            q2 = {L: BL[2][(L, 0)][0] for L in (0, 1, 2)}
            put("t++", 2, (0, 0), 0)
            gap_t = ev["t++"] - ev["0"]
            def match(e, L):   # one-to-one: each (2,+) level claims its nearest unclaimed Q = 0 level (O(3) partners, j >= 2);
                d = np.full(len(e), np.inf); used = set()   # unclaimed Q = 0 levels are singlets (C-even in (0,+), see o3_hcheck)
                pairs = sorted((abs(a - b) / gap_t, i, j) for i, a in enumerate(e) for j, b in enumerate(q2[L]))
                for x, i, j in pairs:
                    if np.isinf(d[i]) and j not in used:
                        d[i] = x; used.add(j)
                return d
            THR = 2e-3                                       # partners agree to <= 2e-4 gap_t at N = 8 chi 1100
            d0 = match(e0, 0); e2, _ = get(0, 2, 1); d2 = match(e2, 2); rest = list(range(1, len(e0)))
            if CAS is not None:                    # D_rec inside Casimir eigenspaces of the (0,+) C+ block, as ED (exact commutation)
                def jsec(L, jv):
                    Mt, St, idx, _ = CAS[L]; Ct = Mt / CAS["gphi"] * 2; Ct = (Ct + Ct.T) / 2
                    c, W = np.linalg.eigh(Ct); jl = np.array([0, 6, 20, 42])
                    P = W[:, jl[np.argmin(np.abs(c[:, None] - jl[None, :]), axis=1)] == jv]   # nearest class (N = 6: matches ED
                    # better than a +-0.3 window: one direction at 0.60, a partner lost to the Gram cut, belongs with the singlets)
                    e, u = np.linalg.eigh(P.T @ DQ0[np.ix_(idx, idx)] @ P)
                    V = np.zeros((len(Z["L_Q0"]), len(e))); V[idx] = P @ u
                    jl = np.array([0, 6, 20, 42]); dev = float(np.max(np.min(np.abs(c[:, None] - jl[None, :]), axis=1)))
                    return e, V, dev, float(np.max(np.abs(St - np.eye(len(St)))))
                (es0, Vs0, dv0, so0), (et0, Vt0, _, _), (es2, Vs2, dv2, so2) = jsec(0, 0), jsec(0, 6), jsec(2, 0)
                def putv(nm, e, V, i):
                    st[nm] = V[:, i]; ev[nm] = float(e[i])
                putv("0", es0, Vs0, 0); putv("t", et0, Vt0, 0); putv("s", es0, Vs0, 1); putv("T", es2, Vs2, 0)
                it, is_, iT = 0, 1, 0
                chk["jj"] = dict(vac=0.0, t=6.0, s=0.0, T=0.0, cas_dev_L0=dv0, cas_dev_L2=dv2, S_minus_1=max(so0, so2),
                                 L0_singlets=[round(float(x - es0[0]), 4) for x in es0[:4]], L2_singlets=[round(float(x - es0[0]), 4) for x in es2[:3]],
                                 t_vs_e0=float(np.min(np.abs(e0 - ev["t"])) / gap_t))
                d0 = np.full(len(e0), np.inf); d2 = np.full(len(e2), np.inf)
            else:
                it = min(rest, key=lambda i: abs(e0[i] - ev["t++"])); put("t", 0, (0, 1), it)   # t = the Q = 0 partner of t++
                is_ = min((i for i in rest if i != it and d0[i] > THR), key=lambda i: e0[i]); put("s", 0, (0, 1), is_)
                iT = min((i for i in range(len(e2)) if d2[i] > THR), key=lambda i: e2[i]); put("T", 0, (2, 1), iT)
            fin = lambda d: [float(x) for x in d if np.isfinite(x)]
            pmax = max(fin([d0[i] for i in range(len(e0)) if d0[i] <= THR]) + fin([x for x in d2 if x <= THR]) or [0.0])
            smin = min(fin([d0[i] for i in range(1, len(e0)) if d0[i] > THR]) + fin([x for x in d2 if x > THR]) or [np.inf])
            put("J", 0, (1, -1), 0); put("phi", 1, (0, 0), 0); put("dphi", 1, (1, 0), 0)
            chk.update(t_partner=float(d0[it]), s_partner=float(d0[is_]), T_partner=float(d2[iT]), T_index=int(iT), s_index=int(is_),
                       max_partner=pmax, min_unpartnered_finite=smin,
                       t_vs_tpp=(ev["t"] - ev["t++"]) / gap_t)
            gap = {k: v - ev["0"] for k, v in ev.items() if k != "0"}
            sec = {"0": 0, "t": 0, "s": 0, "T": 0, "J": 0, "phi": 1, "dphi": 1, "t++": 2}
            fid = {}
            for k in st:
                if k in Hn[sec[k]]:
                    fid[k] = float((st[k] @ Z[f"ovH_Q{sec[k]}"][:, Hn[sec[k]].index(k)]) ** 2)
            return dict(uncal=gap, Delta_T={k: 3 * v / gap["T"] for k, v in gap.items()},
                        Delta_J={k: 2 * v / gap["J"] for k, v in gap.items()}, ope_recvac=ope(st, B), fid=fid, checks=chk)


        res = {"N": N, "chi": chi, "h_c": float(Z["h_c"]), "trunc": json.loads(str(Z["trunc"])),
               "S_A": {l: float(Z[f"SA_{l}"]) for l in caps if f"SA_{l}" in Z.files}}
        # H side: one-hot states over the DMRG H states of each sector, pH probes
        eH = {nm: float(e) - E0 for qi in range(3) for nm, e in zip(Hn[qi], Z[f"eH_Q{qi}"])}
        oh = {}
        for qi in range(3):
            for i, nm in enumerate(Hn[qi]):
                v = np.zeros(len(Hn[qi])); v[i] = 1.0; oh[nm] = v
        HB = {k: Z["pH_" + k] for k in PROBES}
        res["H"] = dict(E=eH, Delta_T={k: 3 * v / eH["T"] for k, v in eH.items()}, Delta_J={k: 2 * v / eH["J"] for k, v in eH.items()},
                        ope=ope(oh, HB))
        for f in floors:
            res[f"{f:g}"] = {nm: analyse_one(f, cc, cd) for nm, (cc, cd) in combos_for(N).items() if all(c in caps for c in cc)}
        out = os.path.join(FM, "data", f"fm_o3_mps_N{N}_chi{chi}{TAG}_an.json")
        json.dump(res, open(out, "w"), indent=1)

        KD = ("phi", "t", "s", "J", "T")
        KO = ("f_phiphis", "f_phiphit[nX]", "f_phiphit[nS]", "f_ttt[nS]", "f_tts[nS]", "f_phiphiT")
        print(f"N={N} chi={chi} h_c={res['h_c']:.6f}  H Delta_J: " + " ".join(f"{k} {res['H']['Delta_J'][k]:.4f}" for k in KD))
        print("  H ope: " + " ".join(f"{k} {res['H']['ope'].get(k, float('nan')):.4f}" for k in KO))
        for f in floors:
            for nm, r in res[f"{f:g}"].items():
                print(f"  p_min {f:g} {nm:8s} J-cal: " + " ".join(f"{k} {r['Delta_J'][k]:.4f}" for k in KD) + " | ope: "
                      + " ".join(f"{r['ope_recvac'].get(k, float('nan')):.4f}" for k in KO)
                      + f" | fid T {r['fid'].get('T', float('nan')):.3f} | partners t {r['checks']['t_partner']:.1e} "
                      f"s {r['checks']['s_partner']:.2f} T {r['checks']['T_partner']:.2f} (T idx {r['checks']['T_index']}) "
                      f"| matched max {r['checks']['max_partner']:.1e} unmatched min {r['checks']['min_unpartnered_finite']:.1e}"
                      + (f" | Casimir dev L0 {r['checks']['jj']['cas_dev_L0']:.1e} L2 {r['checks']['jj']['cas_dev_L2']:.1e}"
                         f" |S-1| {r['checks']['jj']['S_minus_1']:.0e} t-vs-raw {r['checks']['jj']['t_vs_e0']:.0e}"
                         if 'jj' in r['checks'] else ""))
        # deviations from ED at the same N and floor
        for f in floors:
            tag = "" if f == 1e-14 else f"_f{f:g}"
            p = os.path.join(HERE, "data", f"o3_drec_N{N}{tag}.json")
            if not os.path.exists(p):
                continue
            E = json.load(open(p))
            for nm in res[f"{f:g}"]:
                if nm not in E:
                    continue
                a, b = res[f"{f:g}"][nm], E[nm]
                dJ = lambda d, k: 2 * d["Delta_T"][k] / d["Delta_T"]["J"]
                sp_ = " ".join(f"{k} {100 * (a['Delta_J'][k] / dJ(b, k) - 1):+.2f}" for k in ("phi", "t", "s", "T"))
                op_ = " ".join(f"{100 * (a['ope_recvac'][k] / b['ope_recvac'][k] - 1):+.2f}" for k in KO)
                print(f"  vs ED p_min {f:g} {nm:8s} J-cal %: {sp_} | ope %: {op_}")
        EH = os.path.join(HERE, "data", f"o3_drec_N{N}.json")
        if os.path.exists(EH):
            b = json.load(open(EH))["H"]
            print("  H vs ED %: " + " ".join(f"{k} {100 * (res['H']['Delta_J'][k] / (2 * b['Delta_T'][k] / b['Delta_T']['J']) - 1):+.3f}"
                                             for k in ("phi", "t", "s", "T"))
                  + " | ope " + " ".join(f"{100 * (res['H']['ope'][k] / b['ope'][k] - 1):+.2f}" for k in KO if k in b["ope"]))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def make_tables():
    """Markdown tables for RESULTS.md from data/o3_drec_N*.json.  usage: python -B make_tables.py 7 8 9

[research file: eb_drec/examples/o3_wf/make_tables.py]
    """
    import json, sys, numpy as np
    sys.path.insert(0, '.')
    _o3_drec = globals()['o3_drec'](); ref_ope, REF_D = _o3_drec.ref_ope, _o3_drec.REF_D   # was: from o3_drec import ref_ope, REF_D

    def main():
        R = ref_ope(0.944524)
        Ns = [int(x) for x in sys.argv[1:]]
        D = {N: json.load(open(f'data/o3_drec_N{N}.json')) for N in Ns}
        cols = [(N, c) for N in Ns for c in ('H', 'grow_C', 'grow_G')]
        lab = {'H': 'H', 'grow_C': 'C', 'grow_G': 'G'}
        hdr = lambda first: "| " + first + " | " + " | ".join(f"{lab[c]} N={N}" for N, c in cols) + " |\n|" + "---|" * (len(cols) + 2)
        NM = {'phi': 'φ', 't': 't', 's': 's', 'J': 'J', 'T': 'T', 'dphi': '∂φ', 'ds': '∂s', 'dt': '∂t', 't4': 't₄', "s'": "s'"}


        def val(N, c, sec, k):
            r = D[N][c]
            return r[sec].get(k, np.nan) if sec in r else np.nan


        def spec(calib):
            out = [hdr("state | CFT")]
            for k in ('phi', 't', 's', 'J', 'T', 'dphi', 'dt', 'ds', 't4'):
                ref = REF_D.get(k, {'dphi': 1 + REF_D['phi'], 'dt': 1 + REF_D['t'], 'ds': 1 + REF_D['s'], 't4': '<2.991'}.get(k))
                ref = ref if isinstance(ref, str) else f"{ref:.4f}"
                out.append(f"| {NM[k]} | {ref} | " + " | ".join(f"{val(N, c, calib, k):.4f}" for N, c in cols) + " |")
            return "\n".join(out)


        def raw():
            out = [hdr("state | CFT")]
            for k in ('phi', 't', 's', 'J', 'T'):
                out.append(f"| {NM[k]} | {REF_D[k]:.4f} | " + " | ".join("–" if c == 'H' else f"{D[N][c]['E'][k]:.4f}" for N, c in cols) + " |")
            return "\n".join(out)


        OPES = [('f_phiphis', 'f_φφs'), ('f_phiphit[nX]', 'f_φφt [nX]'), ('f_phiphit[nS]', 'f_φφt [nS]'), ('f_ttt[nS]', 'f_ttt [nS]'),
                ('f_tts[nS]', 'f_tts [nS]'), ('f_phiphiT', 'f_φφT'), ('f_ttT', 'f_ttT'), ('f_ssT', 'f_ssT'),
                ('f_sss[diag]', 'f_sss [diag]'), ('f_phiphis[diag]', 'f_φφs [diag]')]


        def opet(vac):
            out = [hdr("ratio | bootstrap")]
            for k, nm in OPES:
                out.append(f"| {nm} | {R[k]:.4f} | " + " | ".join(
                    f"{(D[N]['H']['ope'] if c == 'H' else D[N][c][vac])[k]:.4f}" for N, c in cols) + " |")
            return "\n".join(out)


        def devt():
            cc = [(N, c, v) for N in Ns for c in ('grow_C', 'grow_G') for v in ('ope_recvac', 'ope_H0vac')]
            out = ["| ratio | " + " | ".join(f"{lab[c]} N={N} {'0_rec' if v == 'ope_recvac' else '0_H'}" for N, c, v in cc) + " |",
                   "|" + "---|" * (len(cc) + 1)]
            for k, nm in OPES:
                out.append(f"| {nm} | " + " | ".join(f"{100 * (D[N][c][v][k] / D[N]['H']['ope'][k] - 1):+.2f}%" for N, c, v in cc) + " |")
            return "\n".join(out)


        def fidt():
            cc = [(N, c) for N in Ns for c in ('grow_C', 'grow_G')]
            out = ["| state | " + " | ".join(f"{lab[c]} N={N}" for N, c in cc) + " | capture N=" + str(Ns[-1]) + " |",
                   "|" + "---|" * (len(cc) + 2)]
            for k in ('0', 'phi', 't', 's', 'J', 'T', 'dphi', 'dt', 'ds', 't4', "s'"):
                out.append(f"| {NM.get(k, '0')} | " + " | ".join(f"{D[N][c]['fid'].get(k, np.nan):.3f}" for N, c in cc) +
                           f" | {D[Ns[-1]]['capture'].get(k, np.nan):.4f} |")
            return "\n".join(out)


        def wt():
            out = ["| N | caps (C, G) | Σ|w| C | Σ|w| G | dim (Q0,P3+) | trial vectors (Q0,P3+ / Q0,P3− / Q2,P3+) | max j residual |", "|---|---|---|---|---|---|---|"]
            for N in Ns:
                r = D[N]
                out.append(f"| {N} | {tuple(r['grow_C']['caps'])} | {r['grow_C']['sum_abs_w']:.2f} | {r['grow_G']['sum_abs_w']:.2f} | "
                           f"{r['dims']['0_1']} | 97 / 66 / 51 | {max(max(r[c]['j_residual'].values()) for c in ('grow_C', 'grow_G')):.0e} |")
            return "\n".join(out)


        for name, f in (("SPEC_T", lambda: spec('Delta_T')), ("SPEC_J", lambda: spec('Delta_J')), ("RAW", raw),
                        ("OPE_REC", lambda: opet('ope_recvac')), ("OPE_H0", lambda: opet('ope_H0vac')), ("DEV", devt),
                        ("FID", fidt), ("W", wt)):
            print(f"<!-- {name} -->\n{f()}\n")

    def cli(argv):
        sys.argv = list(argv)
        _os = __import__('os'); _here = _os.getcwd()
        _os.chdir(fuzzy.work_file('eb_drec/examples/o3_wf'))
        try:
            main()
        finally:
            _os.chdir(_here)
    return namespace(locals(), globals())


@section
def make_tsel_tables():
    """O(3) versions of the Ising letter's stress-tensor tables (prl/make_prl_Ttables.py): tab_Tprimary_o3.tex and
tab_generators_o3.tex in this folder, plus Markdown versions on stdout.  Data: data/o3_tsel_N*.json.
usage: python -B make_tsel_tables.py 7 8 9

[research file: eb_drec/examples/o3_wf/make_tsel_tables.py]
    """
    import os, json, sys
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/o3_wf/make_tsel_tables.py')))

    def main():
        Ns = [int(x) for x in sys.argv[1:] if os.path.exists(os.path.join(HERE, "data", f"o3_tsel_N{x}.json"))]
        D = {N: json.load(open(os.path.join(HERE, "data", f"o3_tsel_N{N}.json"))) for N in Ns}
        pick = lambda d, pref: next(v for k, v in d.items() if k.startswith(pref))
        pairname = lambda r: "two caps " + "(" + ",".join(map(str, r["pair"])) + ")"
        GEN_P = ((r"hemisphere", "hemi"), (r"two caps", "pair"), (r"$\mathcal{H}$, tuned", "H_density+n00"))
        GEN_G = GEN_P + ((r"$\mathcal{H}$, $\alpha=0$", "H_density"),)

        # ---- T primary table (LaTeX)
        rows = []
        for N, r in D.items():
            first = True
            for lab, k in GEN_P:
                g = pick(r["gens"], k)
                rows.append(f"{N if first else ''} & {lab} & {g['T_sel']['w_d2s']:.3f} & {g['T_sel']['f_phiphiT']:.3f} & "
                            f"{g['grow_C']['f_phiphiT']:.3f} & {g['grow_G']['f_phiphiT']:.3f} & {r['H']['f_phiphiT']:.3f}" + r" \\")
                first = False
            rows.append(r"\midrule")
        open(os.path.join(HERE, "tab_Tprimary_o3.tex"), "w").write(r"""\begin{tabular}{cl|cc|cc|c}
        \toprule
         & & \multicolumn{2}{c|}{selected among eigenstates of $H$} & \multicolumn{2}{c|}{projected $\Drec$} & \\
        $N$ & generator & weight of $\partial^2 s_H$ & $f_{\phi\phi T}$ & $\cC$ & $\cG$ & $|T_H\rangle$ \\
        \midrule
        """ + "\n".join(rows[:-1]) + "\n" + r"""\bottomrule
        \end{tabular}""")
        # ---- generator benchmark (LaTeX)
        rows = []
        for N, r in D.items():
            first = True
            for lab, k in GEN_G:
                g = pick(r["gens"], k); lab2 = lab + (" (" + ",".join(map(str, r["pair"])) + ")" if k == "pair" else "")
                rows.append(f"{N if first else ''} & {lab2} & {g['vac']:.3f} & {g['F_s_ds_Hinput']:.4f} & {g['grow_C']['F_d']:.3f} & "
                            f"{g['grow_C']['w_d2s']:.3f} & {g['grow_C']['f_phiphiT']:.3f}" + r" \\")
                first = False
            rows.append(r"\midrule")
        open(os.path.join(HERE, "tab_generators_o3.tex"), "w").write(r"""\begin{tabular}{cl|ccc|cc}
        \toprule
        $N$ & generator & $\|\mathcal{B}_z|0\rangle\|/\|\mathcal{B}_z|s\rangle\|$ & $F_{s\to\partial s}$ & $F_{\partial^2 s}$ & weight of $\partial^2 s_H$ & $f_{\phi\phi T}$ \\
        \midrule
        """ + "\n".join(rows[:-1]) + "\n" + r"""\bottomrule
        \end{tabular}""")

        # ---- Markdown
        NM = {"hemi": "hemisphere", "pair": "two caps", "H_density+n00": "𝓗, tuned", "H_density": "𝓗, α = 0"}
        for key, nm in (("f_phiphiT", "f_φφT"), ("f_ttT", "f_ttT"), ("f_ssT", "f_ssT")):
            print(f"**{nm}**\n")
            print(f"| N | generator | T_sel: weight of ∂²s_H | T_sel: {nm} | projected D_rec C | projected D_rec G | T_H |")
            print("|---|---|---|---|---|---|---|")
            for N, r in D.items():
                for i, (lab, k) in enumerate(GEN_P):
                    g = pick(r["gens"], k); lab2 = NM[k] + (" (" + ", ".join(map(str, r["pair"])) + ")" if k == "pair" else "")
                    print(f"| {N if i == 0 else ''} | {lab2} | {g['T_sel']['w_d2s']:.3f} | {g['T_sel'][key]:.3f} | {g['grow_C'][key]:.3f} | "
                          f"{g['grow_G'][key]:.3f} | {r['H'][key]:.3f} |")
            print()
        print("**Generator benchmark** (projected columns: scheme C)\n")
        print("| N | generator | ‖𝓑_z\\|0⟩‖/‖𝓑_z\\|s⟩‖ | F(s→∂s), H input | F(∂²s), rec. input | weight of ∂²s_H in T_proj | f_φφT | T fidelity before → after |")
        print("|---|---|---|---|---|---|---|---|")
        for N, r in D.items():
            for i, (lab, k) in enumerate(GEN_G):
                g = pick(r["gens"], k); lab2 = NM[k] + (" (" + ", ".join(map(str, r["pair"])) + ")" if k == "pair" else "")
                print(f"| {N if i == 0 else ''} | {lab2} | {g['vac']:.3f} | {g['F_s_ds_Hinput']:.4f} | {g['grow_C']['F_d']:.3f} | "
                      f"{g['grow_C']['w_d2s']:.3f} | {g['grow_C']['f_phiphiT']:.3f} | {g['grow_C']['before']['F_T']:.3f} → {g['grow_C']['F_T']:.3f} |")
        print()
        print("| N | T_H weight of ∂²s in unprojected T_rec, C / G | α (n00) | four_orbital fit residual |")
        print("|---|---|---|---|")
        for N, r in D.items():
            g = r["gens"]["hemi"]
            print(f"| {N} | {g['grow_C']['before']['w_d2s']:.3f} / {g['grow_G']['before']['w_d2s']:.3f} | {r['alpha_n00']:.5f} | "
                  f"{max(r['fit']['resid_delta'], r['fit']['resid_lap']):.0e} |")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def make_ttable():
    """Markdown tables for the T projection from data/o3_tproj_N*.json.  usage: python -B make_ttable.py 7 8 9

[research file: eb_drec/examples/o3_wf/make_ttable.py]
    """
    import json, sys, os

    def main():
        Ns = [int(x) for x in sys.argv[1:] if os.path.exists(f'data/o3_tproj_N{x}.json')]
        D = {N: json.load(open(f'data/o3_tproj_N{N}.json')) for N in Ns}
        REF = {"f_phiphiT": 0.1888, "f_ttT": 0.4400, "f_ssT": 0.5802}
        print("| N | vac ratio | s→∂s (H) | t→∂t (H) | ∂s→∂²s (H) | ∂s→T (H) | s→∂s rec C/G | d~∂²s_H C/G |")
        print("|---|---|---|---|---|---|---|---|")
        for N, r in D.items():
            g = r["gen_checks_H"]
            print(f"| {N} | {g['vac_ratio']:.0e} | {g['s->ds']:.4f} | {g['t->dt']:.4f} | {g['ds->d2s(L2 j0)']:.4f} | {g['ds->T(L2 j0)']:.4f} | "
                  f"{r['grow_C']['gen_checks_rec']['s->ds']:.3f}/{r['grow_G']['gen_checks_rec']['s->ds']:.3f} | {r['grow_C']['d_vs_d2sH']:.3f}/{r['grow_G']['d_vs_d2sH']:.3f} |")
        print()
        print("| N | scheme | F_T old → proj (oracle) | w(∂²s_H) old → proj (oracle) |"); print("|---|---|---|---|")
        for N, r in D.items():
            for s in ("grow_C", "grow_G"):
                o = r[s]
                print(f"| {N} | {s[-1]} | {o['old']['F_T']:.3f} → {o['proj']['F_T']:.3f} ({o['oracle']['F_T']:.3f}) | "
                      f"{o['old']['w_d2s']:.3f} → {o['proj']['w_d2s']:.3f} ({o['oracle']['w_d2s']:.3f}) |")
        print()
        for k, nm in (("f_phiphiT", "f_φφT"), ("f_ttT", "f_ttT"), ("f_ssT", "f_ssT")):
            print(f"**{nm}** (Ward-identity value {REF[k]:.4f})\n")
            print("| N | H | T_sel (H, K-primary) | C old | C proj | G old | G proj | C proj, 0_H | G proj, 0_H |"); print("|---|---|---|---|---|---|---|---|---|")
            for N, r in D.items():
                print(f"| {N} | {r['H'][k]:.4f} | {r['T_sel'][k]:.4f} | {r['grow_C']['old'][k]:.4f} | {r['grow_C']['proj'][k]:.4f} | "
                      f"{r['grow_G']['old'][k]:.4f} | {r['grow_G']['proj'][k]:.4f} | {r['grow_C']['proj_H0vac'][k]:.4f} | {r['grow_G']['proj_H0vac'][k]:.4f} |")
            print()
        print("| N | T_sel weight of ∂²s_H |"); print("|---|---|")
        for N, r in D.items():
            print(f"| {N} | {r['T_sel']['w_d2s']:.4f} |")

    def cli(argv):
        sys.argv = list(argv)
        _os = __import__('os'); _here = _os.getcwd()
        _os.chdir(fuzzy.work_file('eb_drec/examples/o3_wf'))
        try:
            main()
        finally:
            _os.chdir(_here)
    return namespace(locals(), globals())


STEPS = {'mps_on': dmrg.mps_on,
         'fm_on_mps': dmrg.fm_on_mps,
         'test_core': test_core,
         'o3_drec': o3_drec,
         'es_counts_o3': es_counts_o3,
         'o3_tproj': o3_tproj,
         'o3_tsel': o3_tsel,
         'fm_o3': fm_o3,
         'fm_o3_desc': fm_o3_desc,
         'o3_dmrg9': o3_dmrg9,
         'o3_mps': o3_mps,
         'o3_mps_analyze': o3_mps_analyze,
         'o3_casimir': o3_casimir,
         'o3_hcheck': o3_hcheck,
         'fm_o3_mps_analyze': fm_o3_mps_analyze,
         'make_tables': make_tables,
         'make_tsel_tables': make_tsel_tables,
         'make_ttable': make_ttable}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
