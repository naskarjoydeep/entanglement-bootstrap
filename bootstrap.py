"""The entanglement-bootstrap reconstruction: cap modular Hamiltonians, D_rec in schemes C, G and F, and the
OPE estimators.

Let A_l be the cap of the l northernmost orbitals. Its modular Hamiltonian K_l = -log rho_l, averaged over rotations,
is a combination of the dilatation operator D and of edge terms. A weighted sum of caps cancels the edge terms:
schemes C and G use three caps with geometric weights (curvature term 2 pi cos theta in C, 2 pi cos^2 theta / sin theta
in G), and scheme F uses the full modular Hamiltonian K_l - K_{N-l} of one cap. Diagonalizing D_rec in a trial space
of density modes acting on the ground state gives the reconstructed states, between which the OPE estimators take
matrix elements of the microscopic densities.

The sections were first written for the Ising model (model A of Zhu et al.); their driver steps run from ising.py,
and the other models reuse cap_lowrank, gram_lowrank and geo_hat of the F scheme (section fm_drec).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzzy                                                    # noqa: E402
from fuzzy import store, section, namespace                     # noqa: E402,F401


# ====================================================================================================
# Sections
# ====================================================================================================


@section
def drec():
    """Dilatation operator from cap modular Hamiltonians of a single fuzzy-sphere ground state (entanglement bootstrap).

  K_A      = -log rho_A for the orbital cap A = top l_A orbitals (m = s, ..., s-l_A+1), acting as K_A (x) 1.
  Kbar_A   = (1/4pi) int dOmega R(Omega) K_A R(Omega)^dag  = rank-0 (rotation-invariant) part of K_A.
             K_A commutes with L_z, so on |L M i>:  <L0i|Kbar|L0j> = (1/(2L+1)) sum_M <LMi|K_A|LMj>.
  D_rec    = sum_alpha lambda_alpha Kbar_{A_alpha}, lambdas fixed by geometry only:
             sum lambda V_A = 1 (normalisation of D),  sum lambda |dA| = 0 (leading edge term),
             optionally sum lambda C_A = 0 (curvature term, C_A = int_dA kappa_g = 2 pi cos theta_A).
  Continuum cap of angular radius theta_A (area fraction l_A/N: cos theta_A = 1 - 2 l_A/N):
             V_A = (1/4pi) int_A beta_A = (pi/2)(1-cos)^2/sin,  |dA| = 2 pi sin,  C_A = 2 pi cos.

Kbar is evaluated by Rayleigh-Ritz in a basis of low-lying eigenstates of the fuzzy-sphere H (used only as an
L-resolved basis; no H data enter D_rec).  M>0 partners are generated with J_+.  M<0 terms are obtained from
M>0 by the CFT parity P (P K_A P^-1 = K_A, P: M -> -M); checked explicitly at N=8.  P is the particle-hole parity of
the Letter (App. A): particle-hole conjugation combined with the flavor flip, which reverses L_z and maps each cap
to itself.  Letter notation: lambda_alpha = w_l (cap index alpha = l); V_A, |dA|, C_A = V, |dA|, C (scheme C);
scheme G replaces C_A by G_A = 2 pi cos^2/sin (ope_gs.geo).

[research file: eb_drec/drec.py]
    """
    import os, sys, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/drec.py')))
    sys.path.insert(0, os.path.dirname(HERE))
    _fs_fockfast = fuzzy; FastBasis, popcount, ONE = _fs_fockfast.FastBasis, _fs_fockfast.popcount, _fs_fockfast.ONE   # was: from fs.fockfast import FastBasis, popcount, ONE
    _fs_opsfast = fuzzy; build_jplus_fast = _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_jplus_fast

    VL, HF = (4.75, 1.0), 3.16


    GEOM = {"conv": "area"}   # 'area': cos = 1 - 2 lA/N ;  'mid': edge midway in <cos theta>_m = m/(s+1)


    def cap_geometry(lA, N):
        if GEOM["conv"] == "area":
            c = 1 - 2 * lA / N
        else:
            s = (N - 1) / 2
            c = (s - lA + 0.5) / (s + 1)
        sn = np.sqrt(max(1 - c * c, 0.0))
        return dict(cos=c, V=(np.pi / 2) * (1 - c) ** 2 / sn, dA=2 * np.pi * sn, C=2 * np.pi * c)


    def lambdas(caps, N, conditions=("V", "dA")):
        """Solve sum lambda_a g_a = (1, 0, 0...) for the listed geometric conditions."""
        G = np.array([[cap_geometry(l, N)[k] for l in caps] for k in conditions])
        rhs = np.zeros(len(conditions)); rhs[0] = 1.0
        return np.linalg.solve(G, rhs)


    # ----------------------------------------------------------------------------------------------
    def _split(N, states, lA, side):
        if side == "top":
            shift = np.int64(2 * (N - lA))
            return states >> shift, states & np.int64((1 << int(shift)) - 1)
        low = np.int64((1 << (2 * lA)) - 1)
        return states & low, states >> np.int64(2 * lA)


    def _join(N, a, b, lA, side):
        if side == "top":
            return (np.int64(a) << np.int64(2 * (N - lA))) | b
        return np.int64(a) | (b << np.int64(2 * lA))


    def cap_K(N, states, psi, lA, floor=1e-14, side="top"):
        """K_A = -log rho_A on the 4^lA-dim Fock space of the cap (dense).  side='top': m = s..s-lA+1
        (A modes highest, B ops first);  side='bottom': m = -s..-s+lA-1 (A modes lowest, A ops first).
        Either way K_A is parity-even and acts on its own factor without Jordan-Wigner signs."""
        A, B = _split(N, states, lA, side)
        ub, ib = np.unique(B, return_inverse=True)
        dA = 4 ** lA
        W = sp.csr_matrix((psi, (ib, A)), shape=(len(ub), dA))
        rho = (W.T @ W).toarray()
        w, U = np.linalg.eigh((rho + rho.T) / 2)
        tr = w.sum()
        w = np.clip(w, floor * tr, None)
        K = (U * (-np.log(w / tr))) @ U.T
        return K, np.sort(w / tr)[::-1]


    def _A_blocks(lA):
        a = np.arange(4 ** lA, dtype=np.int64)
        nA = popcount(a)
        mA = np.zeros_like(a)
        for j in range(lA):
            mA += j * (((a >> np.int64(2 * j)) & ONE) + ((a >> np.int64(2 * j + 1)) & ONE))
        blocks = {}
        for x, n, m in zip(a, nA, mA):
            blocks.setdefault((int(n), int(m)), []).append(int(x))
        return {k: np.array(v, dtype=np.int64) for k, v in blocks.items()}


    def kron_op(N, basis, K, lA, side="top"):
        """Sparse matrix of K_A (x) 1 in a FastBasis sector."""
        st = basis.states
        A, B = _split(N, st, lA, side)
        rows, cols, vals = [], [], []
        for key, blk in _A_blocks(lA).items():
            s = np.nonzero(np.isin(A, blk))[0]
            if len(s) == 0:
                continue
            a_s = A[s]
            for ap in blk:
                new = _join(N, ap, B[s], lA, side)
                idx, found = basis.lookup(new)
                if not found.all():
                    raise RuntimeError("block partner left the sector")
                rows.append(idx); cols.append(s); vals.append(K[ap, a_s])
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        return sp.csr_matrix((v, (r, c)), shape=(basis.dim, basis.dim))


    # ----------------------------------------------------------------------------------------------
    class LBasis:
        """Low-lying H eigenstates in L_z=0 plus their M>0 partners (J_+ ladders)."""

        def __init__(self, N, sp_, keep=None):
            self.N = N
            s = (N - 1) / 2
            self.s = s
            M0 = N * (N - 1) // 2
            sel = np.arange(len(sp_.energies)) if keep is None else keep
            self.L = sp_.ell[sel]; self.z2 = sp_.z2[sel]; self.P = sp_.parity[sel]
            self.E = sp_.energies[sel]; self.ell_res = sp_.ell_res[sel]
            self.Lmax = int(self.L.max())
            self.bases = [sp_.basis]
            self.V = [sp_.vectors[:, sel]]
            self.idx = [np.arange(len(sel))]            # which states live in sector m
            for m in range(1, self.Lmax + 1):
                b = FastBasis(s, N, M0 + m)
                Jp = build_jplus_fast(self.bases[-1], b)
                prev_idx = self.idx[-1]
                keep_m = np.array([k for k, i in enumerate(prev_idx) if self.L[i] >= m])
                Vm = Jp @ self.V[-1][:, keep_m]
                Ls = self.L[prev_idx[keep_m]]
                Vm = Vm / np.sqrt(Ls * (Ls + 1) - (m - 1) * m)[None, :]
                self.bases.append(b); self.V.append(Vm); self.idx.append(prev_idx[keep_m])

        def kbar(self, K, lA, side="top"):
            """Rotation average of K_A (x) 1 in the truncated basis (full n x n matrix, zero across L)."""
            n = len(self.L)
            tot = np.zeros((n, n))
            for m, (b, Vm, ix) in enumerate(zip(self.bases, self.V, self.idx)):
                Kop = kron_op(self.N, b, K, lA, side)
                G = Vm.T @ (Kop @ Vm)
                if m > 0:   # G_{-M} = p_i p_j G_M  (P: M -> -M), so the +-M pair contributes (1 + p_i p_j) G_M
                    p = self.P[ix]
                    G = G * (1.0 + p[:, None] * p[None, :])
                tot[np.ix_(ix, ix)] += G
            same = (self.L[:, None] == self.L[None, :])
            tot = tot * same / (2 * self.L[:, None] + 1)
            return (tot + tot.T) / 2


    def spectrum_of(op, lb, sector_keys=True):
        """Diagonalise op within (L, Z2, P) blocks; return list of (val, L, Z2, P)."""
        out = []
        keys = sorted(set(zip(lb.L.tolist(), lb.z2.tolist(), lb.P.tolist())))
        for k in keys:
            ii = np.nonzero((lb.L == k[0]) & (lb.z2 == k[1]) & (lb.P == k[2]))[0]
            ev = np.linalg.eigvalsh(op[np.ix_(ii, ii)])
            out += [(float(e), *k) for e in ev]
        return out
    return namespace(locals(), globals())


@section
def gs_scale():
    """Ground-state-only D_rec with caps up to the hemisphere (block-sparse cap modular Hamiltonians).

Same basis as gs_basis.py (|0>, one-body and CG-coupled two-body density modes on |0>, l <= l2max,
L <= Lmax).  Differences, needed for l_A up to N/2:
  * rho_A and K_A = -log rho_A are built block by block in (n_A, m_A) (rho_A commutes with both), with
    the same floor convention as drec.cap_K: eigenvalues clipped at floor*tr, so blocks absent from the
    state get K = -log(floor).
  * <v|K_A (x) 1|w> is computed by reshaping each vector into its (A-block, B) matrices; no Kronecker
    matrix is stored.
  * Sectors M = 0, 1, ..., Lmax are processed one at a time (J_+ ladders), so only two sets of basis
    vectors are held in memory.
  * M < 0 sectors are not built: the particle-hole parity P of the Letter (App. A) gives their contribution,
    the factor (1 + p_i p_j) in ope_gs.build.
usage: python -B gs_scale.py N [l2max=2] [Lmax=2] [lmin=1] [lmax=N//2]   -> data/kbar_gsS_N{N}_l{l2max}.npz

[research file: eb_drec/gs_scale.py]
    """
    import os, sys, time, types, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/gs_scale.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    _drec = globals()['drec'](); VL, HF = _drec.VL, _drec.HF   # was: from drec import VL, HF
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve
    _fs_fockfast = fuzzy; FastBasis, popcount, ONE = _fs_fockfast.FastBasis, _fs_fockfast.popcount, _fs_fockfast.ONE   # was: from fs.fockfast import FastBasis, popcount, ONE
    _fs_opsfast = fuzzy; build_density_mode_fast, build_spinflip_fast, build_parity_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_spinflip_fast, _fs_opsfast.build_parity_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_spinflip_fast, build_parity_fast, build_jplus_fast
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    CH = {"1": np.eye(2), "x": np.array([[0., 1], [1, 0]]), "z": np.diag([1., -1]), "y": np.array([[0., 1], [-1, 0]])}
    FLOOR = float(os.environ.get("EB_FLOOR", "1e-14"))   # override only for the floor-sensitivity check


    def a_keys(lA):
        a = np.arange(4 ** lA, dtype=np.int64)
        mA = np.zeros_like(a)
        for j in range(lA):
            mA += j * (((a >> np.int64(2 * j)) & ONE) + ((a >> np.int64(2 * j + 1)) & ONE))
        return popcount(a) * 10000 + mA


    def block_index(states, N, lA, keys_a):
        """For each (n_A, m_A) block present in the sector: state indices and their (a_local, b_local)."""
        shift = np.int64(2 * (N - lA))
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
        """K_A per block from the ground state (sector M=0)."""
        Kb, rho_w = {}, []
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            w, U = np.linalg.eigh(Psi @ Psi.T)
            rho_w.append(w)
            Kb[k] = (U, w)
        tr = sum(w.sum() for w in rho_w)
        out = {}
        for k, (U, w) in Kb.items():
            ww = np.clip(w / tr, FLOOR, None)
            out[k] = (U * (-np.log(ww))) @ U.T
        allw = np.concatenate(rho_w) / tr
        S = float(-(allw[allw > 1e-300] * np.log(allw[allw > 1e-300])).sum())
        return out, S


    def gram_K(V, bidx, Kb, dA_of):
        n = V.shape[1]
        G = np.zeros((n, n))
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            K = Kb[k] if k in Kb else -np.log(FLOOR) * np.eye(dA)
            KV = (K @ Vb.reshape(dA, dB * n)).reshape(dA, dB, n)
            G += np.tensordot(Vb, KV, axes=([0, 1], [0, 1]))
        return G


    def build_basis(N, psi0, secs, l2max, Lmax, log, pvac=1, chans2="1xzy", record=None):
        b0 = secs[0]
        Z = build_spinflip_fast(b0); P = pvac * build_parity_fast(b0)
        blocks = {}

        def add(v, L, key=None):
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return
            for z in (1, -1):
                w = (v + z * (Z @ v)) / 2
                if np.linalg.norm(w) < 1e-8 * nv:
                    continue
                for p in (1, -1):
                    u = (w + p * (P @ w)) / 2
                    if np.linalg.norm(u) > 1e-8 * nv:
                        blocks.setdefault((int(L), z, p), []).append(u / np.linalg.norm(u))
                        if record is not None:
                            record.setdefault(key, []).append((z, p, float(np.linalg.norm(u) / nv)))

        add(psi0, 0)
        for L in range(Lmax + 1):
            for a in CH:
                add(build_density_mode_fast(b0, b0, L, 0, CH[a]) @ psi0, L, ("1b", a, L))
        chans = [(a, l) for l in range(l2max + 1) for a in CH if a in chans2 and not (a == "1" and l == 0)]
        inner = {}                                    # n^b_{l2,-m}|0> in sector -m
        for (b, l2) in chans:
            for m in range(-l2, l2 + 1):
                inner[(b, l2, -m)] = build_density_mode_fast(b0, secs[-m], l2, -m, CH[b]) @ psi0
        acc = {}
        for ia_, (a, l1) in enumerate(chans):
            for m in range(-l1, l1 + 1):
                op = None
                for (b, l2) in chans[ia_:]:
                    if abs(m) > l2:
                        continue
                    for L in range(abs(l1 - l2), min(l1 + l2, Lmax) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) < 1e-14:
                            continue
                        if op is None:
                            op = build_density_mode_fast(secs[-m], b0, l1, m, CH[a])
                        key = (a, l1, b, l2, L)
                        acc[key] = acc.get(key, 0) + cg * (op @ inner[(b, l2, -m)])
        del inner
        for key in list(acc):                         # pop as we go to keep peak memory down
            add(acc.pop(key), key[4], ("2b",) + key)
        del acc
        Jp = build_jplus_fast(b0, secs[1])
        Vs, Ls, zs, ps = [], [], [], []
        for key in sorted(blocks):
            X = np.array(blocks[key]).T
            w, U = np.linalg.eigh(X.T @ X)
            k = w > 1e-10 * w.max()
            Y = X @ (U[:, k] / np.sqrt(w[k]))
            ell2 = np.sum((Jp @ Y) ** 2, axis=0)
            assert np.allclose(ell2, key[0] * (key[0] + 1), atol=1e-6), (key, ell2[:5])
            Vs.append(Y); Ls += [key[0]] * Y.shape[1]; zs += [key[1]] * Y.shape[1]; ps += [key[2]] * Y.shape[1]
            log(f"  block L={key[0]} Z2={key[1]:+d} P={key[2]:+d}: {Y.shape[1]}")
        return np.hstack(Vs), np.array(Ls), np.array(zs), np.array(ps)


    def main():
        a = sys.argv[1:]
        N = int(a[0]); l2max = int(a[1]) if len(a) > 1 else 2; Lmax = int(a[2]) if len(a) > 2 else 2
        lmin = int(a[3]) if len(a) > 3 else 1; lmax = int(a[4]) if len(a) > 4 else N // 2
        log = lambda m: print(m, flush=True)
        t0 = time.time()
        s = (N - 1) / 2; M0 = N * (N - 1) // 2
        sp_ = solve(N, Vl=VL, h=HF, nev=2, verbose=False, full_threshold=3000)
        assert sp_.ell[0] == 0 and sp_.z2[0] == 1, "vacuum labels"
        pvac = int(sp_.parity[0])               # -1 at odd N: measure P relative to the vacuum
        b0 = sp_.basis; psi0 = sp_.vectors[:, 0].copy(); E0 = float(sp_.energies[0]); del sp_
        secs = {0: b0}
        for m in range(1, max(l2max, Lmax) + 1):
            secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        log(f"N={N} dim={b0.dim}  ground state {time.time()-t0:.0f}s")
        ch2 = os.environ.get("EB_CHANS2", "1xzy")
        rec = {}
        V, L, z2, P = build_basis(N, psi0, secs, l2max, Lmax, log, pvac, chans2=ch2, record=rec)
        import json
        json.dump({repr(k): v for k, v in rec.items()},
                  open(os.path.join(HERE, "data", f"rawlabels_N{N}_{ch2}.json"), "w"))
        n = V.shape[1]; log(f"basis {n}  ({time.time()-t0:.0f}s)")
        caps = list(range(lmin, lmax + 1))
        Kb, SA, tot = {}, {}, {}
        for lA in caps:
            keys_a = a_keys(lA)
            bi = block_index(b0.states, N, lA, keys_a)
            Kb[lA], SA[lA] = cap_K_blocks(psi0, bi)
            tot[lA] = np.zeros((n, n))
        log(f"cap K built ({time.time()-t0:.0f}s)")
        ix = np.arange(n); Vm = V
        for m in range(0, Lmax + 1):
            if m > 0:
                keep = np.nonzero(L[ix] >= m)[0]
                Jp = build_jplus_fast(secs[m - 1], secs[m])
                Ls = L[ix[keep]]
                Vm = (Jp @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - (m - 1) * m)[None, :]
                ix = ix[keep]; del Jp
            for lA in caps:
                bi = block_index(secs[m].states, N, lA, a_keys(lA))
                G = gram_K(Vm, bi, Kb[lA], None)
                if m > 0:
                    p = P[ix]; G = G * (1.0 + p[:, None] * p[None, :])
                tot[lA][np.ix_(ix, ix)] += G
            log(f"  sector M={m}: {len(ix)} states ({time.time()-t0:.0f}s)")
        out = dict(L=L, z2=z2, P=P, E=np.zeros(n), N=N, E0=E0, pvac=pvac)
        same = (L[:, None] == L[None, :])
        for lA in caps:
            t = tot[lA] * same / (2 * L[:, None] + 1)
            out[f"kbar{lA}"] = (t + t.T) / 2; out[f"SA{lA}"] = SA[lA]
        tag = ("" if FLOOR == 1e-14 else f"_f{FLOOR:g}") + ("" if ch2 == "1xzy" else f"_{ch2}")
        path = os.path.join(HERE, "data", f"kbar_gsS_N{N}_l{l2max}{tag}.npz")
        np.savez(path, **out)
        log(f"done {time.time()-t0:.0f}s -> {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def ope_gs():
    """OPE coefficients from the ground state alone (exact diagonalisation).
Letter notation (Sec. IV, App. A): grow_C / grow_G = schemes C / G with caps (h-2, h-1, h), h = N//2 (combos_for);
|0>, sigma, eps, T = |0_rec>, sigma_rec, eps_rec, T_rec (T before the descendant projection); f_* = Eq. (ope).

States = eigenvectors of D_rec in the operator basis B (gs_scale.build_basis, built from |0> only);
OPE ratios as in fs/ope.py (2303.08844):
  f_sse = <s|n^z_00|e>/<0|n^z_00|s>,  f_sse[nx] = (<s|n^x_00|s>-<0|n^x_00|0>)/<0|n^x_00|e>,
  f_eee = (<e|n^x_00|e>-<0|n^x_00|0>)/<0|n^x_00|e>,
  f_ssT = sqrt(15/8)<s|n^z_20|T>/<0|n^z_00|s>,  f_eeT = sqrt(15/8)<e|n^x_20|T>/<0|n^x_00|e>.
Phase gauge: <0|n^z_00|s> > 0, <0|n^x_00|e> > 0, <0|n^x_20|T> > 0.  Compared with H eigenvectors at the same N.
usage: python -B ope_gs.py N [chans2=xz] [nevH=30]   -> data/ope_gs_N{N}_{chans2}.json

[research file: eb_drec/ope_gs.py]
    """
    import os, sys, json, time, itertools, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/ope_gs.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    G = globals()['gs_scale']()   # was: import gs_scale as G
    _drec = globals()['drec'](); VL, HF = _drec.VL, _drec.HF   # was: from drec import VL, HF
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast
    S15 = np.sqrt(15 / 8); ZM = np.diag([1., -1.]); XM = np.array([[0., 1.], [1., 0.]])
    REF = {"f_sse": 1.0519, "f_sse[nx]": 1.0519, "f_eee": 1.5324, "f_ssT": 0.3261, "f_eeT": 0.8892}


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)


    def ope_from(vecs, labels, ops):
        """vecs: columns; labels: list of (L,z2,P,energy-like order) used to pick 0, s, e, T."""
        L, Z, E = labels
        def pick(l, z, k, p=None):
            idx = [i for i in np.argsort(E) if L[i] == l and Z[i] == z and (p is None or labels_P[i] == p)]
            return idx[k]
        return None


    def compute(vecs, L, Z, P, order, ops):
        """order: sort key per state (eigenvalue).  Returns OPE dict."""
        def pick(l, z, k, p=None):
            idx = [i for i in np.argsort(order) if L[i] == l and Z[i] == z and (p is None or P[i] == p)]
            return idx[k]
        i0, isg, iep, iT = pick(0, 1, 0, 1), pick(0, -1, 0, 1), pick(0, 1, 1, 1), pick(2, 1, 0)
        v = {k: vecs[:, i].copy() for k, i in (("0", i0), ("s", isg), ("e", iep), ("T", iT))}
        me = lambda a, op, b: float(v[a] @ (ops[op] @ v[b]))
        for k, op, ref in (("s", "z0", "0"), ("e", "x0", "0"), ("T", "x2", "0")):
            if me(ref, op, k) < 0: v[k] *= -1
        out = {"f_sse": me("s", "z0", "e") / me("0", "z0", "s"),
               "f_sse[nx]": (me("s", "x0", "s") - me("0", "x0", "0")) / me("0", "x0", "e"),
               "f_eee": (me("e", "x0", "e") - me("0", "x0", "0")) / me("0", "x0", "e"),
               "f_ssT": S15 * me("s", "z2", "T") / me("0", "z0", "s"),
               "f_eeT": S15 * me("e", "x2", "T") / me("0", "x0", "e")}
        return out


    def build(N, ch2="xz", nevH=30, log=lambda m: print(m, flush=True)):
        """Ground state, basis B, rotation-averaged caps kb[c], density ops; returns a dict."""
        s = (N - 1) / 2; M0 = N * (N - 1) // 2; t0 = time.time()
        sp_ = solve(N, Vl=VL, h=HF, nev=nevH, verbose=False, full_threshold=3000)
        pvac = int(sp_.parity[0]); b0 = sp_.basis; psi0 = sp_.vectors[:, 0].copy()
        log(f"N={N}: solve nev={nevH} ({time.time()-t0:.0f}s)")
        secs = {0: b0}
        for m in (1, 2): secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        V, L, z2, P = G.build_basis(N, psi0, secs, 2, 2, lambda m: None, pvac, chans2=ch2)
        n = V.shape[1]; caps = list(range(1, N // 2 + 1)); Kb = {}; tot = {c: np.zeros((n, n)) for c in caps}
        for c in caps:
            Kb[c] = G.cap_K_blocks(psi0, G.block_index(b0.states, N, c, G.a_keys(c)))[0]
        ix = np.arange(n); Vm = V
        for m in range(0, 3):
            if m > 0:
                keep = np.nonzero(L[ix] >= m)[0]; Jp = build_jplus_fast(secs[m - 1], secs[m]); Ls = L[ix[keep]]
                Vm = (Jp @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - (m - 1) * m)[None, :]; ix = ix[keep]
            for c in caps:
                Gm = G.gram_K(Vm, G.block_index(secs[m].states, N, c, G.a_keys(c)), Kb[c], None)
                if m > 0:
                    p = P[ix]; Gm = Gm * (1 + p[:, None] * p[None, :])
                tot[c][np.ix_(ix, ix)] += Gm
        same = (L[:, None] == L[None, :]) & (z2[:, None] == z2[None, :]) & (P[:, None] == P[None, :])
        kb = {c: (lambda t: (t + t.T) / 2)(tot[c] * (L[:, None] == L[None, :]) / (2 * L[:, None] + 1)) for c in caps}
        log(f"  basis {n}, caps built ({time.time()-t0:.0f}s)")
        ops = {"z0": build_density_mode_fast(b0, b0, 0, 0, ZM), "x0": build_density_mode_fast(b0, b0, 0, 0, XM),
               "z2": build_density_mode_fast(b0, b0, 2, 0, ZM), "x2": build_density_mode_fast(b0, b0, 2, 0, XM)}
        return dict(sp=sp_, V=V, L=L, z2=z2, P=P, kb=kb, ops=ops, pvac=pvac, n=n, secs=secs, Kb=Kb, psi0=psi0)


    def rec_states(B, cc, cd):
        """Eigenvalues and full-space eigenvectors of D_rec for caps cc and conditions cd."""
        L, z2, P, kb, n = B["L"], B["z2"], B["P"], B["kb"], B["n"]
        w = lam(cc, B["N"], cd); D = sum(wi * kb[x] for x, wi in zip(cc, w))
        evals = np.zeros(n); evecs = np.zeros((n, n))
        for key in set(zip(L.tolist(), z2.tolist(), P.tolist())):
            ii = np.nonzero((L == key[0]) & (z2 == key[1]) & (P == key[2]))[0]
            e, U = np.linalg.eigh(D[np.ix_(ii, ii)]); evals[ii] = e; evecs[np.ix_(ii, ii)] = U
        return evals, B["V"] @ evecs


    def combos_for(N):
        h = N // 2
        c = {"grow_C": ((h - 2, h - 1, h), ("V", "dA", "C")), "grow_G": ((h - 2, h - 1, h), ("V", "dA", "G"))}
        if N >= 10:
            c["345_C"] = ((3, 4, 5), ("V", "dA", "C"))
        return c


    def main():
        N = int(sys.argv[1]); ch2 = sys.argv[2] if len(sys.argv) > 2 else "xz"; nevH = int(sys.argv[3]) if len(sys.argv) > 3 else 30
        t0 = time.time(); log = lambda m: print(m, flush=True)
        B = build(N, ch2, nevH, log); B["N"] = N
        sp_, L, z2, P, kb, ops, pvac, n = (B[k] for k in ("sp", "L", "z2", "P", "kb", "ops", "pvac", "n"))
        res = {"N": N, "basis": n, "REF": REF}
        # H eigenvectors (comparison only)
        res["H"] = compute(sp_.vectors, sp_.ell, sp_.z2, sp_.parity * pvac, sp_.energies, ops)
        combos = combos_for(N)
        for name, (cc, cd) in combos.items():
            if not all(x in kb for x in cc): continue
            evals, Phi = rec_states(B, cc, cd)
            res[name] = compute(Phi, L, z2, P, evals, ops)
            res[name]["caps"] = list(cc)
        path = os.path.join(HERE, "data", f"ope_gs_N{N}_{ch2}.json"); json.dump(res, open(path, "w"), indent=1)
        log(f"{'':10s} " + " ".join(f"{k:>10s}" for k in REF))
        log(f"{'bootstrap':10s} " + " ".join(f"{REF[k]:10.4f}" for k in REF))
        for name in ["H"] + [k for k in combos if k in res]:
            log(f"{name:10s} " + " ".join(f"{res[name][k]:10.4f}" for k in REF))
        log(f"done {time.time()-t0:.0f}s -> {os.path.basename(path)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def ope_mixing():
    """Which Hamiltonian eigenstates make up the D_rec states used for the OPE ratios (exact diagonalisation).

For each cap combination of ope_gs.py, the D_rec eigenvectors sigma, eps, T (picked exactly as in ope_gs.compute) are
expanded in the H eigenvectors of the same (L, Z2, P) sector.  Prints the fidelity |<O_H|O_rec>|^2 and the largest
components of T_rec with their H dimensions (T calibrated to 3), and checks that the OPE ratios agree with
data/ope_gs_N{N}_xz.json.
usage: python -B ope_mixing.py N [N ...]   -> data/ope_mixing_N{N}.json

[research file: eb_drec/ope_mixing.py]
    """
    import os, sys, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/ope_mixing.py'))); sys.path.insert(0, HERE)
    O = globals()['ope_gs']()   # was: import ope_gs as O


    def picks(L, Z, P, order):
        def pick(l, z, k, p=None):
            idx = [i for i in np.argsort(order) if L[i] == l and Z[i] == z and (p is None or P[i] == p)]
            return idx[k]
        return {"0": pick(0, 1, 0, 1), "s": pick(0, -1, 0, 1), "e": pick(0, 1, 1, 1), "T": pick(2, 1, 0)}


    def main():
        for N in map(int, sys.argv[1:]):
            B = O.build(N, "xz", 30); B["N"] = N
            sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
            iH = picks(LH, ZH, PH, EH); E0 = EH[iH["0"]]; ET = EH[iH["T"]]
            DH = 3 * (EH - E0) / (ET - E0)
            out = {"N": N}
            ref = json.load(open(os.path.join(HERE, "data", f"ope_gs_N{N}_xz.json")))
            for name, (cc, cd) in O.combos_for(N).items():
                if not all(x in B["kb"] for x in cc): continue
                ev, Phi = O.rec_states(B, cc, cd)
                ir = picks(B["L"], B["z2"], B["P"], ev)
                ope = O.compute(Phi, B["L"], B["z2"], B["P"], ev, B["ops"])
                dev = max(abs(ope[k] - ref[name][k]) for k in O.REF)
                row = {"ope_check_maxdev": dev, "fid": {}, "T_components": []}
                for k in ("0", "s", "e", "T"):
                    row["fid"][k] = float((sp.vectors[:, iH[k]] @ Phi[:, ir[k]]) ** 2)
                # variant: exact input vacuum in place of the D_rec vacuum (eps orthogonalised against it)
                Phi2 = Phi.copy(); psi0 = sp.vectors[:, iH["0"]]
                Phi2[:, ir["0"]] = psi0
                ve = Phi2[:, ir["e"]] - (psi0 @ Phi2[:, ir["e"]]) * psi0; Phi2[:, ir["e"]] = ve / np.linalg.norm(ve)
                row["ope_exact_vac"] = O.compute(Phi2, B["L"], B["z2"], B["P"], ev, B["ops"])
                row["ope"] = ope
                # attribution: H eigenstates throughout, with one state replaced by its D_rec counterpart
                colsH = sp.vectors[:, [iH[k] for k in ("0", "s", "e", "T")]]
                def swapped(which):
                    Psi = np.zeros((sp.vectors.shape[0], 4)); lab = [1, 1, 1, 1]
                    for c, k in enumerate(("0", "s", "e", "T")):
                        Psi[:, c] = Phi[:, ir[k]] if k == which else colsH[:, c]
                    return O.compute(Psi, np.array([0, 0, 0, 2]), np.array([1, -1, 1, 1]), np.array([1, 1, 1, 1]),
                                     np.array([0., 1., 2., 3.]), B["ops"])
                row["swap"] = {k: swapped(k) for k in ("none", "0", "s", "e", "T")}
                vT = Phi[:, ir["T"]]
                sec = [j for j in range(len(EH)) if LH[j] == 2 and ZH[j] == 1 and PH[j] == PH[iH["T"]]]
                w = sorted(((float((sp.vectors[:, j] @ vT) ** 2), float(DH[j])) for j in sec), reverse=True)
                row["T_components"] = w[:4]; row["T_weight_in_nevH"] = float(sum(x for x, _ in w))
                out[name] = row
                print("      ope  " + " ".join(f"{abs(ope[k]):.4f}" for k in O.REF) + "   exact-vac " + " ".join(f"{abs(row['ope_exact_vac'][k]):.4f}" for k in O.REF), flush=True)
                print(f"N={N} {name:7s} check {dev:.1e}  fid s {row['fid']['s']:.4f} e {row['fid']['e']:.4f} "
                      f"T {row['fid']['T']:.4f} 0 {row['fid']['0']:.6f} | T_rec = " + ", ".join(f"{x:.3f}@{d:.2f}" for x, d in w[:3])
                      + f"  (sum {row['T_weight_in_nevH']:.3f})", flush=True)
            json.dump(out, open(os.path.join(HERE, "data", f"ope_mixing_N{N}.json"), "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def fm_drec():
    """Scheme F: D_rec from full modular Hamiltonians  Khat_l = K_l - K_{lbar}  (Ising, exact diagonalization).

Continuum (Letter Eqs. CHM, generators): for a cap of angle theta the full modular Hamiltonian is
    Khat_A = K_A - K_Abar = (2 pi / sin th) int_{S^2} (e.n - cos th) T_00 = (pi / sin th) e.Lambda - 2 pi cot th D,
with no additive constant.  Its rotation average is Vhat(th) D with
    Vhat(th) = V(th) - V(pi - th) = -2 pi cot th.
Edge terms (Letter Eq. expansion): exchanging A and Abar keeps |dA| and G and flips the sign of C, so
    avg Khat_l = Vhat D + 2 C(th) Ebar_1 + O(kappa^3),
and under the Letter's assumption E_k^{-nu} ~ (-1)^k E_k^{nu} also Ebar_1 = 0, so the edge terms cancel to all orders.
Single-cap scheme      F_l  :  D = avg Khat_l / Vhat_l.
A two-cap combination that also removes the C term (sum w Vhat = 1, sum w Chat = 0, Chat = 2 C = 4 pi cos th) is
ill-conditioned: Vhat / Chat = -1/(2 sin th) is nearly the same for caps near the hemisphere (N = 8, caps 2 and 3:
weights -2.6 and +5.1, reconstructed states with zero fidelity).  It is not computed.

Implementation.
  * avg K_{lbar} = avg K_{N-l}: the complement of the top-l cap is the bottom (N-l) cap, a rotated top (N-l) cap,
    and the rotation average is rotation invariant.  So avg Khat_l = kb[l] - kb[N-l] with the usual top caps.
  * Caps with more than half the orbitals have rho of rank <= 4^(N-l).  Every cap is stored in low-rank form,
        K = kmin * 1 + sum_k (kappa_k - kmin) |u_k><u_k|,   kappa_k = -log max(p_k, pmin),  kmin = -log pmin,
    the floor convention of the Letter (App. A), identical to gs_scale.cap_K_blocks for the small caps.
  * Purity gives K_l|0> = K_{N-l}|0> exactly, so the vacuum row of avg Khat vanishes (checked, 'vac_row').
  * The kernel weight w_ker = <phi| avg (1 - P_supp(N-l)) |phi> of each state measures how much of avg K_{N-l}
    comes from the floor: d avg Khat / d kmin = -avg(1 - P_supp).  Reported for the selected states.
Trial space, rotation average, probes and OPE estimators are those of ope_gs.py (production, chans2 = xz).

usage: .venv/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_drec.py N [pmin list, e.g. 1e-10,1e-14,1e-18] [nevH=30] [model=A|B|V2|MV]
       -> full_modular/data/fm_[model_]N{N}_p{pmin}.json  (no model tag for A)

[research file: eb_drec/full_modular/fm_drec.py]
    """
    import os, sys, json, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_drec.py')))
    EB = os.path.dirname(HERE)
    sys.path.insert(0, EB); sys.path.insert(0, os.path.dirname(EB))
    G = globals()['gs_scale']()   # was: import gs_scale as G
    O = globals()['ope_gs']()   # was: import ope_gs as O
    _drec = globals()['drec'](); VL, HF = _drec.VL, _drec.HF   # was: from drec import VL, HF
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast


    # ------------------------------------------------------------------------------------------- geometry
    def geo_hat(l, N):
        c = 1 - 2 * l / N
        s = np.sqrt(1 - c * c)
        return dict(V=-2 * np.pi * c / s, C=4 * np.pi * c)


    def weights_hat(caps, N, conds):
        Gm = np.array([[geo_hat(l, N)[k] for l in caps] for k in conds])
        r = np.zeros(len(conds)); r[0] = 1.0
        return np.linalg.solve(Gm, r)


    # ------------------------------------------------------------------------------------------- low-rank caps
    def cap_lowrank(psi, bidx, pmin):
        """Per (n_A, m_A) block: (U, d) with K = kmin 1 + U diag(d) U^T on that block, d = kappa - kmin."""
        sv = {}
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB)); Psi[ia, ib] = psi[idx]
            U, s, _ = np.linalg.svd(Psi, full_matrices=False)
            sv[k] = (U, s * s)
        tr = sum(p.sum() for _, p in sv.values())
        kmin = -np.log(pmin)
        out = {}
        for k, (U, p) in sv.items():
            d = -np.log(np.clip(p / tr, pmin, None)) - kmin      # zero for clipped (kernel-like) values
            keep = d != 0
            out[k] = (U[:, keep], d[keep], U[:, p / tr > 0])      # last: support of rho (for the kernel weight)
        return out, kmin


    def gram_lowrank(V, bidx, LR, kmin):
        """<v_i| K (x) 1 |v_j> and <v_i| (1 - P_supp) (x) 1 |v_j> for K in low-rank form."""
        n = V.shape[1]
        GK = np.zeros((n, n)); GS = np.zeros((n, n)); G1 = np.zeros((n, n))
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n)); Vb[ia, ib] = V[idx]
            Vf = Vb.reshape(dA, dB * n)
            one = np.tensordot(Vb, Vb, axes=([0, 1], [0, 1]))
            G1 += one
            if k not in LR:
                GK += kmin * one
                continue
            U, d, Us = LR[k]
            if U.shape[1]:
                X = (U.T @ Vf).reshape(U.shape[1], dB, n)
                GK += kmin * one + np.tensordot(X * d[:, None, None], X, axes=([0, 1], [0, 1]))
            else:
                GK += kmin * one
            if Us.shape[1]:
                Xs = (Us.T @ Vf).reshape(Us.shape[1], dB, n)
                GS += np.tensordot(Xs, Xs, axes=([0, 1], [0, 1]))
        return GK, G1 - GS


    # ------------------------------------------------------------------------------------------- build
    def build(N, pmin, nevH=30, ch2="xz", log=print, model="A"):
        s = (N - 1) / 2; M0 = N * (N - 1) // 2; t0 = time.time()
        if model == "A":
            Vl, hf = VL, HF
        else:                                   # the four Ising Hamiltonians of the Letter (App. C 2)
            sys.path.insert(0, os.path.join(EB, "examples", "ising_variants"))
            import models
            Vl, hf = models.get(model, N)
        sp_ = solve(N, Vl=Vl, h=hf, nev=nevH, verbose=False, full_threshold=3000)
        pvac = int(sp_.parity[0]); b0 = sp_.basis; psi0 = sp_.vectors[:, 0].copy()
        log(f"N={N}: H solve nev={nevH} ({time.time()-t0:.0f}s)")
        secs = {0: b0}
        for m in (1, 2):
            secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        V, L, z2, P = G.build_basis(N, psi0, secs, 2, 2, lambda m: None, pvac, chans2=ch2)
        n = V.shape[1]; h = N // 2
        small = sorted({h - 2, h - 1, h})
        caps = sorted(set(small) | {N - l for l in small})
        ops = {"z0": build_density_mode_fast(b0, b0, 0, 0, O.ZM), "x0": build_density_mode_fast(b0, b0, 0, 0, O.XM),
               "z2": build_density_mode_fast(b0, b0, 2, 0, O.ZM), "x2": build_density_mode_fast(b0, b0, 2, 0, O.XM)}
        return dict(N=N, sp=sp_, V=V, L=L, z2=z2, P=P, ops=ops, pvac=pvac, n=n, small=small, caps=caps,
                    secs=secs, psi0=psi0, t0=t0, model=model, Vl=list(Vl), h=float(hf))


    def build_caps(B, pmin, log=print):
        """Rotation-averaged K of every cap (kb) and kernel-projector averages (kw) at floor pmin."""
        N, n, caps, secs, psi0, L, P, V, t0 = (B[k] for k in ("N", "n", "caps", "secs", "psi0", "L", "P", "V", "t0"))
        b0 = secs[0]
        LR, kmin = {}, None
        for c in caps:
            LR[c], kmin = cap_lowrank(psi0, G.block_index(b0.states, N, c, G.a_keys(c)), pmin)
        log(f"  basis {n}, caps {caps} in low-rank form ({time.time()-t0:.0f}s)")
        tot = {c: np.zeros((n, n)) for c in caps}; ker = {c: np.zeros((n, n)) for c in caps}
        ix = np.arange(n); Vm = V
        for m in range(0, 3):
            if m > 0:
                keep = np.nonzero(L[ix] >= m)[0]; Jp = build_jplus_fast(secs[m - 1], secs[m]); Ls = L[ix[keep]]
                Vm = (Jp @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - (m - 1) * m)[None, :]; ix = ix[keep]
            for c in caps:
                GK, GKer = gram_lowrank(Vm, G.block_index(secs[m].states, N, c, G.a_keys(c)), LR[c], kmin)
                if m > 0:
                    p = P[ix]; f = 1 + p[:, None] * p[None, :]; GK = GK * f; GKer = GKer * f
                tot[c][np.ix_(ix, ix)] += GK; ker[c][np.ix_(ix, ix)] += GKer
            log(f"  sector m={m} done ({time.time()-t0:.0f}s)")
        sym = lambda t: (t + t.T) / 2
        nrm = (L[:, None] == L[None, :]) / (2 * L[:, None] + 1)
        kb = {c: sym(tot[c] * nrm) for c in caps}
        kw = {c: sym(ker[c] * nrm) for c in caps}
        return kb, kw


    def diag_sectors(D, L, z2, P):
        n = len(L); ev = np.zeros(n); U = np.zeros((n, n))
        for key in set(zip(L.tolist(), z2.tolist(), P.tolist())):
            ii = np.nonzero((L == key[0]) & (z2 == key[1]) & (P == key[2]))[0]
            e, W = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = W
        return ev, U


    def analyse(B, D, kerop=None):
        """Spectrum, OPE estimators, fidelities and kernel weights for one D (trial-space matrix)."""
        L, z2, P, V, sp_ = B["L"], B["z2"], B["P"], B["V"], B["sp"]
        ev, U = diag_sectors(D, L, z2, P); Phi = V @ U
        pick = lambda l, z, k, p=None: [i for i in np.argsort(ev) if L[i] == l and z2[i] == z
                                        and (p is None or P[i] == p)][k]
        sel = {"0": pick(0, 1, 0, 1), "s": pick(0, -1, 0, 1), "e": pick(0, 1, 1, 1), "T": pick(2, 1, 0),
               "ds": pick(1, -1, 0), "de": pick(1, 1, 0)}
        e0 = ev[sel["0"]]
        ivac = int(np.argmax((U.T @ (V.T @ sp_.vectors[:, 0])) ** 2))      # state closest to the input vacuum
        out = {"ope": O.compute(Phi, L, z2, P, ev, B["ops"]),
               "gaps": {k: float(ev[i] - e0) for k, i in sel.items() if k != "0"},
               "below_vac": int(np.sum((L == 0) & (z2 == 1) & (P == 1) & (ev < ev[ivac] - 1e-9))),
               "e_vac_input": float(ev[ivac] - e0)}
        # Hamiltonian partners (same labels, lowest first) for fidelities
        pv = sp_.parity * B["pvac"]
        hp = lambda l, z, k, p=None: [i for i in np.argsort(sp_.energies) if sp_.ell[i] == l and sp_.z2[i] == z
                                      and (p is None or pv[i] == p)][k]
        hsel = {"0": hp(0, 1, 0, 1), "s": hp(0, -1, 0, 1), "e": hp(0, 1, 1, 1), "T": hp(2, 1, 0)}
        out["fid"] = {k: float((sp_.vectors[:, hsel[k]] @ Phi[:, sel[k]]) ** 2) for k in hsel}
        if kerop is not None:
            out["w_ker"] = {k: float(U[:, i] @ kerop @ U[:, i]) for k, i in sel.items()}
        return out


    def run_one(B, pmin, log):
        N = B["N"]; sp_ = B["sp"]; small = B["small"]
        kb, kw = build_caps(B, pmin, log=log)
        res = {"N": N, "pmin": pmin, "basis": B["n"], "REF": O.REF, "model": B["model"], "Vl": B["Vl"], "h": B["h"]}
        res["H"] = {"ope": O.compute(sp_.vectors, sp_.ell, sp_.z2, sp_.parity * B["pvac"], sp_.energies, B["ops"])}
        h = N // 2                                            # existing schemes, caps (h-2, h-1, h)
        for name, cd in (("C", ("V", "dA", "C")), ("G", ("V", "dA", "G"))):
            w = O.lam((h - 2, h - 1, h), N, cd)
            res[name] = analyse(B, sum(wi * kb[c] for c, wi in zip((h - 2, h - 1, h), w)))
        khat = {l: kb[l] - kb[N - l] for l in small if 2 * l != N}      # scheme F
        cvac = B["V"].T @ sp_.vectors[:, 0]
        res["vac_in_trial"] = float(cvac @ cvac)
        res["vac_row"] = {str(l): float(np.linalg.norm(khat[l] @ cvac) / np.linalg.norm(khat[l], 2)) for l in khat}
        for l in khat:
            Vh = geo_hat(l, N)["V"]
            res[f"F{l}"] = analyse(B, khat[l] / Vh, kerop=kw[N - l])
            res[f"F{l}"]["Vhat"] = Vh
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        tag = "" if B["model"] == "A" else f"{B['model']}_"
        path = os.path.join(HERE, "data", f"fm_{tag}N{N}_p{pmin:g}.json")
        json.dump(res, open(path, "w"), indent=1)
        log(f"== model {B['model']} N={N} pmin={pmin:g}: vacuum residual of avg Khat {max(res['vac_row'].values()):.1e}, "
            f"input vacuum weight in trial space {res['vac_in_trial']:.6f}")
        keys = list(O.REF)
        log(f"{'':8s} " + " ".join(f"{k:>10s}" for k in keys))
        log(f"{'boot':8s} " + " ".join(f"{O.REF[k]:10.4f}" for k in keys))
        names = ["H", "C", "G"] + [k for k in res if k.startswith("F")]
        for nm in names:
            log(f"{nm:8s} " + " ".join(f"{abs(res[nm]['ope'][k]):10.4f}" for k in keys))
        log("gaps (uncalibrated D units; CFT s 0.518 e 1.413 T 3 ds 1.518 de 2.413) and fidelities")
        for nm in names[1:]:
            r = res[nm]
            g = " ".join(f"{k}={v:6.3f}" for k, v in r["gaps"].items())
            f = " ".join(f"{k}={v:.4f}" for k, v in r["fid"].items())
            wk = (" | w_ker " + " ".join(f"{k}={abs(v):.3f}" for k, v in r["w_ker"].items())) if "w_ker" in r else ""
            log(f"{nm:5s} {g} | F {f} | below_vac {r['below_vac']}{wk}")
        log(f"  -> {os.path.relpath(path, EB)} ({time.time()-B['t0']:.0f}s)")


    def main():
        N = int(sys.argv[1])
        pmins = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1e-14").split(",")]
        nevH = int(sys.argv[3]) if len(sys.argv) > 3 else 30
        model = sys.argv[4] if len(sys.argv) > 4 else "A"
        log = lambda m: print(m, flush=True)
        B = build(N, 1e-14, nevH, log=log, model=model)
        for p in pmins:
            run_one(B, p, log)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())
