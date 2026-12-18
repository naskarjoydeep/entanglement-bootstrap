"""The 3d Yang-Lee (Lee-Yang edge) CFT: a non-unitary test, where the ground state of a
complex-symmetric Hamiltonian replaces the density matrix by a transition matrix.

yl_ed is the Ising fuzzy-sphere model in a large transverse field h plus an imaginary longitudinal field i lam
(H^T = H, bilinear c-product u^T v). yl_drec builds the transition-matrix cap Hamiltonians K_A = -Log rho_A with a
PT-consistent branch ("pt"), the c-orthonormal trial space and scheme C (switches YL_CUT, the Takagi cutoff, and
YL_TAIL, the kernel floor; production YL_CUT = 1e-4, YL_TAIL = 1e-10). yl_tune / yl_point / yl_cost fix lam on
the H side; yl_scan finds the conformal point of D_rec itself; yl_ope gives |C_phiphiphi| from H and from D_rec over
all real cap triples; yl_ope_analyze evaluates both at their own conformal points; yl_basis_check,
yl_basis_cutcheck and yl_rho_diag are the basis and spectrum checks; yl_n14 is the memory-lean driver of the N = 14
point (and its N = 12 gate), yl14_analyze its report. analyze_drec and edge_shift_test are the Ising helpers these
scripts import (cap weights).

Steps: yl_drec N h lam [abs|log|pt] [channels]; yl_tune N h lo hi; yl_point N h target [lo hi]; yl_cost N h,...;
yl_scan N h target,...|lam:...; yl_ope N lam,...; yl_ope_analyze; yl_analyze file.npz ...; yl_basis_check N h lam;
yl_basis_cutcheck N h lam; yl_rho_diag N h lam; yl_n14 run N lams [jmax [tails]] | auto N lo hi | report files;
yl14_analyze gate | report files. The research runs used the venv (numpy 2); the transition-matrix files
yl_kbar_*.npz and the N = 14 raw files (about 15 min of ED per coupling, the machine alone) are not stored.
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
def analyze_drec():
    """D_rec = sum lambda Kbar for cap combinations; compare with 3d Ising CFT dimensions.

usage: python -B analyze_drec.py file.npz [file.npz ...]

[research file: eb_drec/analyze_drec.py]
    """
    import os, sys, itertools, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/analyze_drec.py'))); sys.path.insert(0, HERE)
    _drec = bootstrap.drec(); lambdas, cap_geometry = _drec.lambdas, _drec.cap_geometry   # was: from drec import lambdas, cap_geometry

    REF = [  # name, L, Z2, P (None = any), index within (L,Z2[,P]), Delta_CFT
        ("sigma", 0, -1, 1, 0, 0.518149), ("eps", 0, 1, 1, 1, 1.412625), ("d sigma", 1, -1, None, 0, 1.518149),
        ("d eps", 1, 1, None, 0, 2.412625), ("box sigma", 0, -1, 1, 1, 2.518149), ("d2 sigma", 2, -1, None, 0, 2.518149),
        ("T", 2, 1, None, 0, 3.0), ("box eps", 0, 1, 1, 2, 3.412625), ("eps'", 0, 1, 1, 3, 3.82968),
    ]


    def load(path):
        d = np.load(path)
        kb = {int(k[4:]): d[k] for k in d.files if k.startswith("kbar")}
        return d, kb


    def drec_levels(d, kb, caps, lam):
        op = sum(l * kb[c] for c, l in zip(caps, lam))
        L, z2, P = d["L"], d["z2"], d["P"]
        blocks = {}
        for key in sorted(set(zip(L.tolist(), z2.tolist(), P.tolist()))):
            ii = np.nonzero((L == key[0]) & (z2 == key[1]) & (P == key[2]))[0]
            blocks[key] = np.linalg.eigvalsh(op[np.ix_(ii, ii)])
        vac = blocks[(0, 1, 1)][0]
        out = {}
        for name, l, z, p, i, ref in REF:
            if p is None:
                vals = np.sort(np.concatenate([blocks.get((l, z, pp), []) for pp in (1, -1)]))
            else:
                vals = blocks.get((l, z, p), np.array([]))
            out[name] = vals[i] - vac if len(vals) > i else np.nan
        return out


    def score(lv):
        errs = [lv[n] - ref for n, *_, ref in REF]
        return float(np.nanmean(np.abs(errs))), errs


    def report(path, combos):
        d, kb = load(path)
        N = int(d["N"])
        print(f"\n{os.path.basename(path)}   caps available {sorted(kb)}")
        print(f"{'caps':>10} {'conds':>8} {'X=sum lam C':>11} | " + " ".join(f"{n[:7]:>7}" for n, *_ in REF) + " | MAE")
        print(f"{'CFT':>10} {'':>8} {'':>11} | " + " ".join(f"{r[-1]:7.3f}" for r in REF))
        rows = []
        for caps, conds in combos:
            if not all(c in kb for c in caps):
                continue
            lam = lambdas(caps, N, conds)
            X = sum(l * cap_geometry(c, N)["C"] for c, l in zip(caps, lam))
            lv = drec_levels(d, kb, caps, lam)
            mae, _ = score(lv)
            rows.append(dict(caps=caps, conds=conds, X=X, lam=lam, lv=lv, mae=mae))
            print(f"{str(caps):>10} {'+'.join(conds):>8} {X:11.3f} | " + " ".join(f"{lv[n]:7.3f}" for n, *_ in REF)
                  + f" | {mae:.3f}")
        return rows

    def main():
        for p in sys.argv[1:]:
            d, kb = load(p)
            N = int(d["N"]); cs = sorted(kb)
            combos = [((N // 5, 2 * N // 5), ("V", "dA"))]                      # the talk's choice
            combos += [(c, ("V", "dA")) for c in itertools.combinations(cs, 2)]
            combos += [(c, ("V", "dA", "C")) for c in itertools.combinations(cs, 3)]
            report(p, combos)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def edge_shift_test():
    """Edge-shift test: does a shifted effective cap edge explain the ~11% X=0 scale deficit?

Two families for the effective edge of the orbital cap with l_A orbitals:
  orb : cos theta_A = 1 - 2 (l_A + delta)/N        (shift by delta orbitals; delta=0 is the area convention)
  geo : theta_A = arccos(1 - 2 l_A/N) + eta/sqrt(s) (shift by eta magnetic lengths, l_B/R = 1/sqrt(s))
For each shift, lambdas are recomputed from the shifted V, |dA|, C.  CFT-blind collapse diagnostics:
  rms2 : rms residual of the linear-in-X fit of the two-cap levels (all pairs), averaged over levels
  spr3 : std of the three-cap (V,dA,C) levels across triples, averaged over levels
CFT-facing: scale = least-squares a with a*levels ~ CFT for the X=0 intercepts (a=1: no deficit).
usage: python -B edge_shift_test.py

[research file: eb_drec/edge_shift_test.py]
    """
    import os, sys, glob, itertools, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/edge_shift_test.py'))); sys.path.insert(0, HERE)
    _analyze_drec = globals()['analyze_drec'](); load, drec_levels, REF = _analyze_drec.load, _analyze_drec.drec_levels, _analyze_drec.REF   # was: from analyze_drec import load, drec_levels, REF
    NAMES = [r[0] for r in REF]; CFT = np.array([r[-1] for r in REF])


    def geom(lA, N, fam, x):
        if fam == "orb":
            c = 1 - 2 * (lA + x) / N
        else:
            s = (N - 1) / 2
            c = np.cos(np.arccos(1 - 2 * lA / N) + x / np.sqrt(s))
        sn = np.sqrt(max(1 - c * c, 1e-300))
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / sn, dA=2 * np.pi * sn, C=2 * np.pi * c)


    def lam(caps, N, conds, fam, x):
        G = np.array([[geom(l, N, fam, x)[k] for l in caps] for k in conds])
        r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(G, r)


    def levels(d, kb, caps, la):
        lv = drec_levels(d, kb, caps, la); return np.array([lv[n] for n in NAMES])


    def diag(d, kb, N, fam, x):
        cs = sorted(kb)
        P = []
        for caps in itertools.combinations(cs, 2):
            la = lam(caps, N, ("V", "dA"), fam, x)
            X = sum(l * geom(c, N, fam, x)["C"] for c, l in zip(caps, la))
            P.append((X, levels(d, kb, caps, la)))
        Xs = np.array([p[0] for p in P]); Y = np.array([p[1] for p in P])
        A = np.stack([np.ones(len(Xs)), Xs], 1)
        coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
        rms2 = float(np.sqrt(np.nanmean((A @ coef - Y) ** 2)))
        v0 = coef[0]
        T3 = [levels(d, kb, c, lam(c, N, ("V", "dA", "C"), fam, x)) for c in itertools.combinations(cs, 3)]
        T3 = np.array(T3)
        spr3 = float(np.nanmean(T3.std(0))) if len(T3) > 1 else np.nan
        a = float(v0 @ CFT / (v0 @ v0))
        shape = float(np.mean(np.abs(v0 * 3 / v0[NAMES.index("T")] - CFT)))
        return dict(rms2=rms2, spr3=spr3, scale=a, shape=shape, v0=v0.tolist(), Xrange=[float(Xs.min()), float(Xs.max())])


    def main():
        files = {}
        for p in glob.glob(os.path.join(HERE, "data", "kbar_N*_nev*.npz")):
            N = int(os.path.basename(p).split("_")[1][1:]); nev = int(p.split("nev")[1].split(".")[0])
            if N not in files or nev > files[N][1]:
                files[N] = (p, nev)
        out = {}
        for fam, grid in (("orb", np.round(np.arange(-0.8, 0.81, 0.1), 2)), ("geo", np.round(np.arange(-0.8, 0.81, 0.1), 2))):
            for N in sorted(files):
                d, kb = load(files[N][0])
                rows = [dict(x=float(x), **diag(d, kb, N, fam, x)) for x in grid]
                out[f"{fam}_N{N}"] = rows
                print(f"\n[{fam}] N={N} caps={sorted(kb)}")
                print(f"{'shift':>6} {'rms2':>7} {'spr3':>7} {'scale':>7} {'shape':>7}   sigma   eps     T  (X=0)")
                for r in rows:
                    v = r["v0"]
                    print(f"{r['x']:6.2f} {r['rms2']:7.4f} {r['spr3']:7.4f} {r['scale']:7.3f} {r['shape']:7.3f}  "
                          f"{v[0]:6.3f} {v[1]:6.3f} {v[6]:6.3f}")
        json.dump(out, open(os.path.join(HERE, "data", "edge_shift.json"), "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def yl_ed():
    """3d Yang-Lee on the fuzzy sphere: Ising H(h > h_c) + i*lam*sum_a (n_a,up - n_a,dn).

H is complex symmetric (H^T = H), so the left eigenvector of an eigenvalue is the transpose of the right
one; the natural bilinear form is the c-product u^T v.

[research file: eb_drec/yl_ed.py]
    """
    import os, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_ed.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    _fs_fockfast = fuzzy; FastBasis, popcount = _fs_fockfast.FastBasis, _fs_fockfast.popcount   # was: from fs.fockfast import FastBasis, popcount
    _fs_opsfast = fuzzy; build_hamiltonian_fast, build_jplus_fast, build_parity_fast, _MASK_UP = _fs_opsfast.build_hamiltonian_fast, _fs_opsfast.build_jplus_fast, _fs_opsfast.build_parity_fast, _fs_opsfast._MASK_UP   # was: from fs.opsfast import build_hamiltonian_fast, build_jplus_fast, build_parity_fast, _MASK_UP
    _fs_pseudo = fuzzy; haldane_V = _fs_pseudo.haldane_V   # was: from fs.pseudo import haldane_V
    VL = (4.75, 1.0)


    def sz_diag(b):
        st = b.states; full = np.int64((1 << b.nmode) - 1)
        return (popcount(st & _MASK_UP) - popcount(st & ~_MASK_UP & full)).astype(float)


    def build(N, h, lam, M=0):
        s = (N - 1) / 2; b = FastBasis(s, N, N * (N - 1) // 2 + M)
        H = build_hamiltonian_fast(b, VL, h, V=haldane_V(s, VL)).astype(complex)
        return (H + 1j * lam * sp.diags(sz_diag(b))).tocsr(), b


    def spectrum(N, h, lam, nev=40, dense_max=4000):
        H, b = build(N, h, lam)
        if b.dim <= dense_max:
            w, v = np.linalg.eig(H.toarray())
        else:
            w, v = spla.eigs(H, k=nev, which="SR", tol=1e-12)
        o = np.argsort(w.real); w, v = w[o][:nev], v[:, o][:, :nev]
        s = (N - 1) / 2; b1 = FastBasis(s, N, N * (N - 1) // 2 + 1)
        Jp = build_jplus_fast(b, b1)
        jj = np.real(np.einsum("ij,ij->j", (Jp @ v).conj(), Jp @ v) / np.einsum("ij,ij->j", v.conj(), v))
        ell = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(jj, 0))) / 2).astype(int)
        P = build_parity_fast(b)
        pv = np.real(np.einsum("ij,ij->j", v.conj(), P @ v) / np.einsum("ij,ij->j", v.conj(), v))
        return w, v, ell, pv, H, b

    def main():
        N = int(sys.argv[1])
        H0, b = build(N, 4.0, 0.0); P = build_parity_fast(b); D = sp.diags(sz_diag(b))
        print("||[P, H_Ising]|| =", spla.norm(P @ H0 - H0 @ P), "  ||[P, Sz]|| =", spla.norm(P @ D - D @ P),
              "  ||{P, Sz}|| =", spla.norm(P @ D + D @ P))
        for h in [float(x) for x in sys.argv[2].split(",")]:
            print(f"\nN={N} h={h}:  lam  | lowest levels (Re, Im) with L")
            for lam in np.arange(0.0, 3.01, 0.25):
                w, v, ell, pv, _, _ = spectrum(N, h, lam, nev=8)
                print(f"  {lam:4.2f} | " + "  ".join(f"{x.real:8.3f}{x.imag:+.2f}i(L{l})" for x, l in zip(w[:6], ell[:6])))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_drec():
    """Ground-state-only D_rec for a non-Hermitian (complex symmetric) H: 3d Yang-Lee on the fuzzy sphere.

Right ground state R (lowest Re E), left = R^T, c-normalised R^T R = 1.
  rho_A   = Tr_B R R^T  (complex symmetric transition matrix), per (n_A, m_A) block
  K_A     = Q f(Lambda) Q^T with rho_A = Q Lambda Q^T, Q^T Q = 1;  f = -log|lam| ("abs") or -Log lam ("log")
  basis   = R, n^a_{L0} R, sum_m CG n^a_{l1 m} n^b_{l2,-m} R  (a,b in 1,x,z,iy; l <= 2), c-orthonormalised
  average = (2L+1)^-1 sum_{M=-L..L} V_M^T K V_M, M>0 by J+, M<0 by J- = J+^T
D_rec levels come from the complex symmetric matrix sum lambda Kbar; compared with the H spectrum.
usage: python -B yl_drec.py N h lam [f=abs|log] [chans2=1xzy]

[research file: eb_drec/yl_drec.py]
    """
    import os, sys, time, itertools, numpy as np, scipy.sparse.linalg as spla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_drec.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _yl_ed = globals()['yl_ed'](); build = _yl_ed.build   # was: from yl_ed import build
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    _edge_shift_test = globals()['edge_shift_test'](); lambdas = _edge_shift_test.lam   # was: from edge_shift_test import lam as lambdas
    FLOOR = 1e-14


    def c_eig(M):
        """M = Q diag(w) Q^T with Q^T Q = 1 for complex symmetric diagonalisable M."""
        w, Q = np.linalg.eig(M)
        nrm = np.sqrt(np.einsum("ij,ij->j", Q, Q))
        return w, Q / nrm[None, :], float(np.min(np.abs(np.einsum("ij,ij->j", Q, Q)) / np.linalg.norm(Q, axis=0) ** 2))


    def takagi(G):
        """Complex symmetric G = Q diag(sig) Q^T, Q unitary, sig >= 0 (SVD + square root of the phase matrix)."""
        from scipy.linalg import sqrtm
        U, sig, Wh = np.linalg.svd(G)
        Z = U.conj().T @ Wh.T            # unitary, symmetric, block diagonal on degenerate sig
        Q = U @ sqrtm(Z)
        return Q, sig


    def c_orthonormal(X, cut=float(os.environ.get("YL_CUT", "1e-6"))):
        """Columns W spanning X with W^T W = 1 (bilinear form); drops near-dependent and near-isotropic directions."""
        X = X / np.linalg.norm(X, axis=0)
        Q, sig = takagi(X.T @ X)
        k = sig > cut * sig.max()
        return X @ (Q[:, k].conj() / np.sqrt(sig[k])), int((~k).sum())


    TAIL = float(os.environ.get("YL_TAIL", "0"))    # |w| < TAIL -> treated as kernel: K = -log(TAIL), no phase


    def _pt_f(w, fkind, tol=1e-6):
        """PT-consistent -log of rho_A eigenvalues.  Real eigenvalues (|Im| < tol |w|): -log|w| (the sign is a
        metric eta, rho = eta e^{-K}); genuinely complex: principal -Log w ("pt") or -log|w| ("mag")."""
        mag = np.maximum(np.abs(w), FLOOR)
        if fkind == "mag":
            return -np.log(mag)
        real = np.abs(w.imag) < tol * np.abs(w)
        f = -np.log(mag) - 1j * np.angle(w)
        f[real] = -np.log(mag[real])
        if TAIL > 0:
            f[np.abs(w) < TAIL] = -np.log(TAIL)
        return f


    def cap_K(R, bidx, fkind):
        """K_A per block.  fkind 'log': -logm(rho + floor) (principal, Schur); 'abs': -1/2 logm(rho^2);
        'pt'/'mag': eigen-decomposition rho = Q W Q^-1 with the PT-consistent f above.
        Returns K blocks, max |Im eig rho_A|, #eig with Re<0, worst reconstruction error."""
        from scipy.linalg import logm
        out, imx, negs, rec = {}, 0.0, 0, 0.0
        tr = sum(np.sum(R[idx] ** 2) for idx, *_ in bidx.values())
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Psi = np.zeros((dA, dB), complex); Psi[ia, ib] = R[idx]
            rho = (Psi @ Psi.T) / tr
            w, Q = np.linalg.eig(rho); imx = max(imx, float(np.max(np.abs(w.imag))))
            negs += int(np.sum((w.real < -1e-12)))
            if fkind == "log":
                out[k] = -logm(rho + FLOOR * np.eye(dA))
            elif fkind == "abs":
                out[k] = -0.5 * logm(rho @ rho + FLOOR ** 2 * np.eye(dA))
            else:
                Qi = np.linalg.inv(Q)
                rec = max(rec, float(np.abs(Q @ np.diag(w) @ Qi - rho).max() / max(np.abs(rho).max(), 1e-300)))
                out[k] = (Q * _pt_f(w, fkind)) @ Qi
                out[k] = 0.5 * (out[k] + out[k].T)          # rho is complex symmetric, so is f(rho)
        return out, imx, negs, rec


    def gram(V, bidx, Kb, dAll):
        n = V.shape[1]; Gm = np.zeros((n, n), complex)
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            Vb = np.zeros((dA, dB, n), complex); Vb[ia, ib] = V[idx]
            K = Kb[k] if k in Kb else -np.log(FLOOR) * np.eye(dA)
            Gm += np.tensordot(Vb, (K @ Vb.reshape(dA, dB * n)).reshape(dA, dB, n), axes=([0, 1], [0, 1]))
        return Gm


    def pipeline(N, h, lam, fkind="abs", ch2="1xzy"):
        """Everything up to the rotation-averaged caps; returns a dict (also used by yl_ope.py)."""
        s = (N - 1) / 2; M0 = N * (N - 1) // 2; t0 = time.time()
        H, b0 = build(N, h, lam)
        w, v = spla.eigs(H, k=40, which="SR", tol=1e-13) if b0.dim > 4000 else np.linalg.eig(H.toarray())
        o = np.argsort(w.real); w, v = w[o], v[:, o]
        R = v[:, 0] / np.sqrt(v[:, 0] @ v[:, 0])
        print(f"N={N} h={h} lam={lam}: E0={w[0]:.8f}  ({time.time()-t0:.0f}s)", flush=True)
        secs = {0: b0}
        for m in (1, 2): secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        # basis vectors at M=0 with their L
        CH = G.CH; raw = [(R, 0)]
        for L in range(3):
            for a in CH: raw.append((build_density_mode_fast(b0, b0, L, 0, CH[a]) @ R, L))
        chans = [(a, l) for l in range(3) for a in CH if a in ch2 and not (a == "1" and l == 0)]
        for i, (a, l1) in enumerate(chans):
            for (bb, l2) in chans[i:]:
                for L in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    x = np.zeros_like(R)
                    for m in range(-min(l1, l2), min(l1, l2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) > 1e-14:
                            x += cg * (build_density_mode_fast(secs[-m], b0, l1, m, CH[a]) @
                                       (build_density_mode_fast(b0, secs[-m], l2, -m, CH[bb]) @ R))
                    raw.append((x, L))
        Vs, Ls, dropped = [], [], []
        for L in range(3):                         # c-orthonormal basis of each L block (Takagi of the c-Gram)
            X = np.array([x for x, l in raw if l == L and np.linalg.norm(x) > 1e-9]).T   # drop vectors that vanish exactly
            Y, nd = c_orthonormal(X); Vs.append(Y); Ls += [L] * Y.shape[1]; dropped.append(nd)
        V = np.hstack(Vs); Lv = np.array(Ls); n = V.shape[1]
        Gc = V.T @ V
        print(f"  basis {n} (L=0,1,2: {[(Lv==l).sum() for l in range(3)]}, dropped {dropped}); "
              f"c-orthonormality err {np.abs(Gc - np.eye(n)).max():.1e}", flush=True)
        caps = list(range(1, N // 2 + 1)); Kb, tot = {}, {}
        for c in caps:
            bi = G.block_index(b0.states, N, c, G.a_keys(c)); Kb[c], imx, ng, rec = cap_K(R, bi, fkind)
            tot[c] = np.zeros((n, n), complex)
            print(f"  cap {c}: max |Im eig rho_A| = {imx:.1e}, eigenvalues with Re<0: {ng}, eig reconstruction err {rec:.1e}", flush=True)
        # ladders
        vec = {0: (np.arange(n), V)}
        for m in (1, 2):
            ixp, Vp = vec[m - 1]; keep = np.nonzero(Lv[ixp] >= m)[0]; Ls_ = Lv[ixp[keep]]
            Jp = build_jplus_fast(secs[m - 1], secs[m])
            vec[m] = (ixp[keep], (Jp @ Vp[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (m - 1) * m)[None, :])
            ixm, Vm = vec[-(m - 1)] if m > 1 else vec[0]
            keep = np.nonzero(Lv[ixm] >= m)[0]; Ls_ = Lv[ixm[keep]]
            Jm = build_jplus_fast(secs[-m], secs[-(m - 1)]).T            # J- : sector -(m-1) -> -m
            vec[-m] = (ixm[keep], (Jm @ Vm[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (m - 1) * m)[None, :])
        for m, (ix, Vm) in vec.items():
            for c in caps:
                bi = G.block_index(secs[m].states, N, c, G.a_keys(c))
                tot[c][np.ix_(ix, ix)] += gram(Vm, bi, Kb[c], None)
        same = Lv[:, None] == Lv[None, :]
        kb = {c: tot[c] * same / (2 * Lv[:, None] + 1) for c in caps}
        return dict(L=Lv, N=N, h=h, lam=lam, w=w, v=v, R=R, b0=b0, V=V, gram=Gc, kb=kb, caps=caps, t0=t0)


    def main():
        N, h, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
        fkind = sys.argv[4] if len(sys.argv) > 4 else "abs"; ch2 = sys.argv[5] if len(sys.argv) > 5 else "1xzy"
        P_ = pipeline(N, h, lam, fkind, ch2); Lv, w, Gc, kb, caps, t0 = P_["L"], P_["w"], P_["gram"], P_["kb"], P_["caps"], P_["t0"]
        out = dict(L=Lv, N=N, h=h, lam=lam, E=w[:40], fkind=fkind, gram=Gc)
        for c in caps:
            out[f"kbar{c}"] = (kb[c] + kb[c].T) / 2
        cut = os.environ.get("YL_CUT", "1e-6"); tail = os.environ.get("YL_TAIL", "0")
        tag = "" if tail == "0" else f"_tail{tail}"
        path = os.path.join(HERE, "data", f"yl_kbar_N{N}_h{h:g}_lam{lam:.4f}_{fkind}_cut{cut}{tag}.npz")
        np.savez(path, **out)
        print(f"done {time.time()-t0:.0f}s -> {os.path.basename(path)}", flush=True)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def yl_tune():
    """Tune lam at fixed h so that the phi tower is conformal: (E_dphi - E_phi) = (E_T - E_0)/3.
States: 0 = vacuum (lowest), phi = lowest L=0 excited, dphi = lowest L=1, L=2: [d2phi, T, ...].
usage: python -B yl_tune.py N h lam_lo lam_hi

[research file: eb_drec/yl_tune.py]
    """
    import os, sys, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_tune.py'))); sys.path.insert(0, HERE)
    _yl_ed = globals()['yl_ed'](); spectrum = _yl_ed.spectrum   # was: from yl_ed import spectrum


    def levels(N, h, lam, nev=30):
        w, v, ell, pv, H, b = spectrum(N, h, lam, nev=nev)
        if np.max(np.abs(w[:6].imag)) > 1e-6:
            return None
        E = w.real; e0 = E[0]
        L0 = [E[i] for i in range(1, len(E)) if ell[i] == 0]; L1 = [E[i] for i in range(len(E)) if ell[i] == 1]
        L2 = [E[i] for i in range(len(E)) if ell[i] == 2]; L3 = [E[i] for i in range(len(E)) if ell[i] == 3]
        sc = 3.0 / (L2[1] - e0)
        return dict(phi=sc * (L0[0] - e0), dphi=sc * (L1[0] - e0), box=sc * (L0[1] - e0), d2phi=sc * (L2[0] - e0),
                    T=3.0, L0=[sc * (x - e0) for x in L0[:5]], L1=[sc * (x - e0) for x in L1[:4]],
                    L2=[sc * (x - e0) for x in L2[:4]], L3=[sc * (x - e0) for x in L3[:3]])


    def f(N, h, lam):
        r = levels(N, h, lam)
        return None if r is None else (r["dphi"] - r["phi"] - 1.0, r)

    def main():
        N, h, lo, hi = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
        flo, _ = f(N, h, lo); fhi = f(N, h, hi)
        while fhi is None:
            hi = (lo + hi) / 2; fhi = f(N, h, hi)
        fhi = fhi[0]
        print(f"bracket f({lo})={flo:.3f} f({hi})={fhi:.3f}")
        for _ in range(40):
            mid = (lo + hi) / 2; fm = f(N, h, mid)
            if fm is None:
                hi = mid; continue
            if np.sign(fm[0]) == np.sign(flo):
                lo, flo = mid, fm[0]
            else:
                hi = mid
            if hi - lo < 1e-7:
                break
        r = f(N, h, (lo + hi) / 2)[1]
        print(f"N={N} h={h}: lam_c={0.5*(lo+hi):.6f}  phi={r['phi']:.4f} dphi={r['dphi']:.4f} box(phi)={r['box']:.4f} d2phi={r['d2phi']:.4f}")
        print("   L0:", np.round(r["L0"], 3), " L1:", np.round(r["L1"], 3), " L2:", np.round(r["L2"], 3), " L3:", np.round(r["L3"], 3))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_cost():
    """Conformality cost for 3d Yang-Lee (Fan-Dong-Vishwanath 2505.06342, eq. 8), with T(=second L=2) at 3:
f = min_a sum (a*dE - dE_CFT)^2 over dphi-phi=1, box-phi=2, d2phi-phi=2, dbox-phi=3, T-0=3.
States: phi = 1st excited L=0, box = 2nd excited L=0, dphi = 1st L=1, dbox = 2nd L=1, d2phi = 1st L=2,
T = 2nd L=2.  usage: python -B yl_cost.py N h1,h2,...

[research file: eb_drec/yl_cost.py]
    """
    import os, sys, numpy as np
    from scipy.optimize import minimize_scalar
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_cost.py'))); sys.path.insert(0, HERE)
    _yl_ed = globals()['yl_ed'](); spectrum = _yl_ed.spectrum   # was: from yl_ed import spectrum


    def tower(N, h, lam, nev=24):
        w, v, ell, pv, H, b = spectrum(N, h, lam, nev=nev)
        if np.max(np.abs(w[:10].imag)) > 1e-7:
            return None
        E = w.real; e0 = E[0]
        g = lambda L: [E[i] - e0 for i in range(1, len(E)) if ell[i] == L]
        L0, L1, L2 = g(0), g(1), g(2)
        if len(L0) < 2 or len(L1) < 2 or len(L2) < 2:
            return None
        phi = L0[0]
        d = np.array([L1[0] - phi, L0[1] - phi, L2[0] - phi, L1[1] - phi, L2[1]]); t = np.array([1, 2, 2, 3, 3.])
        a = d @ t / (d @ d); f = float(np.sum((a * d - t) ** 2))
        return dict(f=f, a=a, phi=a * phi, lv=dict(phi=a * phi, dphi=a * L1[0], box=a * L0[1], d2phi=a * L2[0],
                    dbox=a * L1[1], T=a * L2[1], L0=[a * x for x in L0[:5]], L1=[a * x for x in L1[:4]],
                    L2=[a * x for x in L2[:4]]))


    def lam_ep(N, h, hi=30.0):
        lo = 0.0
        if tower(N, h, hi) is not None:
            return hi
        for _ in range(30):
            mid = (lo + hi) / 2
            if tower(N, h, mid) is None: hi = mid
            else: lo = mid
        return lo


    def best(N, h):
        ep = lam_ep(N, h)
        r = minimize_scalar(lambda x: (tower(N, h, x) or {"f": 1e3})["f"], bounds=(0, ep), method="bounded",
                            options={"xatol": 1e-5})
        return r.x, ep, tower(N, h, r.x)

    def main():
        N = int(sys.argv[1])
        for h in [float(x) for x in sys.argv[2].split(",")]:
            lam, ep, t = best(N, h)
            lv = t["lv"]
            print(f"N={N} h={h:5.1f}: lam*={lam:.4f} (EP {ep:.4f})  f={t['f']:.4f}  phi={lv['phi']:.3f} dphi={lv['dphi']:.3f} "
                  f"box={lv['box']:.3f} d2phi={lv['d2phi']:.3f} dbox={lv['dbox']:.3f} T={lv['T']:.3f}  L0={np.round(lv['L0'],2)}", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_point():
    """lam at which the T-calibrated H spectrum has phi = target (bisection below the exceptional point).
usage: python -B yl_point.py N h target

[research file: eb_drec/yl_point.py]
    """
    import os, sys, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_point.py'))); sys.path.insert(0, HERE)
    _yl_cost = globals()['yl_cost'](); tower, lam_ep = _yl_cost.tower, _yl_cost.lam_ep   # was: from yl_cost import tower, lam_ep


    def lam_for_phi(N, h, target, lo=None, hi=None, tol=1e-9):
        if lo is None:
            ep = lam_ep(N, h); lo, hi = 0.0, ep
        else:
            ep = float("nan")
        for _ in range(60):
            if hi - lo < tol:
                break
            mid = (lo + hi) / 2; t = tower(N, h, mid)
            if t is None or t["lv"]["phi"] < target: hi = mid
            else: lo = mid
        return lo, ep, tower(N, h, lo)

    def main():
        N, h, tg = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
        if len(sys.argv) > 5:
            lam, ep, t = lam_for_phi(N, h, tg, float(sys.argv[4]), float(sys.argv[5]), tol=2e-4)
        else:
            lam, ep, t = lam_for_phi(N, h, tg)
        lv = t["lv"]
        print(f"N={N} h={h}: lam={lam:.6f} (EP {ep:.6f}) cost={t['f']:.4f} phi={lv['phi']:.3f} dphi={lv['dphi']:.3f} "
              f"box={lv['box']:.3f} d2phi={lv['d2phi']:.3f} dbox={lv['dbox']:.3f} T={lv['T']:.3f}")
        print("   L0", np.round(lv["L0"], 3), " L1", np.round(lv["L1"], 3), " L2", np.round(lv["L2"], 3))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_analyze():
    """D_rec levels (generalised eigenproblem with the c-Gram) vs the H spectrum, both calibrated on T = 3.
usage: python -B yl_analyze.py file.npz [file2 ...]

[research file: eb_drec/yl_analyze.py]
    """
    import os, sys, itertools, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_analyze.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    _edge_shift_test = globals()['edge_shift_test'](); lambdas = _edge_shift_test.lam   # was: from edge_shift_test import lam as lambdas
    _yl_ed = globals()['yl_ed'](); spectrum = _yl_ed.spectrum   # was: from yl_ed import spectrum
    NAMES = ["phi", "dphi", "box", "d2phi", "dbox", "T", "L0_3"]


    def tower_from(levels_by_L):
        """levels_by_L[L] = sorted complex levels (vacuum removed from L=0 list)."""
        L0, L1, L2 = levels_by_L[0], levels_by_L[1], levels_by_L[2]
        vals = np.array([L0[0], L1[0], L0[1], L2[0], L1[1], L2[1], L0[2]])
        return vals * 3 / vals[5].real


    def drec(d, caps, conds):
        N = int(d["N"]); la = lambdas(caps, N, conds, "orb", 0)
        D = sum(l * d[f"kbar{c}"] for c, l in zip(caps, la)); Gc = d["gram"]; L = d["L"]
        out = {}
        for l in range(3):
            ii = np.nonzero(L == l)[0]
            ev = np.linalg.eigvals(np.linalg.solve(Gc[np.ix_(ii, ii)], D[np.ix_(ii, ii)]))   # generalised (c-Gram)
            out[l] = ev[np.argsort(ev.real)]
        vac = out[0][0]; out = {l: v - vac for l, v in out.items()}; out[0] = out[0][1:]
        return tower_from(out)

    def main():
        for p in sys.argv[1:]:
            d = np.load(p); N = int(d["N"]); h = float(d["h"]); lam = float(d["lam"])
            w, v, ell, pv, H, b = spectrum(N, h, lam, nev=40)
            E = w - w[0]; byL = {l: np.array([E[i] for i in range(1, len(E)) if ell[i] == l]) for l in range(3)}
            Ht = tower_from(byL)
            print(f"\n{os.path.basename(p)}   (f = {d['fkind']})")
            print(f"{'':>16} " + " ".join(f"{n:>8}" for n in NAMES))
            print(f"{'H spectrum':>16} " + " ".join(f"{x.real:8.3f}" for x in Ht))
            caps = sorted(int(k[4:]) for k in d.files if k.startswith("kbar")); h_ = max(caps)
            combos = [((N // 5, 2 * N // 5), ("V", "dA"))] + [(c, ("V", "dA", "C")) for c in itertools.combinations(caps, 3)]
            for c, cd in combos:
                if len(set(c)) < len(c) or min(c) < 1: continue
                t = drec(d, c, cd)
                print(f"{str(c):>16} " + " ".join(f"{x.real:8.3f}" for x in t)
                      + f"   max|Im| {np.max(np.abs(t.imag)):.1e}  max|dev from H| {np.max(np.abs(t.real-Ht.real)[:6]):.3f}")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_scan():
    """Does D_rec have its own conformal point?  Scan lam (via the H-spectrum phi target) at fixed N, h; at each
lam build the PT-consistent transition-matrix D_rec and evaluate the same conformality cost as for H
(eq. 8 of 2505.06342: descendant gaps of phi and T, best-fit scale) on the D_rec tower.
usage: python -B yl_scan.py N h target1,target2,...   (needs a bracket below the EP)

Package change: yl_drec runs as a step of this file (separate process, as in the research script).

[research file: eb_drec/yl_scan.py]
    """
    import os, sys, subprocess, itertools, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_scan.py'))); sys.path.insert(0, HERE)
    _yl_point = globals()['yl_point'](); lam_for_phi = _yl_point.lam_for_phi   # was: from yl_point import lam_for_phi
    _yl_analyze = globals()['yl_analyze'](); tower_from = _yl_analyze.tower_from   # was: from yl_analyze import tower_from
    _yl_ed = globals()['yl_ed'](); spectrum = _yl_ed.spectrum   # was: from yl_ed import spectrum
    PY = sys.executable


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c)


    def lamb(caps, n):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in ("V", "dA", "C")]); r = np.zeros(3); r[0] = 1
        return np.linalg.solve(Gm, r)


    def cost(t):
        """t = [phi, dphi, box, d2phi, dbox, T, ...] (T=3 calibrated): fit scale a to descendant gaps + T."""
        d = np.array([t[1] - t[0], t[2] - t[0], t[3] - t[0], t[4] - t[0], t[5]]); tg = np.array([1, 2, 2, 3, 3.])
        a = d @ tg / (d @ d); return float(np.sum((a * d - tg) ** 2)), a * t[0]


    def drec_towers(path, N):
        d = np.load(path); L = d["L"]; Gc = d["gram"]; caps = sorted(int(k[4:]) for k in d.files if k.startswith("kbar"))
        res = {}
        for c in itertools.combinations(caps, 3):
            la = lamb(c, N); D = sum(l * d[f"kbar{x}"] for x, l in zip(c, la)); out = {}
            for l in range(3):
                ii = np.nonzero(L == l)[0]; ev = np.linalg.eigvals(np.linalg.solve(Gc[np.ix_(ii, ii)], D[np.ix_(ii, ii)]))
                out[l] = ev[np.argsort(ev.real)]
            vac = out[0][0]; out = {l: x - vac for l, x in out.items()}; out[0] = out[0][1:]
            t = tower_from(out)
            if np.max(np.abs(t.imag[:6])) < 1e-3:
                res[c] = t.real
        return res

    def main():
        N, h = int(sys.argv[1]), float(sys.argv[2])
        if sys.argv[3].startswith("lam:"):                          # explicit lam list, no bisection
            lams = [float(x) for x in sys.argv[3][4:].split(",")]; targets = [None] * len(lams)
        else:
            targets = [float(x) for x in sys.argv[3].split(",")]; lams = [None] * len(targets)
        lo, hi = (9.0, 9.53) if N == 10 else ((9.6, 9.80) if N == 8 else (9.0, 9.40))
        print(f"N={N} h={h}: lam | H: phi cost_H | D_rec (median over real triples): phi, dphi-phi, box-phi, d2phi-phi, dbox-phi, cost_D, phi_fit | #triples")
        for tg, lam in zip(targets, lams):
            if lam is None:
                lam, ep, t = lam_for_phi(N, h, tg, lo, hi, tol=2e-5)
            tag = f"{lam:.4f}"; path = os.path.join(HERE, "data", f"yl_kbar_N{N}_h{h:g}_lam{tag}_pt_cut1e-4_tail1e-10.npz")
            if not os.path.exists(path):
                env = dict(os.environ, YL_TAIL="1e-10", YL_CUT="1e-4", OPENBLAS_NUM_THREADS="2")
                subprocess.run([PY, "-B", os.path.join(fuzzy.ROOT, "yang_lee.py"), "yl_drec", str(N), str(h), f"{lam:.6f}", "pt"],   # was: [PY, "-B", os.path.join(HERE, "yl_drec.py"), str(N), ...]
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            w, v, ell, pv, H, b = spectrum(N, h, lam, nev=40); E = w - w[0]
            if np.max(np.abs(w[:6].imag)) > 1e-6:
                print(f"  {lam:.5f} | PT broken (beyond EP)", flush=True); continue
            Ht = tower_from({l: np.array([E[i] for i in range(1, len(E)) if ell[i] == l]) for l in range(3)}).real
            cH, _ = cost(Ht)
            tw = drec_towers(path, N)
            if not tw:
                print(f"  {lam:.5f} | {Ht[0]:.3f} {cH:.3f} | no real triples"); continue
            T = np.array(list(tw.values())); med = np.median(T, 0)
            cD = [cost(x) for x in T]; cDm = np.median([c[0] for c in cD]); pf = np.median([c[1] for c in cD])
            print(f"  {lam:.5f} | {Ht[0]:.3f} {cH:.3f} | {med[0]:.3f} {med[1]-med[0]:.3f} {med[2]-med[0]:.3f} {med[3]-med[0]:.3f} "
                  f"{med[4]-med[0]:.3f} {cDm:.3f} {pf:.3f} | {len(tw)}", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_ope():
    """Yang-Lee OPE coefficient C_phiphiphi from the ground state alone (transition-matrix D_rec), vs the H eigenstates.

    C = (<phi|M|phi> - <0|M|0>) / <0|M|phi>,   M = n^z_00 or n^x_00   (2505.06369 eq. 5.24, there with H states),
with the bilinear form u^T v and c-normalised states (u^T u = 1).  D_rec states: generalised eigenvectors of
(Gram, D_rec) in the L=0 block of the c-orthonormal operator basis, scheme C, for every cap triple whose tower is real
(as in yl_scan.py); median over triples.  H states: right eigenvectors (H complex symmetric).  The overall sign is a
convention; |C| and arg C are reported.  Literature (H, N -> inf, 2505.06369 Table 11): |C| = 1.9696(31) (Z), 1.969(5) (X).
usage: YL_CUT=1e-4 YL_TAIL=1e-10 python -B yl_ope.py N lam1,lam2,...   -> data/yl_ope_N{N}.json (appends)

[research file: eb_drec/yl_ope.py]
    """
    import os, sys, json, itertools, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_ope.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    os.environ.setdefault("YL_CUT", "1e-4"); os.environ.setdefault("YL_TAIL", "1e-10")
    Y = globals()['yl_drec']()   # was: import yl_drec as Y
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _yl_scan = globals()['yl_scan'](); lamb = _yl_scan.lamb   # was: from yl_scan import lamb
    _yl_analyze = globals()['yl_analyze'](); tower_from = _yl_analyze.tower_from   # was: from yl_analyze import tower_from
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast


    def ratio(v0, vp, M):
        v0 = v0 / np.sqrt(v0 @ v0); vp = vp / np.sqrt(vp @ vp)
        return complex((vp @ (M @ vp) - v0 @ (M @ v0)) / (v0 @ (M @ vp)))


    def main():
        N = int(sys.argv[1]); lams = [float(x) for x in sys.argv[2].split(",")]; h = 16.0
        path = os.path.join(HERE, "data", f"yl_ope_N{N}.json")
        res = json.load(open(path)) if os.path.exists(path) else {}
        for lam in lams:
            P = Y.pipeline(N, h, lam, "pt", "1xzy"); b0, V, L, Gc, kb, caps = P["b0"], P["V"], P["L"], P["gram"], P["kb"], P["caps"]
            Ms = {a: build_density_mode_fast(b0, b0, 0, 0, G.CH[a]) for a in ("z", "x")}
            # H: L labels of the right eigenvectors, vacuum = lowest, phi = lowest excited L=0
            w, v = P["w"], P["v"]; s = (N - 1) / 2; b1 = FastBasis(s, N, N * (N - 1) // 2 + 1); Jp = build_jplus_fast(b0, b1)
            jj = np.real(np.einsum("ij,ij->j", (Jp @ v).conj(), Jp @ v) / np.einsum("ij,ij->j", v.conj(), v))
            ell = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(jj, 0))) / 2).astype(int)
            l0 = [i for i in np.argsort(w.real) if ell[i] == 0]
            CH = {a: ratio(v[:, l0[0]], v[:, l0[1]], M) for a, M in Ms.items()}
            # D_rec, every triple (scheme C) with a real tower
            ii = np.nonzero(L == 0)[0]; V0 = V[:, ii]
            Mb = {a: V0.T @ (M @ V0) for a, M in Ms.items()}
            rows = []
            for c in itertools.combinations(caps, 3):
                la = lamb(c, N); D = sum(l * kb[x] for x, l in zip(c, la)); out = {}
                for l in range(3):
                    jj_ = np.nonzero(L == l)[0]; ev = np.linalg.eigvals(np.linalg.solve(Gc[np.ix_(jj_, jj_)], D[np.ix_(jj_, jj_)]))
                    out[l] = ev[np.argsort(ev.real)]
                vac = out[0][0]; t = tower_from({l: (x - vac)[1:] if l == 0 else x - vac for l, x in out.items()})
                if np.max(np.abs(t.imag[:6])) >= 1e-3: continue
                ev, X = np.linalg.eig(np.linalg.solve(Gc[np.ix_(ii, ii)], D[np.ix_(ii, ii)])); o = np.argsort(ev.real)
                x0, xp = X[:, o[0]], X[:, o[1]]
                # c-normalise in the basis metric (Gc ~ 1): use full-space bilinear norms via the basis
                n0 = np.sqrt(x0 @ (Gc[np.ix_(ii, ii)] @ x0)); npp = np.sqrt(xp @ (Gc[np.ix_(ii, ii)] @ xp)); x0, xp = x0 / n0, xp / npp
                r = {a: complex((xp @ (Mb[a] @ xp) - x0 @ (Mb[a] @ x0)) / (x0 @ (Mb[a] @ xp))) for a in Mb}
                rows.append(dict(caps=list(c), phi=float(t[0].real), dphi=float((t[1] - t[0]).real), Cz=[r["z"].real, r["z"].imag], Cx=[r["x"].real, r["x"].imag]))
            med = lambda key: float(np.median([abs(complex(*q[key])) for q in rows])) if rows else None
            res[f"{lam:.5f}"] = dict(lam=lam, H={a: [CH[a].real, CH[a].imag] for a in CH}, H_absz=abs(CH["z"]), H_absx=abs(CH["x"]),
                                     drec_absz=med("Cz"), drec_absx=med("Cx"), ntriples=len(rows), triples=rows)
            print(f"N={N} lam={lam:.5f}: H |C| z {abs(CH['z']):.4f} (arg {np.angle(CH['z'], deg=True):.1f}) x {abs(CH['x']):.4f}"
                  f" | D_rec median |C| z {med('Cz')} x {med('Cx')} over {len(rows)} triples", flush=True)
            json.dump(res, open(path, "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def yl_ope_analyze():
    """|C_phiphiphi| at the own conformal point of each operator (data/yl_ownpoints.json: lD for D_rec, lH for H).
Linear interpolation in lam between the two bracketing scanned couplings (extrapolation from the two nearest if
outside, marked with a dagger as in the note).  D_rec: each cap triple present at both couplings is interpolated
separately, then the median is taken.   usage: python -B yl_ope_analyze.py   -> data/yl_ope_ownpoints.json

[research file: eb_drec/yl_ope_analyze.py]
    """
    import os, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_ope_analyze.py'))); DATA = os.path.join(HERE, "data")

    def main():
        own = json.load(open(os.path.join(DATA, "yl_ownpoints.json")))
        LIT = {"z": 1.9696, "x": 1.969}


        def bracket(lams, x):
            lams = sorted(lams)
            for a, b in zip(lams[:-1], lams[1:]):
                if a <= x <= b: return a, b, False
            return (lams[0], lams[1], True) if x < lams[0] else (lams[-2], lams[-1], True)


        def interp(xa, xb, ya, yb, x):
            return ya + (yb - ya) * (x - xa) / (xb - xa)


        out = {}
        for N in (8, 10, 12):
            p = os.path.join(DATA, f"yl_ope_N{N}.json")
            if not os.path.exists(p): continue
            d = json.load(open(p)); pts = {v["lam"]: v for v in d.values()}; lams = sorted(pts)
            if len(lams) < 2: continue
            row = {"N": N}
            a, b, ex = bracket(lams, own[str(N)]["lH"])
            for q in ("z", "x"):
                row[f"H_{q}"] = interp(a, b, pts[a][f"H_abs{q}"], pts[b][f"H_abs{q}"], own[str(N)]["lH"])
            row["H_extrap"] = ex
            a, b, ex = bracket(lams, own[str(N)]["lD"])
            ta = {tuple(r["caps"]): r for r in pts[a]["triples"]}; tb = {tuple(r["caps"]): r for r in pts[b]["triples"]}
            common = sorted(set(ta) & set(tb))
            for q in ("z", "x"):
                key = "C" + q
                vals = [interp(a, b, abs(complex(*ta[c][key])), abs(complex(*tb[c][key])), own[str(N)]["lD"]) for c in common]
                row[f"D_{q}"] = float(np.median(vals)) if vals else None
                row[f"D_{q}_spread"] = float(np.std(vals)) if vals else None
            row["D_extrap"] = ex; row["D_ntriples"] = len(common); row["lD"] = own[str(N)]["lD"]; row["lH"] = own[str(N)]["lH"]
            out[N] = row
            print(f"N={N}: H (lam {row['lH']:.4f}{'+' if row['H_extrap'] else ''}) |C| z {row['H_z']:.4f} x {row['H_x']:.4f}   "
                  f"D_rec (lam {row['lD']:.4f}{'+' if row['D_extrap'] else ''}, {len(common)} triples) |C| z {row['D_z']:.4f}"
                  f" +- {row['D_z_spread']:.4f}  x {row['D_x']:.4f} +- {row['D_x_spread']:.4f}")
        print(f"literature (H, N->inf, 2505.06369): z {LIT['z']}, x {LIT['x']}")
        json.dump(out, open(os.path.join(DATA, "yl_ope_ownpoints.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_basis_check():
    """Is the Yang-Lee descendant compression a basis effect?
(1) weight of the exact H eigenstates (phi, dphi, box, d2phi, dbox, T) in the operator-basis span;
(2) D_rec towers (PT-consistent log, tail 1e-10, int-kappa scheme) in: operator basis (l<=2), enlarged
    operator basis (l<=3), the exact low H eigenstates (L<=2), and their union.
usage: python -B yl_basis_check.py N h lam

[research file: eb_drec/yl_basis_check.py]
    """
    import os, sys, itertools, numpy as np, scipy.sparse.linalg as spla
    os.environ.setdefault("YL_TAIL", "1e-10")
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_basis_check.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    Y = globals()['yl_drec']()   # was: import yl_drec as Y
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _yl_ed = globals()['yl_ed'](); build = _yl_ed.build   # was: from yl_ed import build
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    _yl_analyze = globals()['yl_analyze'](); tower_from = _yl_analyze.tower_from   # was: from yl_analyze import tower_from
    NAMES = ["phi", "dphi", "box", "d2phi", "dbox", "T"]


    def op_raw(b0, R, secs, l2max, ch2="1xzy"):
        CH = G.CH; raw = [(R, 0)]
        for L in range(3):
            for a in CH: raw.append((build_density_mode_fast(b0, b0, L, 0, CH[a]) @ R, L))
        chans = [(a, l) for l in range(l2max + 1) for a in CH if a in ch2 and not (a == "1" and l == 0)]
        for i, (a, l1) in enumerate(chans):
            for (bb, l2) in chans[i:]:
                for L in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    x = np.zeros_like(R)
                    for m in range(-min(l1, l2), min(l1, l2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) > 1e-14:
                            x += cg * (build_density_mode_fast(secs[-m], b0, l1, m, CH[a]) @
                                       (build_density_mode_fast(b0, secs[-m], l2, -m, CH[bb]) @ R))
                    raw.append((x, L))
        return raw


    def ortho(raw, cut):
        Vs, Ls = [], []
        for L in range(3):
            X = np.array([x for x, l in raw if l == L and np.linalg.norm(x) > 1e-9]).T
            Yv, _ = Y.c_orthonormal(X, cut); Vs.append(Yv); Ls += [L] * Yv.shape[1]
        return np.hstack(Vs), np.array(Ls)


    def kbars(N, V, Lv, Kb, secs, caps):
        n = V.shape[1]; tot = {c: np.zeros((n, n), complex) for c in caps}; vec = {0: (np.arange(n), V)}
        for m in (1, 2):
            ixp, Vp = vec[m - 1]; keep = np.nonzero(Lv[ixp] >= m)[0]; Ls_ = Lv[ixp[keep]]
            vec[m] = (ixp[keep], (build_jplus_fast(secs[m - 1], secs[m]) @ Vp[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (m - 1) * m)[None, :])
            ixm, Vm = vec[-(m - 1)] if m > 1 else vec[0]; keep = np.nonzero(Lv[ixm] >= m)[0]; Ls_ = Lv[ixm[keep]]
            vec[-m] = (ixm[keep], (build_jplus_fast(secs[-m], secs[-(m - 1)]).T @ Vm[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (m - 1) * m)[None, :])
        for m, (ix, Vm) in vec.items():
            for c in caps:
                tot[c][np.ix_(ix, ix)] += Y.gram(Vm, G.block_index(secs[m].states, N, c, G.a_keys(c)), Kb[c], None)
        same = Lv[:, None] == Lv[None, :]
        return {c: (lambda k: (k + k.T) / 2)(tot[c] * same / (2 * Lv[:, None] + 1)) for c in caps}, V.T @ V


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c)


    def towers(kb, Gc, Lv, N, caps):
        out = []
        for c in itertools.combinations(caps, 3):
            Gm = np.array([[geo(l, N)[k] for l in c] for k in ("V", "dA", "C")]); r = np.zeros(3); r[0] = 1
            la = np.linalg.solve(Gm, r); D = sum(l * kb[x] for x, l in zip(c, la)); ev = {}
            for l in range(3):
                ii = np.nonzero(Lv == l)[0]; e = np.linalg.eigvals(np.linalg.solve(Gc[np.ix_(ii, ii)], D[np.ix_(ii, ii)]))
                ev[l] = e[np.argsort(e.real)]
            vac = ev[0][0]; ev = {l: x - vac for l, x in ev.items()}; ev[0] = ev[0][1:]
            t = tower_from(ev)[:6]
            if np.max(np.abs(t.imag)) < 1e-3:
                out.append(t.real)
        return np.array(out)


    def main():
        N, h, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
        s = (N - 1) / 2; M0 = N * (N - 1) // 2
        H, b0 = build(N, h, lam)
        w, v = spla.eigs(H, k=60, which="SR", tol=1e-12) if b0.dim > 4000 else np.linalg.eig(H.toarray())
        o = np.argsort(w.real); w, v = w[o][:60], v[:, o][:, :60]
        R = v[:, 0] / np.sqrt(v[:, 0] @ v[:, 0])
        secs = {0: b0}
        for m in (1, 2, 3): secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        Jp = build_jplus_fast(b0, secs[1])
        jj = np.real(np.einsum("ij,ij->j", (Jp @ v).conj(), Jp @ v) / np.einsum("ij,ij->j", v.conj(), v))
        ell = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(jj, 0))) / 2).astype(int)
        E = w - w[0]
        Ht = tower_from({l: np.array([E[i] for i in range(1, len(E)) if ell[i] == l]) for l in range(3)}).real[:6]
        # indices of the named H states
        idxL = {l: [i for i in range(1, len(E)) if ell[i] == l] for l in range(3)}
        named = {"phi": idxL[0][0], "box": idxL[0][1], "dphi": idxL[1][0], "dbox": idxL[1][1], "d2phi": idxL[2][0], "T": idxL[2][1]}
        caps = list(range(1, N // 2 + 1)); Kb = {}
        for c in caps:
            Kb[c] = Y.cap_K(R, G.block_index(b0.states, N, c, G.a_keys(c)), "pt")[0]
        raw2 = op_raw(b0, R, secs, 2); raw3 = op_raw(b0, R, secs, 3)
        rawE = [(v[:, i], int(ell[i])) for i in range(len(E)) if ell[i] <= 2 and abs(w[i].imag) < 1e-6]
        print(f"N={N} lam={lam}: H tower " + " ".join(f"{x:.3f}" for x in Ht))
        Vop, Lop = ortho(raw2, 1e-4)
        print("  weight of exact H states in the operator-basis span (Hermitian projection):")
        for nm, i in named.items():
            Q, _ = np.linalg.qr(Vop[:, Lop == ell[i]]); x = v[:, i]
            print(f"     {nm:6s} L={ell[i]}  {np.linalg.norm(Q.conj().T @ x)**2 / np.linalg.norm(x)**2:.4f}")
        for name, raw, cut in (("operator l<=2", raw2, 1e-4), ("operator l<=3", raw3, 1e-6),
                               ("exact H eigenstates", rawE, 1e-6), ("union", raw2 + rawE, 1e-6)):
            V, Lv = ortho(raw, cut); kb, Gc = kbars(N, V, Lv, Kb, secs, caps)
            T = towers(kb, Gc, Lv, N, caps)
            med = np.median(T, 0)
            gaps = med[1:5] - med[0]
            print(f"  {name:20s} basis {V.shape[1]:3d} ({len(T)} real triples): tower " + " ".join(f"{x:.3f}" for x in med)
                  + f" | dphi-phi {gaps[0]:.3f} box-phi {gaps[1]:.3f} d2phi-phi {gaps[2]:.3f} dbox-phi {gaps[3]:.3f}", flush=True)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def yl_basis_cutcheck():
    """Audit 2026-11-30: yl_basis_check.py with the j_max and Takagi-cutoff settings varied separately (2 x 2).
Is the Yang-Lee descendant compression a basis effect?
(1) weight of the exact H eigenstates (phi, dphi, box, d2phi, dbox, T) in the operator-basis span;
(2) D_rec towers (PT-consistent log, tail 1e-10, int-kappa scheme) in: operator basis (l<=2), enlarged
    operator basis (l<=3), the exact low H eigenstates (L<=2), and their union.
usage: python -B yl_basis_check.py N h lam

[research file: eb_drec/yl_basis_cutcheck.py]
    """
    import os, sys, itertools, numpy as np, scipy.sparse.linalg as spla
    os.environ.setdefault("YL_TAIL", "1e-10")
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_basis_cutcheck.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    Y = globals()['yl_drec']()   # was: import yl_drec as Y
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _yl_ed = globals()['yl_ed'](); build = _yl_ed.build   # was: from yl_ed import build
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    _yl_analyze = globals()['yl_analyze'](); tower_from = _yl_analyze.tower_from   # was: from yl_analyze import tower_from
    NAMES = ["phi", "dphi", "box", "d2phi", "dbox", "T"]


    def op_raw(b0, R, secs, l2max, ch2="1xzy"):
        CH = G.CH; raw = [(R, 0)]
        for L in range(3):
            for a in CH: raw.append((build_density_mode_fast(b0, b0, L, 0, CH[a]) @ R, L))
        chans = [(a, l) for l in range(l2max + 1) for a in CH if a in ch2 and not (a == "1" and l == 0)]
        for i, (a, l1) in enumerate(chans):
            for (bb, l2) in chans[i:]:
                for L in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    x = np.zeros_like(R)
                    for m in range(-min(l1, l2), min(l1, l2) + 1):
                        cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                        if abs(cg) > 1e-14:
                            x += cg * (build_density_mode_fast(secs[-m], b0, l1, m, CH[a]) @
                                       (build_density_mode_fast(b0, secs[-m], l2, -m, CH[bb]) @ R))
                    raw.append((x, L))
        return raw


    def ortho(raw, cut):
        Vs, Ls = [], []
        for L in range(3):
            X = np.array([x for x, l in raw if l == L and np.linalg.norm(x) > 1e-9]).T
            Yv, _ = Y.c_orthonormal(X, cut); Vs.append(Yv); Ls += [L] * Yv.shape[1]
        return np.hstack(Vs), np.array(Ls)


    def kbars(N, V, Lv, Kb, secs, caps):
        n = V.shape[1]; tot = {c: np.zeros((n, n), complex) for c in caps}; vec = {0: (np.arange(n), V)}
        for m in (1, 2):
            ixp, Vp = vec[m - 1]; keep = np.nonzero(Lv[ixp] >= m)[0]; Ls_ = Lv[ixp[keep]]
            vec[m] = (ixp[keep], (build_jplus_fast(secs[m - 1], secs[m]) @ Vp[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (m - 1) * m)[None, :])
            ixm, Vm = vec[-(m - 1)] if m > 1 else vec[0]; keep = np.nonzero(Lv[ixm] >= m)[0]; Ls_ = Lv[ixm[keep]]
            vec[-m] = (ixm[keep], (build_jplus_fast(secs[-m], secs[-(m - 1)]).T @ Vm[:, keep]) / np.sqrt(Ls_ * (Ls_ + 1) - (m - 1) * m)[None, :])
        for m, (ix, Vm) in vec.items():
            for c in caps:
                tot[c][np.ix_(ix, ix)] += Y.gram(Vm, G.block_index(secs[m].states, N, c, G.a_keys(c)), Kb[c], None)
        same = Lv[:, None] == Lv[None, :]
        return {c: (lambda k: (k + k.T) / 2)(tot[c] * same / (2 * Lv[:, None] + 1)) for c in caps}, V.T @ V


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c)


    def towers(kb, Gc, Lv, N, caps):
        out = []
        for c in itertools.combinations(caps, 3):
            Gm = np.array([[geo(l, N)[k] for l in c] for k in ("V", "dA", "C")]); r = np.zeros(3); r[0] = 1
            la = np.linalg.solve(Gm, r); D = sum(l * kb[x] for x, l in zip(c, la)); ev = {}
            for l in range(3):
                ii = np.nonzero(Lv == l)[0]; e = np.linalg.eigvals(np.linalg.solve(Gc[np.ix_(ii, ii)], D[np.ix_(ii, ii)]))
                ev[l] = e[np.argsort(e.real)]
            vac = ev[0][0]; ev = {l: x - vac for l, x in ev.items()}; ev[0] = ev[0][1:]
            t = tower_from(ev)[:6]
            if np.max(np.abs(t.imag)) < 1e-3:
                out.append(t.real)
        return np.array(out)


    def main():
        N, h, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
        s = (N - 1) / 2; M0 = N * (N - 1) // 2
        H, b0 = build(N, h, lam)
        w, v = spla.eigs(H, k=60, which="SR", tol=1e-12) if b0.dim > 4000 else np.linalg.eig(H.toarray())
        o = np.argsort(w.real); w, v = w[o][:60], v[:, o][:, :60]
        R = v[:, 0] / np.sqrt(v[:, 0] @ v[:, 0])
        secs = {0: b0}
        for m in (1, 2, 3): secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        Jp = build_jplus_fast(b0, secs[1])
        jj = np.real(np.einsum("ij,ij->j", (Jp @ v).conj(), Jp @ v) / np.einsum("ij,ij->j", v.conj(), v))
        ell = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(jj, 0))) / 2).astype(int)
        E = w - w[0]
        Ht = tower_from({l: np.array([E[i] for i in range(1, len(E)) if ell[i] == l]) for l in range(3)}).real[:6]
        # indices of the named H states
        idxL = {l: [i for i in range(1, len(E)) if ell[i] == l] for l in range(3)}
        named = {"phi": idxL[0][0], "box": idxL[0][1], "dphi": idxL[1][0], "dbox": idxL[1][1], "d2phi": idxL[2][0], "T": idxL[2][1]}
        caps = list(range(1, N // 2 + 1)); Kb = {}
        for c in caps:
            Kb[c] = Y.cap_K(R, G.block_index(b0.states, N, c, G.a_keys(c)), "pt")[0]
        raw2 = op_raw(b0, R, secs, 2); raw3 = op_raw(b0, R, secs, 3)
        rawE = [(v[:, i], int(ell[i])) for i in range(len(E)) if ell[i] <= 2 and abs(w[i].imag) < 1e-6]
        print(f"N={N} lam={lam}: H tower " + " ".join(f"{x:.3f}" for x in Ht))
        Vop, Lop = ortho(raw2, 1e-4)
        print("  weight of exact H states in the operator-basis span (Hermitian projection):")
        for nm, i in named.items():
            Q, _ = np.linalg.qr(Vop[:, Lop == ell[i]]); x = v[:, i]
            print(f"     {nm:6s} L={ell[i]}  {np.linalg.norm(Q.conj().T @ x)**2 / np.linalg.norm(x)**2:.4f}")
        for name, raw, cut in (("operator l<=2 cut1e-4", raw2, 1e-4), ("operator l<=2 cut1e-6", raw2, 1e-6),
                               ("operator l<=3 cut1e-4", raw3, 1e-4), ("operator l<=3 cut1e-6", raw3, 1e-6)):
            V, Lv = ortho(raw, cut); kb, Gc = kbars(N, V, Lv, Kb, secs, caps)
            T = towers(kb, Gc, Lv, N, caps)
            med = np.median(T, 0)
            gaps = med[1:5] - med[0]
            print(f"  {name:20s} basis {V.shape[1]:3d} ({len(T)} real triples): tower " + " ".join(f"{x:.3f}" for x in med)
                  + f" | dphi-phi {gaps[0]:.3f} box-phi {gaps[1]:.3f} d2phi-phi {gaps[2]:.3f} dbox-phi {gaps[3]:.3f}", flush=True)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def yl_rho_diag():
    """Where do the non-positive eigenvalues of the YL transition matrix rho_A = Tr_B R R^T sit?
usage: python -B yl_rho_diag.py N h lam

[research file: eb_drec/yl_rho_diag.py]
    """
    import os, sys, numpy as np, scipy.sparse.linalg as spla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_rho_diag.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _yl_ed = globals()['yl_ed'](); build = _yl_ed.build   # was: from yl_ed import build

    def main():
        N, h, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
        H, b0 = build(N, h, lam)
        w, v = spla.eigs(H, k=6, which="SR", tol=1e-13) if b0.dim > 4000 else np.linalg.eig(H.toarray())
        o = np.argsort(w.real); R = v[:, o[0]]; R = R / np.sqrt(R @ R)
        print(f"N={N}: E0={w[o[0]]:.6f}; |R|^2 (Hermitian norm, with R^T R = 1) = {np.vdot(R, R).real:.3f}")
        bins = [1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 0]
        for c in range(1, N // 2 + 1):
            bi = G.block_index(b0.states, N, c, G.a_keys(c)); ev = []
            for k, (idx, ia, ib, dA, dB) in bi.items():
                P = np.zeros((dA, dB), complex); P[ia, ib] = R[idx]; ev.append(np.linalg.eigvals(P @ P.T))
            ev = np.concatenate(ev); ev = ev / ev.sum()
            mag = np.abs(ev); bad = (ev.real < 0) | (np.abs(np.angle(ev)) > 0.05)
            row = []
            for hi, lo in zip(bins[:-1], bins[1:]):
                sel = (mag <= hi) & (mag > lo); row.append(f"{int(sel.sum())}/{int((sel & bad).sum())}")
            big = ev[np.argsort(-mag)][:4]
            print(f"  cap {c}: #eig (all/bad) per |lam| decade [1,1e-2,..,1e-12,0]: {' '.join(row)}  | top: "
                  + " ".join(f"{x.real:.3f}{x.imag:+.3f}i" for x in big)
                  + f" | largest bad |lam| = {mag[bad].max() if bad.any() else 0:.1e}")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl_n14():
    """Memory-lean 3d Yang-Lee driver for N = 14 (and its gate at N = 10, 12).  Same estimators as yl_drec.py,
yl_scan.py, yl_ope.py and yl_basis_cutcheck.py, in a different storage layout:

  H      H0 (real symmetric) as CSR row blocks built chunk by chunk, plus i lam Sz as a diagonal, in a
         LinearOperator (complex vectors are applied as two real matvecs).  H0 is built once for all lam.
  eigs   k = 30, ncv = 72, which = SR, tol 1e-12, v0 = previous ground state.
  trial  the raw trial vectors (R, n^a_{L0} R, CG-coupled two-body, j <= jmax) are generated one L block at a
         time; only their Gram matrices are kept: bilinear X^T X, Hermitian X^H X, rotation-averaged cap forms
         sum_M X_M^T K_c X_M / (2L+1), the OPE probes X^T n^{z,x}_00 X and overlaps X^H v with the H states.
         The Takagi c-orthonormalisation (yl_drec.c_orthonormal) acts on these small matrices, so j_max and the
         cutoff can be varied afterwards, and the cap forms are accumulated in b-chunks (no dA x dB x n copy).
usage:
  python -B yl_n14.py run N lam1,lam2,... [jmax] [tails]  -> data/yl14/raw_N{N}_lam{lam:.5f}_j{jmax}.npz
  python -B yl_n14.py hlev N lam1,...                    -> H levels only (data/yl14/hlev_N{N}.json)
  python -B yl_n14.py auto N lam_a lam_b                 -> N = 14 protocol: EP and lam_H from H, D_rec scan,
                                                             j_max = 3 + tail check at D_rec's conformal point
  python -B yl_n14.py report file.npz [...]              -> tables (yl14_analyze)

[research file: eb_drec/yl_n14.py]
    """
    import os, sys, json, time, itertools, resource
    os.environ.setdefault("YL_TAIL", "1e-10"); os.environ.setdefault("YL_CUT", "1e-4")
    import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl_n14.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    Y = globals()['yl_drec']()   # was: import yl_drec as Y
    _yl_ed = globals()['yl_ed'](); VL, sz_diag = _yl_ed.VL, _yl_ed.sz_diag   # was: from yl_ed import VL, sz_diag
    _yl_analyze = globals()['yl_analyze'](); tower_from = _yl_analyze.tower_from   # was: from yl_analyze import tower_from
    _yl_scan = globals()['yl_scan'](); cost, lamb = _yl_scan.cost, _yl_scan.lamb   # was: from yl_scan import cost, lamb
    _fs_fockfast = fuzzy; FastBasis, apply_ladder_vec = _fs_fockfast.FastBasis, _fs_fockfast.apply_ladder_vec   # was: from fs.fockfast import FastBasis, apply_ladder_vec
    _fs_opsfast = fuzzy; _momentum_quartets, build_density_mode_fast, build_jplus_fast, UP, DN = _fs_opsfast._momentum_quartets, _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast, _fs_opsfast.UP, _fs_opsfast.DN   # was: from fs.opsfast import _momentum_quartets, build_density_mode_fast, build_jplus_fast, UP, DN
    _fs_pseudo = fuzzy; haldane_V = _fs_pseudo.haldane_V   # was: from fs.pseudo import haldane_V
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    H_FIELD = 16.0; KEV, NCV = 30, 72
    OUT = os.path.join(HERE, "data", "yl14"); os.makedirs(OUT, exist_ok=True)
    CHAN = "1xzy"


    def log(*a):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
        print(time.strftime("%H:%M:%S"), f"[peak {rss:.2f} GB]", *a, flush=True)


    # ----------------------------------------------------------------------------------------------- H
    def build_h0_blocks(b, h, chunk=60000):
        """Row blocks H0[c0:c1, :] (CSR, float64).  Built as columns (same code as build_hamiltonian_fast) and
        transposed, which is exact because H0 is symmetric."""
        quartets = _momentum_quartets(b.norb, haldane_V(b.s, VL)); blocks = []
        for c0 in range(0, b.dim, chunk):
            c1 = min(c0 + chunk, b.dim); st = b.states[c0:c1]; col = np.arange(c1 - c0, dtype=np.int32)
            R_, C_, V_ = [], [], []
            def add(ops, coef):
                new, sgn, alive = apply_ladder_vec(st, ops)
                if not alive.any(): return
                idx, found = b.lookup(new, alive)
                if not found.any(): return
                R_.append(idx[found].astype(np.int32)); C_.append(col[found]); V_.append((coef * sgn[found]).astype(np.float64))
            for (a1, a2, a3, a4, v) in quartets:
                add([("d", FastBasis.mode(a1, UP)), ("d", FastBasis.mode(a2, DN)), ("c", FastBasis.mode(a3, DN)),
                     ("c", FastBasis.mode(a4, UP))], 2.0 * v)
            for a in range(b.norb):
                for (kd, ka) in ((FastBasis.mode(a, UP), FastBasis.mode(a, DN)), (FastBasis.mode(a, DN), FastBasis.mode(a, UP))):
                    add([("d", kd), ("c", ka)], -h)
            r = np.concatenate(R_); c = np.concatenate(C_); v = np.concatenate(V_); del R_, C_, V_
            B = sp.coo_matrix((v, (c, r)), shape=(c1 - c0, b.dim)).tocsr(); B.sum_duplicates(); del r, c, v
            blocks.append((c0, c1, B))
        return blocks


    def h_operator(blocks, d, lam, dim):
        def mv(x):
            x = np.asarray(x).reshape(-1); xr = np.ascontiguousarray(x.real); xi = np.ascontiguousarray(x.imag)
            yr = np.empty(dim); yi = np.empty(dim)
            for (r0, r1, B) in blocks:
                yr[r0:r1] = B @ xr; yi[r0:r1] = B @ xi
            return (yr - lam * d * xi) + 1j * (yi + lam * d * xr)
        return spla.LinearOperator((dim, dim), matvec=mv, dtype=complex)


    def h_solve(ctx, lam, v0=None):
        """Lowest KEV levels (by Re) of H(lam); L labels; returns dict with E, ell, v (sorted)."""
        t = time.time(); op = h_operator(ctx["H0"], ctx["d"], lam, ctx["b0"].dim)
        w, v = spla.eigs(op, k=KEV, which="SR", ncv=NCV, tol=1e-12, v0=v0)
        o = np.argsort(w.real); w, v = w[o], v[:, o]
        jj = np.empty(len(w))
        for j0 in range(0, len(w), 6):
            Jv = ctx["J"][1] @ v[:, j0:j0 + 6]
            jj[j0:j0 + 6] = np.real(np.einsum("ij,ij->j", Jv.conj(), Jv) / np.einsum("ij,ij->j", v[:, j0:j0 + 6].conj(), v[:, j0:j0 + 6]))
        del Jv
        ell = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(jj, 0))) / 2).astype(int)
        E = w - w[0]; broken = bool(np.max(np.abs(w[:6].imag)) > 1e-6)
        out = dict(lam=lam, w=w, E=E, ell=ell, v=v, broken=broken, t=time.time() - t, jjdev=float(np.max(np.abs(jj - ell * (ell + 1)))))
        if not broken:
            idxL = {l: [i for i in range(1, len(E)) if ell[i] == l] for l in range(4)}
            out["named"] = {"phi": idxL[0][0], "box": idxL[0][1], "dphi": idxL[1][0], "dbox": idxL[1][1],
                            "d2phi": idxL[2][0], "T": idxL[2][1]}
            out["Ht"] = tower_from({l: np.array([E[i] for i in idxL[l]]) for l in range(3)})
            out["costH"] = cost(out["Ht"].real)[0]
        keep = [0] + (sorted(set(out["named"].values())) if not broken else [])     # keep only the vectors used later
        out["v"] = np.ascontiguousarray(v[:, keep]); del v
        if not broken:
            out["named"] = {nm: keep.index(i) for nm, i in out["named"].items()}; out["named_full"] = dict(zip(out["named"], [keep[j] for j in out["named"].values()]))
        log(f"  H(lam={lam:.6f}): eigs {out['t']:.0f}s, E0={w[0]:.8f}, PT {'BROKEN' if broken else 'ok'}"
            + ("" if broken else f", tower {np.round(out['Ht'].real[:6], 4)}, cost_H {out['costH']:.4f}")
            + f", |jj-L(L+1)| <= {out['jjdev']:.1e}")
        return out


    def context(N):
        s = (N - 1) / 2; M0 = N * (N - 1) // 2; t = time.time()
        secs = {0: FastBasis(s, N, M0)}
        for m in (1, 2, 3): secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        b0 = secs[0]
        H0 = build_h0_blocks(b0, H_FIELD); nnz = sum(B.nnz for *_, B in H0)
        log(f"N={N}: dim {b0.dim}, H0 nnz {nnz} ({nnz / b0.dim:.1f}/row, {nnz * 12 / 2**30:.2f} GB) in {time.time() - t:.0f}s")
        J = {1: build_jplus_fast(secs[0], secs[1]), 2: build_jplus_fast(secs[1], secs[2]),
             -1: build_jplus_fast(secs[-1], secs[0]).T.tocsr(), -2: build_jplus_fast(secs[-2], secs[-1]).T.tocsr()}
        M = {a: build_density_mode_fast(b0, b0, 0, 0, G.CH[a]) for a in ("z", "x")}
        return dict(N=N, s=s, secs=secs, b0=b0, H0=H0, nnz=nnz, d=sz_diag(b0), J=J, M=M)


    # ------------------------------------------------------------------------------------------- trial
    def raw_L(ctx, R, L, jmax):
        """Raw trial vectors of angular momentum L (same set and summation order as yl_basis_cutcheck.op_raw)."""
        b0, secs, CH = ctx["b0"], ctx["secs"], G.CH
        one = ([R.copy()] if L == 0 else []) + [build_density_mode_fast(b0, b0, L, 0, CH[a]) @ R for a in CH]
        tags = ([0] if L == 0 else []) + [0] * len(CH)
        chans = [(a, l) for l in range(jmax + 1) for a in CH if a in CHAN and not (a == "1" and l == 0)]
        pairs = [(a, l1, bb, l2) for i, (a, l1) in enumerate(chans) for (bb, l2) in chans[i:] if abs(l1 - l2) <= L <= min(l1 + l2, 2)]
        X = np.zeros((b0.dim, len(one) + len(pairs)), complex, order="F")     # columns contiguous
        for k, x in enumerate(one): X[:, k] = x
        del one; off = len(tags)
        for m in range(-jmax, jmax + 1):
            users = [(k, p) for k, p in enumerate(pairs) if abs(m) <= min(p[1], p[3])]
            if not users: continue
            ys = {}
            for k, (a, l1, bb, l2) in users:
                if (bb, l2) not in ys: ys[(bb, l2)] = build_density_mode_fast(b0, secs[-m], l2, -m, CH[bb]) @ R
            for first in sorted({(p[0], p[1]) for _, p in users}):
                op = build_density_mode_fast(secs[-m], b0, first[1], m, CH[first[0]])
                for k, (a, l1, bb, l2) in users:
                    if (a, l1) != first: continue
                    cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                    if abs(cg) > 1e-14: X[:, off + k] += cg * (op @ ys[(bb, l2)])
                del op
            del ys
        tags += [max(p[1], p[3]) for p in pairs]
        return X, np.array(tags)


    def gram_chunked(X, bidx, Kbs, budget=3_000_000):
        """{key: sum over blocks of Vb^T K Vb} for several K dicts at once; Vb[a,b,:] = X[idx] chunked over b."""
        n = X.shape[1]; out = {key: np.zeros((n, n), complex) for key in Kbs}; KFL = -np.log(Y.FLOOR)
        for k, (idx, ia, ib, dA, dB) in bidx.items():
            nb = max(1, budget // (dA * n)); order = np.argsort(ib, kind="stable"); ibs = ib[order]
            for b0_ in range(0, dB, nb):
                b1_ = min(b0_ + nb, dB); s0, s1 = np.searchsorted(ibs, [b0_, b1_]); sel = order[s0:s1]
                Vb = np.zeros((dA, b1_ - b0_, n), complex); Vb[ia[sel], ib[sel] - b0_] = X[idx[sel]]
                V2 = Vb.reshape(dA, -1)
                for key, Kb in Kbs.items():
                    KV = (Kb[k] @ V2) if k in Kb else KFL * V2
                    out[key] += V2.reshape(-1, n).T @ KV.reshape(-1, n)
                del Vb, V2
        return out


    def cap_forms(ctx, holder, L, Kall):
        """Rotation-averaged cap forms of the raw block holder['X'] (angular momentum L).  Kall: {(tail, cap): K blocks}.
        For L >= 1 the M = 0 block is spilled to a disk memmap after its own pass, so only one rotated copy is in RAM."""
        N, secs, J = ctx["N"], ctx["secs"], ctx["J"]; caps = sorted({c for _, c in Kall}); tails = sorted({t for t, _ in Kall})
        X = holder.pop("X"); n = X.shape[1]; tot = {key: np.zeros((n, n), complex) for key in Kall}

        def acc(Xm, m):
            for c in caps:
                bi = G.block_index(secs[m].states, N, c, G.a_keys(c))
                g = gram_chunked(Xm, bi, {t: Kall[(t, c)] for t in tails})
                for t in tails: tot[(t, c)] += g[t]
        acc(X, 0)
        if L == 0:
            return {key: v for key, v in tot.items()}
        tmp = os.path.join(OUT, f"_spill_N{N}_L{L}_{os.getpid()}.npy"); np.save(tmp, X); del X
        X = np.load(tmp, mmap_mode="r")
        for sgn in (1, -1):
            for m in range(1, L + 1):
                cur = np.empty((secs[sgn * m].dim, n), complex)
                for j0 in range(0, n, 8):
                    y = X[:, j0:j0 + 8]
                    for mm in range(1, m + 1):
                        y = (J[sgn * mm] @ y) / np.sqrt(L * (L + 1) - (mm - 1) * mm)
                    cur[:, j0:j0 + 8] = y
                acc(cur, sgn * m); del cur
        del X; os.remove(tmp)
        return {key: v / (2 * L + 1) for key, v in tot.items()}


    def drec_raw(ctx, hs, jmax=2, tails=(1e-10,)):
        """All raw-space data at one lam (needs an unbroken h_solve result)."""
        N, b0 = ctx["N"], ctx["b0"]; t0 = time.time(); caps = list(range(1, N // 2 + 1))
        R = hs["v"][:, 0] / np.sqrt(hs["v"][:, 0] @ hs["v"][:, 0])
        vn = {nm: hs["v"][:, i] for nm, i in hs["named"].items()}
        out = dict(N=N, h=H_FIELD, lam=hs["lam"], jmax=jmax, tails=np.array(tails), caps=np.array(caps), E=hs["w"], ell=hs["ell"],
                   named=json.dumps({k: int(v) for k, v in hs["named_full"].items()}), Ht=hs["Ht"], costH=hs["costH"])
        for nm, x in vn.items(): out[f"vn2_{nm}"] = float(np.vdot(x, x).real)
        v0 = hs["v"][:, 0]; vp = hs["v"][:, hs["named"]["phi"]]
        _yl_ope = globals()['yl_ope'](); ratio = _yl_ope.ratio   # was: from yl_ope import ratio
        for a, Mop in ctx["M"].items(): out[f"fH_{a}"] = ratio(v0, vp, Mop)
        out["R_herm2"] = float(np.vdot(R, R).real)
        Kall, diag = {}, []
        for t in tails:
            Y.TAIL = t
            for c in caps:
                K, imx, ng, rec = Y.cap_K(R, G.block_index(b0.states, N, c, G.a_keys(c)), "pt"); Kall[(t, c)] = K
                if t == tails[0]: diag.append((c, imx, ng, rec))
        Y.TAIL = float(os.environ["YL_TAIL"])
        out["capdiag"] = np.array(diag)
        log(f"  caps K done ({time.time() - t0:.0f}s); |R|^2 = {out['R_herm2']:.0f}; Re<0 eig per cap {[d[2] for d in diag]}")
        for L in range(3):
            X, tags = raw_L(ctx, R, L, jmax)
            out[f"L{L}_tag"] = tags; out[f"L{L}_Gc"] = X.T @ X; out[f"L{L}_Gh"] = X.conj().T @ X
            for nm, x in vn.items():
                if hs["ell"][hs["named_full"][nm]] == L: out[f"L{L}_bH_{nm}"] = X.conj().T @ x
            if L == 0:
                for a, Mop in ctx["M"].items(): out[f"L0_M{a}"] = X.T @ (Mop @ X)
            log(f"  L={L}: {X.shape[1]} raw vectors ({time.time() - t0:.0f}s)")
            holder = {"X": X}; del X
            F = cap_forms(ctx, holder, L, Kall)
            for (t, c), v in F.items(): out[f"L{L}_kx_t{t:.0e}_c{c}"] = v
            log(f"  L={L}: cap forms done ({time.time() - t0:.0f}s)")
        out["t_drec"] = time.time() - t0
        path = os.path.join(OUT, f"raw_N{N}_lam{hs['lam']:.5f}_j{jmax}.npz"); np.savez(path, **out)
        log(f"  saved {os.path.basename(path)} ({out['t_drec']:.0f}s)")
        return path


    # ------------------------------------------------------------------------------------------- driver
    def run(N, lams, jmax=2, tails=(1e-10,), ctx=None, v0=None):
        ctx = ctx or context(N); paths = []
        for lam in lams:
            hs = h_solve(ctx, lam, v0); v0 = hs["v"][:, 0].copy()
            if hs["broken"]: log(f"  lam={lam}: PT broken, no D_rec"); del hs; continue
            paths.append(drec_raw(ctx, hs, jmax, tails)); del hs
        return paths, ctx


    def hlev_record(N, hs):
        p = os.path.join(OUT, f"hlev_N{N}.json"); d = json.load(open(p)) if os.path.exists(p) else {}
        rec = dict(lam=hs["lam"], broken=hs["broken"], E=[[x.real, x.imag] for x in hs["E"]], ell=hs["ell"].tolist(), t=hs["t"])
        if not hs["broken"]: rec.update(Ht=hs["Ht"].real.tolist(), costH=hs["costH"], named=hs["named_full"])
        d[f"{hs['lam']:.6f}"] = rec; json.dump(d, open(p, "w"), indent=1)


    def auto(N, lam_a, lam_b):
        """EP and lam_H from H, then D_rec scan (j <= 2), then j <= 3 with the tail check at D_rec's conformal point."""
        _yl14_analyze = globals()['yl14_analyze'](); analyze = _yl14_analyze.analyze   # was: from yl14_analyze import analyze
        ctx = context(N); pts = {}; v0 = None
        def H(lam):
            nonlocal v0
            hs = h_solve(ctx, lam, v0); hlev_record(N, hs)
            if not hs["broken"]: v0 = hs["v"][:, 0].copy()
            r = dict(broken=hs["broken"])
            if not hs["broken"]:
                r.update(g=float(hs["E"][hs["named_full"]["phi"]].real), d=float((hs["Ht"][1] - hs["Ht"][0]).real))
            pts[lam] = r; del hs; return r
        lo, hi = lam_a, lam_b
        for lam in (lo, hi): H(lam)
        for _ in range(6):                                         # pull lo below the EP if the guess was too high
            if not pts[lo]["broken"]: break
            hi = lo; lo = round(lo - 0.04, 6); H(lo)
        while pts[hi]["broken"]:                                   # pull hi below the EP
            hi = round(0.5 * (lo + hi), 6); H(hi)
        for it in range(4):
            ok = sorted(l for l, r in pts.items() if not r["broken"])
            l1, l2 = ok[-2], ok[-1]; g1, g2 = pts[l1]["g"] ** 2, pts[l2]["g"] ** 2
            ep = l2 + g2 * (l2 - l1) / (g1 - g2)                   # (E_phi - E_0)^2 linear in (EP - lam)
            near = sorted(ok, key=lambda l: abs(pts[l]["d"] - 1))[:2]; a, b = sorted(near)
            lamH = a + (1 - pts[a]["d"]) * (b - a) / (pts[b]["d"] - pts[a]["d"])
            log(f"  estimate {it}: EP {ep:.6f}, lam_H (H dphi-phi = 1) {lamH:.6f}")
            todo = []
            if min(abs(l - lamH) for l in ok) > 3e-4: todo.append(round(lamH, 6))
            if ep - l2 > 0.3 * (ep - lamH) and it < 3: todo.append(round(ep - 0.2 * (ep - lamH), 6))
            if not todo: break
            for lam in todo: H(lam)
        json.dump(dict(EP=ep, lamH=lamH, pts={f"{k:.6f}": v for k, v in pts.items()}), open(os.path.join(OUT, f"auto_N{N}_phaseA.json"), "w"), indent=1)
        lamH = round(lamH, 5)
        scan = [round(ep - t * (ep - lamH), 5) for t in (1.0, 0.6, 0.4, 0.26, 0.17, 0.11)]
        log(f"phase B: D_rec scan at {scan}")
        paths, _ = run(N, scan, 2, ctx=ctx, v0=v0)
        rows = [analyze(p, 2, 1e-4, 1e-10) for p in paths]
        dd = [(r["lam"], r["gaps"][0]) for r in rows if r["ntr"] >= r["ntot"] / 2] or [(r["lam"], r["gaps"][0]) for r in rows if r["ntr"]]
        lamD = None
        for (la, da), (lb, db) in zip(dd[:-1], dd[1:]):
            if (da - 1) * (db - 1) <= 0: lamD = round(la + (1 - da) * (lb - la) / (db - da), 5)
        if lamD is None and dd:
            lamD = min(dd, key=lambda x: abs(x[1] - 1))[0]
        log(f"phase C: lam_D (D_rec dphi-phi = 1, all triples real) = {lamD}; j <= 3 with tails 1e-10, 1e-8, 1e-12")
        run(N, [lamD], 3, (1e-10, 1e-8, 1e-12), ctx=ctx, v0=v0)
        log("auto done")

    def main():
        cmd = sys.argv[1]
        if cmd == "run":
            N = int(sys.argv[2]); lams = [float(x) for x in sys.argv[3].split(",")]
            jmax = int(sys.argv[4]) if len(sys.argv) > 4 else 2
            tails = tuple(float(x) for x in sys.argv[5].split(",")) if len(sys.argv) > 5 else (1e-10,)
            run(N, lams, jmax, tails)
        elif cmd == "hlev":
            N = int(sys.argv[2]); ctx = context(N); v0 = None
            for lam in [float(x) for x in sys.argv[3].split(",")]:
                hs = h_solve(ctx, lam, v0); hlev_record(N, hs); v0 = hs["v"][:, 0].copy(); del hs
        elif cmd == "auto":
            auto(int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
        elif cmd == "report":
            _yl14_analyze = globals()['yl14_analyze'](); report = _yl14_analyze.report   # was: from yl14_analyze import report
            report(sys.argv[2:])

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def yl14_analyze():
    """Tables from the raw-space files of yl_n14.py, with the stock estimators:
  towers / cost / lamb   (yl_basis_cutcheck, yl_scan: scheme C, all cap triples, T = 3, real if max|Im| < 1e-3)
  OPE                    (yl_ope: C = (<p|M|p> - <0|M|0>)/<0|M|p>, bilinear, c-normalised, n^z_00 / n^x_00 probes)
  basis check            (yl_basis_cutcheck: j_max 2/3 x Takagi cut 1e-4/1e-6; Hermitian weight of H states)
usage: python -B yl14_analyze.py report files...  |  python -B yl14_analyze.py gate

[research file: eb_drec/yl14_analyze.py]
    """
    import os, sys, json, glob, itertools, numpy as np
    from math import comb
    from scipy.linalg import block_diag
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/yl14_analyze.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    os.environ.setdefault("YL_TAIL", "1e-10")
    Y = globals()['yl_drec']()   # was: import yl_drec as Y
    _yl_basis_cutcheck = globals()['yl_basis_cutcheck'](); towers = _yl_basis_cutcheck.towers   # was: from yl_basis_cutcheck import towers
    _yl_scan = globals()['yl_scan'](); cost, lamb, drec_towers = _yl_scan.cost, _yl_scan.lamb, _yl_scan.drec_towers   # was: from yl_scan import cost, lamb, drec_towers
    _yl_analyze = globals()['yl_analyze'](); tower_from = _yl_analyze.tower_from   # was: from yl_analyze import tower_from
    DATA = os.path.join(HERE, "data"); OUT = os.path.join(DATA, "yl14")
    NAMES = ["phi", "dphi", "box", "d2phi", "dbox", "T"]


    def basis(d, L, jmax, cut):
        tags = d[f"L{L}_tag"]; nr = np.sqrt(np.diag(d[f"L{L}_Gh"]).real)
        sel = np.nonzero((tags <= jmax) & (nr > 1e-9))[0]
        Gn = d[f"L{L}_Gc"][np.ix_(sel, sel)] / np.outer(nr[sel], nr[sel])
        Q, sig = Y.takagi(Gn); k = sig > cut * sig.max()
        return sel, (Q[:, k].conj() / np.sqrt(sig[k])[None, :]) / nr[sel][:, None], int((~k).sum())


    def assemble(d, jmax, cut, tail):
        caps = [int(c) for c in d["caps"]]; Ls, Gb, kbl, info = [], [], {c: [] for c in caps}, {}
        for L in range(3):
            sel, C, nd = basis(d, L, jmax, cut); ix = np.ix_(sel, sel)
            Gb.append(C.T @ d[f"L{L}_Gc"][ix] @ C)
            for c in caps:
                k = C.T @ d[f"L{L}_kx_t{tail:.0e}_c{c}"][ix] @ C; kbl[c].append((k + k.T) / 2)
            Ls += [L] * C.shape[1]; info[L] = (sel, C, nd)
        return np.array(Ls), block_diag(*Gb), {c: block_diag(*kbl[c]) for c in caps}, caps, info


    def ope_rows(N, Lv, Gc, kb, caps, Mb):
        """yl_ope.main's triple loop, verbatim apart from the data source."""
        ii = np.nonzero(Lv == 0)[0]; rows = []
        for c in itertools.combinations(caps, 3):
            la = lamb(c, N); D = sum(l * kb[x] for x, l in zip(c, la)); out = {}
            for l in range(3):
                jj_ = np.nonzero(Lv == l)[0]; ev = np.linalg.eigvals(np.linalg.solve(Gc[np.ix_(jj_, jj_)], D[np.ix_(jj_, jj_)]))
                out[l] = ev[np.argsort(ev.real)]
            vac = out[0][0]; t = tower_from({l: (x - vac)[1:] if l == 0 else x - vac for l, x in out.items()})
            if np.max(np.abs(t.imag[:6])) >= 1e-3: continue
            ev, X = np.linalg.eig(np.linalg.solve(Gc[np.ix_(ii, ii)], D[np.ix_(ii, ii)])); o = np.argsort(ev.real)
            x0, xp = X[:, o[0]], X[:, o[1]]
            n0 = np.sqrt(x0 @ (Gc[np.ix_(ii, ii)] @ x0)); npp = np.sqrt(xp @ (Gc[np.ix_(ii, ii)] @ xp)); x0, xp = x0 / n0, xp / npp
            r = {a: complex((xp @ (Mb[a] @ xp) - x0 @ (Mb[a] @ x0)) / (x0 @ (Mb[a] @ xp))) for a in Mb}
            rows.append(dict(caps=list(c), phi=float(t[0].real), Cz=r["z"], Cx=r["x"]))
        return rows


    def analyze(path, jmax=2, cut=1e-4, tail=1e-10):
        d = np.load(path); N = int(d["N"]); Lv, Gc, kb, caps, info = assemble(d, jmax, cut, tail)
        T = towers(kb, Gc, Lv, N, caps); r = dict(path=path, N=N, lam=float(d["lam"]), jmax=jmax, cut=cut, tail=tail,
                                                  Ht=d["Ht"].real[:6], costH=float(d["costH"]), dimB=len(Lv),
                                                  dims={L: info[L][1].shape[1] for L in range(3)}, ntr=len(T), ntot=comb(len(caps), 3), T=T)
        if len(T):
            med = np.median(T, 0); cs = [cost(x) for x in T]
            r.update(med=med, gaps=med[1:5] - med[0], costD=float(np.median([c[0] for c in cs])), phifit=float(np.median([c[1] for c in cs])))
        C0 = info[0][1]; s0 = info[0][0]
        Mb = {a: C0.T @ d[f"L0_M{a}"][np.ix_(s0, s0)] @ C0 for a in ("z", "x")}
        rows = ope_rows(N, Lv, Gc, kb, caps, Mb); fz = np.array([abs(q["Cz"]) for q in rows])
        r.update(fH=abs(complex(d["fH_z"])), fHx=abs(complex(d["fH_x"])), argfH=float(np.angle(complex(d["fH_z"]), deg=True)),
                 ope=rows, fD=float(np.median(fz)) if len(fz) else np.nan, fDsd=float(np.std(fz)) if len(fz) > 1 else np.nan,
                 fDx=float(np.median([abs(q["Cx"]) for q in rows])) if rows else np.nan, nope=len(rows))
        named = json.loads(str(d["named"])); ell = d["ell"]; w = {}
        for nm, i in named.items():
            L = int(ell[i]); key = f"L{L}_bH_{nm}"
            if L > 2 or key not in d.files: continue
            sel, C, _ = info[L]; b = C.conj().T @ d[key][sel]; Vh = C.conj().T @ d[f"L{L}_Gh"][np.ix_(sel, sel)] @ C
            w[nm] = float(np.real(b.conj() @ np.linalg.solve(Vh, b)) / float(d[f"vn2_{nm}"]))
        r["weights"] = w; r["R_herm2"] = float(d["R_herm2"]); r["capdiag"] = d["capdiag"]
        return r


    def fmt_row(r):
        if "med" not in r: return f"lam {r['lam']:.5f}: no real triples"
        return (f"lam {r['lam']:.5f} | H {' '.join(f'{x:.3f}' for x in r['Ht'])} cost_H {r['costH']:.3f} | D_rec phi {r['med'][0]:.3f} gaps "
                + " ".join(f"{x:.3f}" for x in r["gaps"]) + f" cost_D {r['costD']:.3f} phi_fit {r['phifit']:.3f} | {r['ntr']}/{r['ntot']}"
                + f" | |f_H| {r['fH']:.4f} median|f_rec| {r['fD']:.4f} SD {r['fDsd']:.4f} ({r['nope']}) | dimB {r['dimB']}")


    def report(paths):
        for p in paths:
            d = np.load(p); jm = int(d["jmax"]); tails = [float(t) for t in d["tails"]]
            print(os.path.basename(p)); print("  " + fmt_row(analyze(p, 2, 1e-4, tails[0])))
            if jm >= 3:
                for j, c in ((2, 1e-6), (3, 1e-4), (3, 1e-6)):
                    r = analyze(p, j, c, tails[0]); print(f"  j<={j} cut {c:.0e}: dimB {r['dimB']} {r['ntr']}/{r['ntot']} gaps "
                                                          + (" ".join(f"{x:.3f}" for x in r["gaps"]) if "gaps" in r else "-"))
                for t in tails[1:]:
                    r = analyze(p, 2, 1e-4, t); print(f"  tail {t:.0e}: " + fmt_row(r))
            r = analyze(p, 2, 1e-4, tails[0]); print("  Hermitian weights:", {k: round(v, 4) for k, v in r["weights"].items()})


    # ----------------------------------------------------------------------------------------------- gate
    REF_SCAN = {  # stored yl_scan logs: phi, dphi-phi, box-phi, d2phi-phi, dbox-phi, cost_D, phi_fit, #triples
        (10, 9.51339): (0.258, 1.007, 1.648, 1.635, 2.512, 0.247, 0.286, 10),
        (12, 9.33650): (0.271, 0.995, 1.684, 1.654, 2.545, 0.184, 0.295, 20)}
    REF_BASIS = {  # stored yl_cutcheck logs: (jmax, cut) -> dimB, #triples, gaps
        10: {(2, 1e-4): (46, 10, 1.007, 1.648, 1.635, 2.512), (2, 1e-6): (67, 10, 1.016, 1.669, 1.651, 2.501),
             (3, 1e-4): (69, 10, 1.008, 1.666, 1.649, 2.484), (3, 1e-6): (106, 10, 0.837, 0.149, 1.289, 1.814)},
        12: {(2, 1e-4): (48, 20, 0.995, 1.684, 1.654, 2.545), (2, 1e-6): (69, 20, 1.010, 1.726, 1.684, 2.568),
             (3, 1e-4): (74, 14, 0.995, 1.745, 1.697, 2.556), (3, 1e-6): (113, 18, 1.016, 1.718, 1.694, 2.564)}}
    REF_W = {10: dict(phi=1.0000, box=1.0000, dphi=1.0000, dbox=0.9998, d2phi=1.0000, T=0.9998),
             12: dict(phi=1.0000, box=1.0000, dphi=1.0000, dbox=0.9999, d2phi=0.9999, T=0.9998)}


    def gate():
        ok = True; lines = []
        def chk(name, a, b, tol):
            nonlocal ok; good = abs(a - b) <= tol; ok &= good
            lines.append(f"  {'ok ' if good else 'BAD'} {name}: new {a:.6g} stored {b:.6g} (|diff| {abs(a-b):.1e}, tol {tol:g})")
        for p in sorted(glob.glob(os.path.join(OUT, "raw_N1[02]_*.npz"))):
            d = np.load(p); N = int(d["N"]); lam = round(float(d["lam"]), 5); jm = int(d["jmax"]); lines.append(f"{os.path.basename(p)}")
            r = analyze(p, 2, 1e-4, 1e-10)
            # (1) per-triple towers against the stored kbar file of the same coupling, if any
            st = glob.glob(os.path.join(DATA, f"yl_kbar_N{N}_h16_lam{lam:.4f}_pt_cut1e-4_tail1e-10.npz"))
            if st:
                old = drec_towers(st[0], N); Lv, Gc, kb, caps, _ = assemble(d, 2, 1e-4, 1e-10); new = {}
                for c in itertools.combinations(caps, 3):
                    t = towers({x: kb[x] for x in c}, Gc, Lv, N, list(c))
                    if len(t): new[c] = t[0]
                common = sorted(set(old) & set(new)); lines.append(f"  real triples: new {len(new)} stored {len(old)} common {len(common)}")
                ok &= set(old) == set(new)
                if common: chk("max per-triple |tower diff| (6 levels)", max(np.max(np.abs(new[c] - old[c][:6])) for c in common), 0, 2e-3)
            # (2) stored OPE json (per triple |C_z|, H |C|)
            oj = os.path.join(DATA, f"yl_ope_N{N}.json")
            if os.path.exists(oj) and f"{lam:.5f}" in json.load(open(oj)):
                o = json.load(open(oj))[f"{lam:.5f}"]; chk("|f_H| z", r["fH"], o["H_absz"], 2e-4); chk("|f_H| x", r["fHx"], o["H_absx"], 2e-4)
                chk("median |f_rec| z", r["fD"], o["drec_absz"], 2e-3); chk("#OPE triples", r["nope"], o["ntriples"], 0)
                om = {tuple(q["caps"]): abs(complex(*q["Cz"])) for q in o["triples"]}; nm = {tuple(q["caps"]): abs(q["Cz"]) for q in r["ope"]}
                cm = sorted(set(om) & set(nm))
                if cm: chk("max per-triple ||f_rec| diff|", max(abs(om[c] - nm[c]) for c in cm), 0, 3e-3)
            # (3) scan row, basis check, weights
            if (N, lam) in REF_SCAN:
                ref = REF_SCAN[(N, lam)]; new = [r["med"][0], *r["gaps"], r["costD"], r["phifit"], r["ntr"]]
                for k, (a, b) in enumerate(zip(new, ref)): chk(f"scan[{k}]", a, b, 0 if k == 7 else 2e-3)
            if jm >= 3 and N in REF_BASIS and (N, lam) in REF_SCAN:
                # Non-default rows (j=3 or cut 1e-6) are roundoff-limited: a 1e-13 relative perturbation of the raw Grams
                # flips triples there (EP-like sqrt sensitivity + the |Im| < 1e-3 filter) and reproduces the stock
                # 2026-11-28 vs 11-30 run-to-run differences.  Gate them at that measured spread; the default row stays strict.
                for (j, c), ref in REF_BASIS[N].items():
                    strict = (j, c) == (2, 1e-4)
                    rr = analyze(p, j, c, 1e-10); chk(f"j{j} cut{c:.0e} dimB", rr["dimB"], ref[0], 0)
                    chk(f"j{j} cut{c:.0e} #triples", rr["ntr"], ref[1], 0 if strict else 4)
                    for k in range(4): chk(f"j{j} cut{c:.0e} gap{k}", rr["gaps"][k], ref[2 + k], 2e-3 if strict else 3e-2)
                for nm, v in REF_W[N].items(): chk(f"weight {nm}", r["weights"][nm], v, 1.5e-4)
        print("\n".join(lines)); print("GATE", "PASSED" if ok else "FAILED"); return ok

    def main():
        if sys.argv[1] == "report": report(sys.argv[2:])
        elif sys.argv[1] == "gate": sys.exit(0 if gate() else 1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


STEPS = {'analyze_drec': analyze_drec,
         'edge_shift_test': edge_shift_test,
         'yl_ed': yl_ed,
         'yl_drec': yl_drec,
         'yl_tune': yl_tune,
         'yl_cost': yl_cost,
         'yl_point': yl_point,
         'yl_analyze': yl_analyze,
         'yl_scan': yl_scan,
         'yl_ope': yl_ope,
         'yl_ope_analyze': yl_ope_analyze,
         'yl_basis_check': yl_basis_check,
         'yl_basis_cutcheck': yl_basis_cutcheck,
         'yl_rho_diag': yl_rho_diag,
         'yl_n14': yl_n14,
         'yl14_analyze': yl14_analyze}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
