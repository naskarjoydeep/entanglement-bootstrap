"""The 3d Ising CFT: OPE coefficients from the ground state of four microscopic models.

Model A is the fuzzy-sphere Ising model of Zhu et al. at (V0, V1, h) = (4.75, 1, 3.16). Models B and V2 change the
pseudopotentials, and model MV uses the Gaussian form factor of Mizohata et al.; each is retuned to its own critical
point (Appendix "Ising models"). For each model and size the steps

  1. build the cap modular Hamiltonians of the ground state and the trial space of density modes,
  2. reconstruct D_rec in schemes C, G (three caps) and F (full modular Hamiltonian of one cap),
  3. evaluate the OPE estimators f_sse, f_eee, f_ssT, f_eeT with the odd and even densities,
  4. remove the d^2 eps admixture from the reconstructed stress tensor with the hemisphere generator,

and compare with the same estimators in Hamiltonian eigenstates at the same size. Exact diagonalization covers
N = 8-14, DMRG N = 16 and 18 (the reduced matrices of the N = 18 runs are stored, the MPS ground states are not).

Steps (python ising.py help lists them; arguments as in the research scripts' usage lines):
  ED, model A:    gs_scale N, ope_gs N, ope_mixing N, ope_desc N, fm_drec N [floors] [nevH] [model],
                  fm_desc_model A N, audit_C_alpha_scan N (the generator table)
  ED, B, V2, MV:  tune, run_model MODEL N, desc_model MODEL N, fm_drec N floors nevH MODEL, fm_desc_model MODEL N
  DMRG:           mps_drec, mps_dipole, hdmrg_ope, ope_mps_analyze, ope_mps_desc, hdmrg_desc (model A),
                  dmrg_model MODEL N chi (B, V2, MV), fm_mps, fm_mps_analyse, fm_mps_model, fm_refloor, h_eps_desc
  tables:         make_tables, make_dmrg_tables, manuscript_rows

ED steps run in a numpy-2 or numpy-1.25 environment; DMRG steps need TeNPy 0.10 (see README).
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
def run_drec():
    """Compute rotation-averaged cap modular Hamiltonians Kbar_{l_A} (Rayleigh-Ritz in low H eigenstates).

usage: python -B run_drec.py N nev [lmax] [Lcut]   -> data/kbar_N{N}_nev{nev}.npz

Rayleigh-Ritz cap Hamiltonians in the low H eigenstates; run_drec 8 100000 is the full-ED N = 8 archive the figures read.

[research file: eb_drec/run_drec.py]
    """
    import os, sys, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/run_drec.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    _drec = bootstrap.drec(); cap_K, LBasis, VL, HF = _drec.cap_K, _drec.LBasis, _drec.VL, _drec.HF   # was: from drec import cap_K, LBasis, VL, HF
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve

    def main():
        N, nev = int(sys.argv[1]), int(sys.argv[2])
        lmax = int(sys.argv[3]) if len(sys.argv) > 3 else min(5, N // 2)
        Lcut = int(sys.argv[4]) if len(sys.argv) > 4 else 99
        t0 = time.time()
        sp_ = solve(N, Vl=VL, h=HF, nev=nev, verbose=False, full_threshold=12000)
        keep = np.nonzero((sp_.ell <= Lcut) & (sp_.ell_res < 1e-6))[0]
        print(f'N={N}: {len(sp_.energies)} states, keep {len(keep)} (bad ell: {(sp_.ell_res>=1e-6).sum()}), {time.time()-t0:.0f}s', flush=True)
        lb = LBasis(N, sp_, keep=keep)
        psi = sp_.vectors[:, 0]; st = sp_.basis.states
        out = dict(L=lb.L, z2=lb.z2, P=lb.P, E=lb.E, N=N)
        for lA in range(1, lmax + 1):
            t1 = time.time()
            K, w = cap_K(N, st, psi, lA)
            out[f'kbar{lA}'] = lb.kbar(K, lA)
            out[f'SA{lA}'] = -(w[w > 1e-300] * np.log(w[w > 1e-300])).sum()
            print(f'  lA={lA}: S_A={out[f"SA{lA}"]:.4f}  ({time.time()-t1:.0f}s)', flush=True)
        np.savez(os.path.join(HERE, 'data', f'kbar_N{N}_nev{nev}.npz'), **out)
        print(f'done {time.time()-t0:.0f}s')

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def ope_desc():
    """Remove the descendant d^2 eps from the reconstructed T with a dipole generator built from the ground state.
Letter notation (Sec. V, App. B 2): Lambda = B_z (the hemisphere vector operator), d = |d_rec>,
'old' entry = |T_rec>, 'hemi' entry (T_new with the hemisphere generator) = |T_proj>.

Generator: the k = 1 spherical-tensor component of the HEMISPHERE modular Hamiltonian K_A.  For a CFT vacuum
K_A = 2 pi int_A cos(theta) T_tautau, whose k = 1 part is pi int cos(theta) T_tautau ~ (P_z + K_z).  Since the rotation
by pi about x maps A -> B and flips odd-k components, K_A^(1) = (K_A - K_B)^(1) / 2, and (K_A - K_B)|0> = 0 for ANY
state: the generator annihilates |0> exactly (so the vacuum gives no condition to tune it; the "+vac" and "vacmin"
attempts of 2026-11-29 were vacuous for this reason).  Matrix elements in B: Wigner-Eckart from the M = -1, 0, +1
matrix elements of K_A (states rotated with J_+-).
Projection: d = P_{L=2} Lambda |d eps_rec>  (|d eps_rec> = lowest Z2-even L=1 eigenvector of D_rec);
T_new = lowest eigenvector of D_rec in the T sector orthogonal to d.  Variants: span2_orth (restrict to the two lowest
states), span2_K (minimise |K T|^2 with K = Lambda - [D_rec, Lambda]).  H eigenstates enter only the diagnostics and the
"oracle" (exact d^2 eps projected out).
Finding (N = 8-12): the generator maps eps -> d eps and d sigma -> d^2 sigma with fidelity >= 0.9998 (N >= 10), but
d eps -> d^2 eps only F_d = 0.92/0.955/0.968; residual d^2 eps weight in T_new ~ 1 - F_d in BOTH schemes, so the
spin-2 ratios become scheme independent but stay biased; the oracle fixes f_ssT to ~1%.
usage: python -B ope_desc.py N [N ...]   -> data/ope_desc_N{N}.json

[research file: eb_drec/ope_desc.py]
    """
    import os, sys, json, numpy as np
    from sympy.physics.quantum.cg import CG
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/ope_desc.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    O = bootstrap.ope_gs(); M = bootstrap.ope_mixing()   # was: import ope_gs as O, ope_mixing as M
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _fs_opsfast = fuzzy; build_jplus_fast = _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_jplus_fast
    S15 = np.sqrt(15 / 8)
    cg = lambda j1, m1, j2, m2, J, Mm: float(CG(j1, m1, j2, m2, J, Mm).doit())


    def geo1(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V1=(np.pi / (2 * s)) * (1 - c) ** 2 * (2 + c), pc=s * c, s2=s * s, cc=c * c, gc=c ** 3 / s)


    def lam1(caps, n, conds):
        A = np.array([[geo1(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(A, r)


    def dipole_blocks(B, c):
        """k=1, q=0 matrix of K_c in the basis B (M=0 components), only |L_i - L_j| = 1 entries."""
        N, V, L, secs, Kb = B["N"], B["V"], B["L"], B["secs"], B["Kb"]; n = V.shape[1]
        bi = lambda m: G.block_index(secs[m].states, N, c, G.a_keys(c))
        G0 = G.gram_K(V, bi(0), Kb[c], None)
        ix = np.nonzero(L >= 1)[0]; Ls = L[ix]
        Jp01 = build_jplus_fast(secs[0], secs[1]); Jpm0 = build_jplus_fast(secs[-1], secs[0])
        Vp = (Jp01 @ V[:, ix]) / np.sqrt(Ls * (Ls + 1))[None, :]
        Vm = (Jpm0.T @ V[:, ix]) / np.sqrt(Ls * (Ls + 1))[None, :]
        Gp = G.gram_K(Vp, bi(1), Kb[c], None); Gm = G.gram_K(Vm, bi(-1), Kb[c], None)
        pos = {g: k for k, g in enumerate(ix)}
        Lam = np.zeros((n, n))
        A21 = np.array([[cg(1, Mm, k, 0, 2, Mm) for k in (1, 2, 3)] for Mm in (-1, 0, 1)]); A21i = np.linalg.inv(A21)
        c21 = cg(1, 0, 1, 0, 2, 0)
        for i in range(n):
            for j in range(n):
                if L[i] == 1 and L[j] == 0:
                    Lam[i, j] = Lam[j, i] = 0.5 * (G0[i, j] + G0[j, i])
                elif L[i] == 2 and L[j] == 1:
                    e = np.array([Gm[pos[i], pos[j]], G0[i, j], Gp[pos[i], pos[j]]])
                    R = A21i @ e; Lam[i, j] = Lam[j, i] = c21 * R[0]
        return Lam


    def ratios(v, ops):
        v = {k: x.copy() for k, x in v.items()}; me = lambda a, op, b: float(v[a] @ (ops[op] @ v[b]))
        for k, op, ref in (("s", "z0", "0"), ("e", "x0", "0"), ("T", "x2", "0")):
            if me(ref, op, k) < 0: v[k] = -v[k]
        return {"f_ssT": abs(S15 * me("s", "z2", "T") / me("0", "z0", "s")), "f_eeT": abs(S15 * me("e", "x2", "T") / me("0", "x0", "e"))}


    def lowest_orth(Dsec, dsec):
        """Lowest eigenvector of Dsec in the orthogonal complement of the unit vector dsec."""
        Q = np.eye(len(dsec)) - np.outer(dsec, dsec); U, sv, _ = np.linalg.svd(Q); C = U[:, sv > 0.5]
        e, W = np.linalg.eigh(C.T @ Dsec @ C); return C @ W[:, 0], e[0]


    LAMS = {"hemi": lambda h: ((h,), ("V1",)), "two_s2": lambda h: ((h - 1, h), ("V1", "s2")),
            "three_pc_s2": lambda h: ((h - 2, h - 1, h), ("V1", "pc", "s2"))}


    def main():
        for N in map(int, sys.argv[1:]):
            B = O.build(N, "xz", 30, lambda m: None); B["N"] = N; h = N // 2
            sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
            iH = M.picks(LH, ZH, PH, EH); E0, ET = EH[iH["0"]], EH[iH["T"]]; DH = 3 * (EH - E0) / (ET - E0)
            L, z2, P, V = B["L"], B["z2"], B["P"], B["V"]
            lam_c = {h: dipole_blocks(B, h)}   # only the hemisphere is used (see docstring)
            _fs_opsfast = fuzzy; build_density_mode_fast = _fs_opsfast.build_density_mode_fast   # was: from fs.opsfast import build_density_mode_fast
            nx10 = build_density_mode_fast(B["sp"].basis, B["sp"].basis, 1, 0, O.XM); Nx = V.T @ (nx10 @ V); Nx = 0.5 * (Nx + Nx.T)
            c0 = V.T @ B["psi0"]
            # H reference states (diagnostics only)
            def hstate(l, z, d0):
                js = [j for j in range(len(EH)) if LH[j] == l and ZH[j] == z]; j = min(js, key=lambda j: abs(DH[j] - d0)); return j
            j_de, j_d2e = hstate(1, 1, 2.41), hstate(2, 1, 3.41)
            out = {"N": N, "DH_de": float(DH[j_de]), "DH_d2e": float(DH[j_d2e])}
            for scheme, (cc, cd) in O.combos_for(N).items():
                if scheme == "345_C" and N < 12: continue
                ev, Phi = O.rec_states(B, cc, cd); ir = M.picks(L, z2, P, ev)
                Dfull = sum(wi * B["kb"][x] for x, wi in zip(cc, O.lam(cc, N, cd)))
                coords = V.T @ Phi                                   # columns: D_rec eigenvectors in B coordinates
                l1 = [i for i in np.argsort(ev) if L[i] == 1 and z2[i] == 1]; i_de = l1[0]
                iiT = np.nonzero((L == 2) & (z2 == 1) & (P == P[ir["T"]]))[0]
                vH = {k: sp.vectors[:, iH[k]] for k in iH}
                base = {k: Phi[:, ir[k]] for k in ("0", "s", "e", "T")}
                row = {"old": dict(ratios(base, B["ops"]), F_T=float((vH["T"] @ base["T"]) ** 2),
                                   w_d2e=float((sp.vectors[:, j_d2e] @ base["T"]) ** 2))}
                # oracle: project the exact d^2 eps (from H) out of the T sector
                do = V[:, iiT].T @ sp.vectors[:, j_d2e]; cap_o = float(do @ do); do /= np.linalg.norm(do)
                t, _ = lowest_orth(Dfull[np.ix_(iiT, iiT)], do); vT = V[:, iiT] @ t
                row["oracle"] = dict(ratios(dict(base, T=vT), B["ops"]), F_T=float((vH["T"] @ vT) ** 2),
                                     w_d2e=float((sp.vectors[:, j_d2e] @ vT) ** 2), d2e_in_B=cap_o)
                cands = []
                for lname0, f in LAMS.items():
                    lc, ld = f(h)
                    if all(x in lam_c for x in lc): cands.append((lname0, lc, lam1(lc, N, ld)))
                for k in (2, 3, 4):                      # weights minimising |Lambda|0>|_{L=1} at fixed sum w V1 = 1
                    lc = tuple(range(h - k + 1, h + 1))
                    if not all(x in lam_c for x in lc): continue
                    Rv = np.array([(lam_c[x] @ c0) * (L == 1) for x in lc]); Gm_ = Rv @ Rv.T
                    v1 = np.array([geo1(x, N)["V1"] for x in lc]); y = np.linalg.solve(Gm_ + 1e-14 * np.eye(len(lc)), v1)
                    cands.append((f"vacmin{k}", lc, y / (v1 @ y)))
                cands = [c_ for c_ in cands if c_[0] == "hemi"]
                for lname0, lc, wts in cands:
                  Lam0 = sum(w * lam_c[x] for x, w in zip(lc, wts))
                  # extra checks / variants with the hemisphere generator
                  ee = Lam0 @ coords[:, ir["e"]]; u_e = ee * (L == 1)                      # ~ d eps from eps
                  l1s_ = [i for i in np.argsort(ev) if L[i] == 1 and z2[i] == -1][0]
                  l2s_ = [i for i in np.argsort(ev) if L[i] == 2 and z2[i] == -1][0]
                  w2 = (Lam0 @ coords[:, l1s_]) * ((L == 2) & (z2 == -1))
                  row["check_dsig_to_d2sig"] = float((coords[:, l2s_] @ w2) ** 2 / (w2 @ w2))
                  row["F_deps_rec_vs_H"] = float((Phi[:, i_de] @ sp.vectors[:, j_de]) ** 2)
                  dU = (Lam0 @ u_e)[iiT]; dU /= np.linalg.norm(dU)
                  row["F_d_via_eps_vs_d2eH"] = float(((V[:, iiT] @ dU) @ sp.vectors[:, j_d2e]) ** 2)
                  tU, _ = lowest_orth(Dfull[np.ix_(iiT, iiT)], dU); vTU = V[:, iiT] @ tU
                  # 2D span of the two lowest D_rec eigenvectors in the T sector
                  lowT = [i for i in np.argsort(ev) if i in set(iiT.tolist())][:2]; X = coords[:, lowT]
                  row["span2_capture"] = {"T": float(np.sum((sp.vectors[:, iH["T"]] @ (V @ X)) ** 2)),
                                          "d2e": float(np.sum((sp.vectors[:, j_d2e] @ (V @ X)) ** 2))}
                  dfull = Lam0 @ coords[:, i_de]; a = X.T @ dfull; a /= np.linalg.norm(a)
                  x4 = X @ np.array([-a[1], a[0]]); vT4 = V @ x4
                  row["span2_orth"] = dict(ratios(dict(base, T=vT4), B["ops"]), F_T=float((vH["T"] @ vT4) ** 2),
                                           w_d2e=float((sp.vectors[:, j_d2e] @ vT4) ** 2))
                  ie_ = ir["e"]; scl = 1.0 / (ev[i_de] - ev[ie_])            # calibrate D_rec on d eps - eps = 1
                  Dc = Dfull * scl; Kop = Lam0 - (Dc @ Lam0 - Lam0 @ Dc)
                  Mk = (Kop @ X).T @ (Kop @ X); e_, W_ = np.linalg.eigh(Mk); x3 = X @ W_[:, 0]; vT3 = V @ x3
                  row["span2_K"] = dict(ratios(dict(base, T=vT3), B["ops"]), F_T=float((vH["T"] @ vT3) ** 2),
                                        w_d2e=float((sp.vectors[:, j_d2e] @ vT3) ** 2), Kratio=float(e_[0] / e_[1]))
                  row["hemi_via_eps"] = dict(ratios(dict(base, T=vTU), B["ops"]), F_T=float((vH["T"] @ vTU) ** 2),
                                             w_d2e=float((sp.vectors[:, j_d2e] @ vTU) ** 2))
                  # vacuum condition Lambda|0> = 0 fixes the admixture of n^x_10 (the l=1 mode of eps)
                  r = (Lam0 @ c0) * (L == 1); vN = (Nx @ c0) * (L == 1); alpha = float(vN @ r / (vN @ vN))
                  res_vac = float(((r - alpha * vN) @ (r - alpha * vN)) / (r @ r))
                  for lname, Lam in ((lname0, Lam0),):
                      # check 1: Lambda |eps_rec> restricted to L=1 should be d eps_rec
                      u = Lam @ coords[:, ir["e"]]; u1 = u * (L == 1); fu = float((coords[:, i_de] @ u1) ** 2 / (u1 @ u1))
                      us = Lam @ coords[:, ir["s"]]; us1 = us * ((L == 1) & (z2 == -1))
                      l1s = [i for i in np.argsort(ev) if L[i] == 1 and z2[i] == -1][0]
                      fus = float((coords[:, l1s] @ us1) ** 2 / (us1 @ us1))
                      # descendant direction from the reconstructed d eps
                      d = Lam @ coords[:, i_de]; dT = d[iiT]; d2 = d * (L == 2); frac_in_T = float((dT @ dT) / (d2 @ d2))
                      dT /= np.linalg.norm(dT)
                      f_d = float(((V[:, iiT] @ dT) @ sp.vectors[:, j_d2e]) ** 2)
                      t, _ = lowest_orth(Dfull[np.ix_(iiT, iiT)], dT); vT = V[:, iiT] @ t
                      row[lname] = dict(ratios(dict(base, T=vT), B["ops"]), F_T=float((vH["T"] @ vT) ** 2),
                                        w_d2e=float((sp.vectors[:, j_d2e] @ vT) ** 2), F_deps_from_eps=fu, F_dsig_from_sig=fus,
                                        F_d_vs_d2eH=f_d, d_frac_in_Tsector=frac_in_T, caps=list(lc), weights=list(map(float, wts)), alpha=alpha, vac_residual=res_vac,
                                        vac_norm=float(np.linalg.norm((Lam @ c0) * (L == 1)) / np.linalg.norm(u1)))
                hr = ratios(vH, B["ops"]); row["H"] = hr
                out[scheme] = row
                print(f"N={N} {scheme}: H f_ssT {hr['f_ssT']:.4f} f_eeT {hr['f_eeT']:.4f}", flush=True)
                print(f"   checks: dsig->d2sig {row['check_dsig_to_d2sig']:.4f}  F(deps_rec,H) {row['F_deps_rec_vs_H']:.4f}  F(d via eps, d2eH) {row['F_d_via_eps_vs_d2eH']:.4f}", flush=True)
                print(f"   span2 captures T {row['span2_capture']['T']:.4f} d2e {row['span2_capture']['d2e']:.4f}; K-ratio {row['span2_K']['Kratio']:.3f}", flush=True)
                for k in ["old", "oracle", "hemi", "span2_orth", "span2_K"]:
                    r = row[k]; extra = "" if k in ("old", "oracle", "hemi_via_eps", "span2_orth", "span2_K") else \
                        f"  [eps->deps {r['F_deps_from_eps']:.4f} sig->dsig {r['F_dsig_from_sig']:.4f} d~d2eH {r['F_d_vs_d2eH']:.4f} |L0|/|Le| {r['vac_norm']:.3f}]"
                    print(f"   {k:12s} f_ssT {r['f_ssT']:.4f} f_eeT {r['f_eeT']:.4f}  F_T {r['F_T']:.4f} w(d2e) {r['w_d2e']:.4f}{extra}", flush=True)
            json.dump(out, open(os.path.join(HERE, "data", f"ope_desc_N{N}.json"), "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def audit_C_hgen():
    """Audit of open item C: is the special conformal generator or the finite-N spectrum the bottleneck?

Benchmark generator from the Hamiltonian density (Fardelli-Fitzpatrick-Katz; Fan-Zhu): Lambda_H = int cos(theta) h(r),
with h(r) the local energy density of the fuzzy-sphere Hamiltonian.  The interaction 2 V_{1234} c+_1u c+_2d c_3d c_4u
is decomposed as V = a T0 + b T1, where T0 and T1 are the orbital tensors of delta(r - r') and grad^2 delta(r - r')
computed by quadrature (the decomposition is checked to machine precision).  The cos(theta) weight is split
symmetrically between r and r'.  The transverse field gives -h sum_m <cos theta>_m (c+_mu c_md + h.c.),
<cos theta>_m = m/(s+1).  The lattice energy density also contains eps, whose l = 1 mode creates d eps from |0>.  As in
the Hamiltonian-density constructions, a term alpha * n^x_{1,0} is added with alpha tuned to minimise |Lambda_H|0>|
in the basis B ("H_density+nx").
Diagnostics, for Lambda_H, the hemisphere generator and the best CLLM-type pair of caps:
  |Lambda|0>| / |Lambda|eps>|, fidelities eps -> d eps and d sigma -> d^2 sigma, F_d (reconstructed d eps input)
  and F_d^H (exact d eps from H as input), weight of d^2 eps in T after projection and the stress-tensor ratios.
usage: python -B audit_C_hgen.py N [N ...]   -> open_items/audit_C_hgen_N{N}.json

[research file: eb_drec/open_items/audit_C_hgen.py]
    """
    import os, sys, json, itertools, numpy as np
    from math import comb
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/open_items/audit_C_hgen.py'))); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(ROOT))
    O = bootstrap.ope_gs(); M = bootstrap.ope_mixing()   # was: import ope_gs as O, ope_mixing as M
    _ope_desc = globals()['ope_desc'](); dipole_blocks, ratios, lowest_orth, lam1 = _ope_desc.dipole_blocks, _ope_desc.ratios, _ope_desc.lowest_orth, _ope_desc.lam1   # was: from ope_desc import dipole_blocks, ratios, lowest_orth, lam1
    _drec = bootstrap.drec(); VL, HF = _drec.VL, _drec.HF   # was: from drec import VL, HF
    _fs_pseudo = fuzzy; haldane_V = _fs_pseudo.haldane_V   # was: from fs.pseudo import haldane_V
    _fs_opsfast = fuzzy; build_hamiltonian_fast, build_bilinear_fast, build_density_mode_fast = _fs_opsfast.build_hamiltonian_fast, _fs_opsfast.build_bilinear_fast, _fs_opsfast.build_density_mode_fast   # was: from fs.opsfast import build_hamiltonian_fast, build_bilinear_fast, build_density_mode_fast
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    UP, DN = 0, 1


    def tensors(s, nq=600):
        """T0, T1 (interaction) and L0, L1 (cos-weighted, symmetrised) orbital tensors, indices a = m + s."""
        norb = int(round(2 * s)) + 1; ms = np.arange(norb) - s
        x, wq = np.polynomial.legendre.leggauss(nq); th = 0.5 * np.pi * (x + 1); wq = wq * 0.5 * np.pi
        c, sn = np.cos(th / 2), np.sin(th / 2); st, ct = np.sin(th), np.cos(th)
        Nm = np.sqrt((2 * s + 1) / (4 * np.pi) * np.array([comb(int(2 * s), int(s + m)) for m in ms]))
        def pw(base, e):
            return base ** e if e > 0 else np.ones_like(base)
        R = {}; dR = {}
        for i in range(norb):
            for j in range(norb):                       # rho_ij = phi_i^* phi_j = R_ij(theta) e^{i (m_j - m_i) phi}
                a = int(round(2 * s + ms[i] + ms[j])); b = int(round(2 * s - ms[i] - ms[j])); nn = Nm[i] * Nm[j]
                R[i, j] = nn * pw(c, a) * pw(sn, b)
                dR[i, j] = 0.5 * nn * ((-a * pw(c, a - 1) * pw(sn, b + 1) if a > 0 else 0) + (b * pw(c, a + 1) * pw(sn, b - 1) if b > 0 else 0))
        T0 = np.zeros((norb,) * 4); T1 = np.zeros_like(T0); L0 = np.zeros_like(T0); L1 = np.zeros_like(T0)
        I = lambda f: 2 * np.pi * float(np.sum(wq * st * f))
        for a1, a2, a3, a4 in itertools.product(range(norb), repeat=4):
            if abs(ms[a1] + ms[a2] - ms[a3] - ms[a4]) > 1e-9: continue
            k = ms[a4] - ms[a1]; A, dA, B, dB = R[a1, a4], dR[a1, a4], R[a2, a3], dR[a2, a3]
            T0[a1, a2, a3, a4] = I(A * B)
            L0[a1, a2, a3, a4] = I(ct * A * B)
            grad = lambda P, dP, Q, dQ: I(dP * dQ + k * k * P * Q / st ** 2)       # int grad P . grad Q (phase factors out)
            T1[a1, a2, a3, a4] = -grad(A, dA, B, dB)
            # (1/2)[int (f A) lap B + int A lap (f B)] = -(1/2)[grad(fA, B) + grad(A, fB)], f = cos theta, f' = -sin theta
            L1[a1, a2, a3, a4] = -0.5 * (grad(ct * A, ct * dA - st * A, B, dB) + grad(A, dA, ct * B, ct * dB - st * B))
        return T0, T1, L0, L1


    def lambda_H(b0, s, N):
        T0, T1, L0, L1 = tensors(s)
        V = haldane_V(s, VL); X = np.stack([T0.ravel(), T1.ravel()], 1)
        coef, *_ = np.linalg.lstsq(X, V.ravel(), rcond=None); resid = float(np.max(np.abs(X @ coef - V.ravel())) / np.max(np.abs(V)))
        Lt = coef[0] * L0 + coef[1] * L1
        Lint = build_hamiltonian_fast(b0, None, 0.0, V=Lt)
        pairs = []
        for a in range(int(round(2 * s)) + 1):
            w = -HF * (a - s) / (s + 1)
            pairs += [(a, UP, a, DN, w), (a, DN, a, UP, w)]
        Lh = build_bilinear_fast(b0, b0, pairs)
        nx = build_density_mode_fast(b0, b0, 1, 0, np.array([[0.0, 1.0], [1.0, 0.0]]))
        return Lint + Lh, nx, dict(coef=coef.tolist(), resid=resid)


    def main():
        for N in map(int, sys.argv[1:]):
            B = O.build(N, "xz", 30, lambda m: None); B["N"] = N; h = N // 2; s = (N - 1) / 2
            sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
            iH = M.picks(LH, ZH, PH, EH); E0, ET = EH[iH["0"]], EH[iH["T"]]; DH = 3 * (EH - E0) / (ET - E0)
            L, z2, P, V = B["L"], B["z2"], B["P"], B["V"]; c0 = V.T @ B["psi0"]
            LamH_full, n0_full, info = lambda_H(sp.basis, s, N)
            LamH0 = V.T @ (LamH_full @ V); LamH0 = 0.5 * (LamH0 + LamH0.T)
            Nd = V.T @ (n0_full @ V); Nd = 0.5 * (Nd + Nd.T)
            r = (LamH0 @ c0) * (L == 1); u = (Nd @ c0) * (L == 1); alpha = -float(u @ r / (u @ u)) if u @ u > 1e-20 else 0.0
            def hstate(l, z, d0):
                js = [j for j in range(len(EH)) if LH[j] == l and ZH[j] == z]; return min(js, key=lambda j: abs(DH[j] - d0))
            j_de, j_d2e = hstate(1, 1, 2.41), hstate(2, 1, 3.41)
            cH = V.T @ sp.vectors                                            # H eigenvectors in B coordinates
            gens = {"H_density": LamH0, "H_density+nx": LamH0 + alpha * Nd, "hemi": dipole_blocks(B, h)}
            lc = min(((float(np.sum(np.abs(lam1(cc, N, ("V1", "pc"))))), cc) for cc in itertools.combinations(range(1, h), 2)))[1]
            wts = lam1(lc, N, ("V1", "pc")); gens[f"pair{lc}"] = sum(wi * dipole_blocks(B, x) for x, wi in zip(lc, wts))
            out = {"N": N, "fit": info, "alpha_nx": alpha, "H": ratios({k: sp.vectors[:, iH[k]] for k in iH}, B["ops"]),
                   "capture_d2eH_in_B": float(np.sum(cH[:, j_d2e] ** 2)), "gens": {}}
            print(f"N={N}: V = a T0 + b T1 fit residual {info['resid']:.1e}, a,b = {info['coef'][0]:.4f}, {info['coef'][1]:.4f}; "
                  f"n^x_10 alpha {alpha:.4f}; weight of H's d^2 eps inside B {out['capture_d2eH_in_B']:.5f}", flush=True)
            iiT = lambda PP: np.nonzero((L == 2) & (z2 == 1) & (P == PP))[0]
            for gname, Lam in gens.items():
                row = {}
                # H-input diagnostics (scheme independent)
                de = cH[:, j_de]; d = Lam @ de; dT = d * (L == 2) * (z2 == 1)
                row["F_d_Hinput"] = float((dT @ cH[:, j_d2e]) ** 2 / (dT @ dT))
                ue = Lam @ cH[:, iH["e"]]; ue1 = ue * (L == 1) * (z2 == 1); row["F_e_de_Hinput"] = float((ue1 @ cH[:, j_de]) ** 2 / (ue1 @ ue1))
                row["vac"] = float(np.linalg.norm((Lam @ c0) * (L == 1)) / np.linalg.norm(ue1))
                for scheme, cd in (("C3", ("V", "dA", "C")), ("G3", ("V", "dA", "G"))):
                    cc = (h - 2, h - 1, h); ev, Phi = O.rec_states(B, cc, cd); ir = M.picks(L, z2, P, ev); coords = V.T @ Phi
                    Dfull = sum(wi * B["kb"][x] for x, wi in zip(cc, O.lam(cc, N, cd)))
                    i_de = [i for i in np.argsort(ev) if L[i] == 1 and z2[i] == 1][0]; ii = iiT(P[ir["T"]])
                    base = {k: Phi[:, ir[k]] for k in ("0", "s", "e", "T")}
                    dd = Lam @ coords[:, i_de]; dsec = dd[ii] / np.linalg.norm(dd[ii])
                    F_d = float(((V[:, ii] @ dsec) @ sp.vectors[:, j_d2e]) ** 2)
                    t, _ = lowest_orth(Dfull[np.ix_(ii, ii)], dsec); vT = V[:, ii] @ t
                    row[scheme] = dict(F_d=F_d, **ratios(dict(base, T=vT), B["ops"]), w_d2e=float((sp.vectors[:, j_d2e] @ vT) ** 2),
                                       before=dict(**ratios(base, B["ops"]), w_d2e=float((sp.vectors[:, j_d2e] @ base["T"]) ** 2)))
                out["gens"][gname] = row
                print(f"  {gname:17s} |L0|/|Le| {row['vac']:.3f}  eps->deps(H) {row['F_e_de_Hinput']:.4f}  F_d(H input) {row['F_d_Hinput']:.4f}  "
                      + "  ".join(f"{sc}: F_d {row[sc]['F_d']:.4f} w {row[sc]['w_d2e']:.4f} (before {row[sc]['before']['w_d2e']:.4f}) f_ssT {row[sc]['f_ssT']:.4f} f_eeT {row[sc]['f_eeT']:.4f}"
                                for sc in ("C3", "G3")), flush=True)
            print(f"  H: f_ssT {out['H']['f_ssT']:.4f} f_eeT {out['H']['f_eeT']:.4f}")
            json.dump(out, open(os.path.join(HERE, f"audit_C_hgen_N{N}.json"), "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def audit_C_alpha_scan():
    """Scan of the eps-mode coefficient alpha in Lambda_H + alpha n^x_{1,0}: vacuum condition vs F_d (H-state inputs).
usage: python -B audit_C_alpha_scan.py N   -> open_items/audit_C_alpha_scan_N{N}.json

[research file: eb_drec/open_items/audit_C_alpha_scan.py]
    """
    import os, sys, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/open_items/audit_C_alpha_scan.py'))); sys.path.insert(0, HERE)
    _audit_C_hgen = globals()['audit_C_hgen'](); O, M, lambda_H, dipole_blocks = _audit_C_hgen.O, _audit_C_hgen.M, _audit_C_hgen.lambda_H, _audit_C_hgen.dipole_blocks   # was: from audit_C_hgen import O, M, lambda_H, dipole_blocks
    _ope_desc = globals()['ope_desc'](); lam1, ratios = _ope_desc.lam1, _ope_desc.ratios   # was: from ope_desc import lam1, ratios
    import itertools

    def main():
        N = int(sys.argv[1]); B = O.build(N, "xz", 30, lambda m: None); B["N"] = N; s = (N - 1) / 2
        sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
        iH = M.picks(LH, ZH, PH, EH); E0, ET = EH[iH["0"]], EH[iH["T"]]; DH = 3 * (EH - E0) / (ET - E0)
        L, z2, V = B["L"], B["z2"], B["V"]; c0 = V.T @ B["psi0"]; cH = V.T @ sp.vectors
        hst = lambda l, z, d0: min([j for j in range(len(EH)) if LH[j] == l and ZH[j] == z], key=lambda j: abs(DH[j] - d0))
        j_de, j_d2e, j_s, j_ds, j_d2s = hst(1, 1, 2.41), hst(2, 1, 3.41), iH["s"], hst(1, -1, 1.52), hst(2, -1, 2.52)
        Lf, nxf, _ = lambda_H(sp.basis, s, N); L0 = V.T @ (Lf @ V); L0 = (L0 + L0.T) / 2; Nx = V.T @ (nxf @ V); Nx = (Nx + Nx.T) / 2
        def diag(Lam):
            ue = (Lam @ cH[:, iH["e"]]) * (L == 1) * (z2 == 1); vac = np.linalg.norm((Lam @ c0) * (L == 1)) / np.linalg.norm(ue)
            fe = (ue @ cH[:, j_de]) ** 2 / (ue @ ue)
            d = (Lam @ cH[:, j_de]) * (L == 2) * (z2 == 1); Fd = (d @ cH[:, j_d2e]) ** 2 / (d @ d)
            d2 = (Lam @ cH[:, j_ds]) * (L == 2) * (z2 == -1); Fs = (d2 @ cH[:, j_d2s]) ** 2 / (d2 @ d2)
            # component of Lambda|d eps> along T relative to d^2 eps (zero for an exact generator)
            tT = float((cH[:, iH["T"]] @ (Lam @ cH[:, j_de])) / (cH[:, j_d2e] @ (Lam @ cH[:, j_de])))
            return dict(vac=float(vac), F_e=float(fe), F_d=float(Fd), F_ds=float(Fs), T_over_d2e=tT)
        r = (L0 @ c0) * (L == 1); u = (Nx @ c0) * (L == 1); a_vac = -float(u @ r / (u @ u))
        h = N // 2; lc = min(((float(np.sum(np.abs(lam1(cc, N, ("V1", "pc"))))), cc) for cc in itertools.combinations(range(1, h), 2)))[1]
        Lpair = sum(wi * dipole_blocks(B, x) for x, wi in zip(lc, lam1(lc, N, ("V1", "pc"))))
        G = {"hemi": dipole_blocks(B, h), f"pair{lc}": Lpair, "H_bare": L0, "H_vac_tuned": L0 + a_vac * Nx}
        # K-primary T (FFK criterion) in span{T_H, d2eps_H}: K_ij = Lambda_ij (1 - Delta_i + Delta_j)/2 in the H basis, K v = 0 on d eps
        vT, vd = sp.vectors[:, iH["T"]], sp.vectors[:, j_d2e]
        res = {"alpha_vac": a_vac, "scan": {}, "H": ratios({k: sp.vectors[:, iH[k]] for k in iH}, B["ops"]), "gens": {}}
        for g, Lam in G.items():
            dg = diag(Lam); kT = (cH[:, j_de] @ Lam @ cH[:, iH["T"]]) * (1 - DH[j_de] + DH[iH["T"]]) / 2
            kd = (cH[:, j_de] @ Lam @ cH[:, j_d2e]) * (1 - DH[j_de] + DH[j_d2e]) / 2; phi = np.arctan2(-kT, kd)
            TK = np.cos(phi) * vT + np.sin(phi) * vd; rk = ratios({"0": sp.vectors[:, iH["0"]], "s": sp.vectors[:, iH["s"]], "e": sp.vectors[:, iH["e"]], "T": TK}, B["ops"])
            res["gens"][g] = dict(dg, K_primary_weight_d2e=float(np.sin(phi) ** 2), K_primary_f_ssT=rk["f_ssT"], K_primary_f_eeT=rk["f_eeT"])
            print(f"  {g:12s} |L0|/|Le| {dg['vac']:.3f} eps->deps {dg['F_e']:.4f} F_d {dg['F_d']:.4f} <T|L|de>/<d2e|L|de> {dg['T_over_d2e']:+.4f}"
                  f"  K-primary T: weight of d2eps_H {np.sin(phi)**2:.4f}, f_ssT {rk['f_ssT']:.4f}, f_eeT {rk['f_eeT']:.4f}   (H: {res['H']['f_ssT']:.4f}, {res['H']['f_eeT']:.4f})", flush=True)
        print(f"N={N}: vacuum-tuned alpha = {a_vac:.4f}")
        for a in np.round(np.linspace(-0.45, 0.15, 13), 3):
            res["scan"][float(a)] = d = diag(L0 + a * Nx)
            print(f"  alpha {a:+.3f}: |L0|/|Le| {d['vac']:.3f}  eps->deps {d['F_e']:.4f}  dsig->d2sig {d['F_ds']:.4f}  F_d {d['F_d']:.4f}  <T|L|de>/<d2e|L|de> {d['T_over_d2e']:+.4f}")
        json.dump(res, open(os.path.join(HERE, f"audit_C_alpha_scan_N{N}.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_desc_model():
    """Descendant-projected stress tensor with scheme F, for the four Ising Hamiltonians (A, B, V2, MV).

Same pipeline as ../examples/ising_variants/desc_model.py (production for Table VIII and Fig. 1(b)), with scheme F added:
  |T_rec>   lowest reconstructed (L, Z2) = (2, +) state of D_rec;
  |T_proj>  lowest state of D_rec in that sector orthogonal to d_rec = P_(L=2) B_z |deps_rec>,
            B_z = K_{N/2}^(1), the hemisphere vector operator (ope_desc.dipole_blocks);
  |T_sel>   combination of T_H and d2eps_H with <deps_H|K^app|T_sel> = 0 (desc_model.py);
  'oracle'  lowest state of D_rec orthogonal to the exact d2eps_H (diagnostic only).
Schemes: C, G (caps N/2-2..N/2, dense production caps) and F_p{pmin} = avg(K_{l_F} - K_{N-l_F}) / Vhat(l_F),
l_F = N/2 - 1, both caps in low-rank form at floor pmin (fm_drec.py).
Checks printed and stored:
  C, G projected  vs  production (model A: ../data/ope_desc_N{N}.json 'hemi'; others: out/{M}_N{N}_desc.json);
  F unprojected   vs  fm_drec.py output (data/fm_[M_]N{N}_p{pmin}.json);
  low-rank cap l_F vs dense production cap at pmin = 1e-14.
Even N only (the generator needs the hemisphere cap).

usage: .venv/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_desc_model.py MODEL N [pmins=1e-10,1e-14,1e-18]
       -> full_modular/data/fm_desc_{MODEL}_N{N}.json

[research file: eb_drec/full_modular/fm_desc_model.py]
    """
    import os, sys, json, time, resource
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_desc_model.py')))
    EB = os.path.dirname(HERE)
    IV = os.path.join(EB, "examples", "ising_variants")
    sys.path.insert(0, HERE); sys.path.insert(0, EB); sys.path.insert(0, IV); sys.path.insert(0, os.path.dirname(EB))
    O = bootstrap.ope_gs()   # was: import ope_gs as O
    M = bootstrap.ope_mixing()   # was: import ope_mixing as M
    _ope_desc = globals()['ope_desc'](); dipole_blocks, ratios, lowest_orth = _ope_desc.dipole_blocks, _ope_desc.ratios, _ope_desc.lowest_orth   # was: from ope_desc import dipole_blocks, ratios, lowest_orth
    FM = bootstrap.fm_drec()   # was: import fm_drec as FM
    _drec = bootstrap.drec(); VL, HF = _drec.VL, _drec.HF   # was: from drec import VL, HF


    def project(B, D, Lam, ctx):
        """Unprojected, projected and oracle T for the trial-space matrix D."""
        L, z2, P, V = B["L"], B["z2"], B["P"], B["V"]
        sp, vH, j_d2e, TK = ctx["sp"], ctx["vH"], ctx["j_d2e"], ctx["TK"]
        ev, U = FM.diag_sectors(D, L, z2, P); Phi = V @ U; ir = M.picks(L, z2, P, ev)
        i_de = [i for i in np.argsort(ev) if L[i] == 1 and z2[i] == 1][0]
        iiT = np.nonzero((L == 2) & (z2 == 1) & (P == P[ir["T"]]))[0]
        base = {k: Phi[:, ir[k]] for k in ("0", "s", "e", "T")}
        info = lambda vT: dict(F_T=float((vH["T"] @ vT) ** 2), w_d2e=float((sp.vectors[:, j_d2e] @ vT) ** 2),
                               F_Tsel=float((TK @ vT) ** 2))
        row = {"old": dict(ratios(base, B["ops"]), **info(base["T"]))}
        d = Lam @ U[:, i_de]; dT = d[iiT] / np.linalg.norm(d[iiT])
        t, _ = lowest_orth(D[np.ix_(iiT, iiT)], dT); vT = V[:, iiT] @ t
        row["hemi"] = dict(ratios(dict(base, T=vT), B["ops"]), **info(vT),
                           F_d_vs_d2eH=float(((V[:, iiT] @ dT) @ sp.vectors[:, j_d2e]) ** 2),
                           F_deps_vs_H=float((Phi[:, i_de] @ sp.vectors[:, ctx["j_de"]]) ** 2))
        do = V[:, iiT].T @ sp.vectors[:, j_d2e]; do /= np.linalg.norm(do)
        t, _ = lowest_orth(D[np.ix_(iiT, iiT)], do); vT = V[:, iiT] @ t
        row["oracle"] = dict(ratios(dict(base, T=vT), B["ops"]), **info(vT))
        # overlap of the unprojected T with the descendant direction d (how much the projection removes)
        row["old"]["T_dot_d"] = float((U[iiT, ir["T"]] @ dT) ** 2)
        return row


    def main():
        name, N = sys.argv[1], int(sys.argv[2]); t0 = time.time()
        assert N % 2 == 0, "even N only"
        pmins = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1e-10,1e-14,1e-18").split(",")]
        rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
        log = lambda m: print(f"[{time.time()-t0:6.0f}s {rss():5.2f}GB] {m}", flush=True)
        if name == "A":
            Vl, hf = VL, HF
        else:
            models = globals()['models']()   # was: import models
            Vl, hf = models.get(name, N)
        O.VL, O.HF = Vl, hf                                     # ope_gs.build reads these module globals
        B = O.build(N, "xz", 30, lambda m: None); h = N // 2; lF = h - 1
        B.update(N=N, t0=t0, caps=[lF, N - lF])
        log(f"{name} N={N}: Vl={tuple(round(x, 4) for x in Vl)} h={hf}, basis {B['n']}")
        sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
        iH = M.picks(LH, ZH, PH, EH); E0, ET = EH[iH["0"]], EH[iH["T"]]; DH = 3 * (EH - E0) / (ET - E0)
        V = B["V"]
        hst = lambda l, z, d0: min([j for j in range(len(EH)) if LH[j] == l and ZH[j] == z], key=lambda j: abs(DH[j] - d0))
        j_de, j_d2e = hst(1, 1, 2.41), hst(2, 1, 3.41)
        Lam = dipole_blocks(B, h)
        vH = {k: sp.vectors[:, iH[k]] for k in iH}; cH = V.T @ sp.vectors
        kT = (cH[:, j_de] @ Lam @ cH[:, iH["T"]]) * (1 - DH[j_de] + DH[iH["T"]]) / 2
        kd = (cH[:, j_de] @ Lam @ cH[:, j_d2e]) * (1 - DH[j_de] + DH[j_d2e]) / 2; phi = np.arctan2(-kT, kd)
        TK = np.cos(phi) * vH["T"] + np.sin(phi) * sp.vectors[:, j_d2e]
        ctx = dict(sp=sp, vH=vH, j_de=j_de, j_d2e=j_d2e, TK=TK)
        out = {"model": name, "N": N, "Vl": list(Vl), "h": hf, "lF": lF, "Vhat": FM.geo_hat(lF, N)["V"],
               "DH_de": float(DH[j_de]), "DH_d2e": float(DH[j_d2e]), "H": ratios(vH, B["ops"]),
               "T_sel": dict(ratios(dict(vH, T=TK), B["ops"]), w_d2e=float(np.sin(phi) ** 2))}
        log(f"hemisphere generator and T_sel done; D_H(deps) {DH[j_de]:.3f}, D_H(d2eps) {DH[j_d2e]:.3f}")
        for key, scheme in (("C", "grow_C"), ("G", "grow_G")):
            cc, cd = O.combos_for(N)[scheme]
            out[key] = project(B, sum(w * B["kb"][x] for x, w in zip(cc, O.lam(cc, N, cd))), Lam, ctx)
        VH = out["Vhat"]
        for p in pmins:
            kb, _ = FM.build_caps(B, p, log=lambda m: None)
            if abs(p - 1e-14) < 1e-20:
                out["check_lowrank_cap"] = float(np.linalg.norm(kb[lF] - B["kb"][lF]) / np.linalg.norm(B["kb"][lF]))
            out[f"F_p{p:g}"] = project(B, (kb[lF] - kb[N - lF]) / VH, Lam, ctx)
            log(f"scheme F at pmin {p:g} done")
        # checks against production and the unprojected scheme-F runs
        if name == "A":
            ref = json.load(open(os.path.join(EB, "data", f"ope_desc_N{N}.json")))
            refp = {"C": ref["grow_C"]["hemi"], "G": ref["grow_G"]["hemi"]}
        else:
            p_ = os.path.join(IV, "out", f"{name}_N{N}_desc.json")
            refp = {k: json.load(open(p_))[k]["hemi"] for k in ("C", "G")} if os.path.exists(p_) else {}
        out["check_proj"] = {k: max(abs(out[k]["hemi"][q] - refp[k][q]) for q in ("f_ssT", "f_eeT")) for k in refp}
        out["check_F_old"] = {}
        for p in pmins:
            tag = "" if name == "A" else f"{name}_"
            f_ = os.path.join(HERE, "data", f"fm_{tag}N{N}_p{p:g}.json")
            if os.path.exists(f_):
                r = json.load(open(f_))[f"F{lF}"]["ope"]
                out["check_F_old"][f"{p:g}"] = max(abs(abs(r[q]) - out[f"F_p{p:g}"]["old"][q]) for q in ("f_ssT", "f_eeT"))
        print(f"\n=== {name} N={N}, l_F={lF}; checks: low-rank cap {out.get('check_lowrank_cap', float('nan')):.1e}, "
              f"C/G projected vs production {out['check_proj']}, F unprojected vs fm_drec {out['check_F_old']}")
        print(f"  {'':10s} {'f_ssT':>7s} {'f_eeT':>7s} {'F_T':>7s} {'w(d2e)':>7s} {'F(Tsel)':>7s}")
        print(f"  {'H':10s} {out['H']['f_ssT']:7.4f} {out['H']['f_eeT']:7.4f}")
        print(f"  {'T_sel':10s} {out['T_sel']['f_ssT']:7.4f} {out['T_sel']['f_eeT']:7.4f} {'':7s} {out['T_sel']['w_d2e']:7.4f}")
        for key in ["C", "G"] + [f"F_p{p:g}" for p in pmins]:
            for k in ("old", "hemi", "oracle"):
                r = out[key][k]
                extra = f"  F(d,d2eH) {r['F_d_vs_d2eH']:.4f}" if k == "hemi" else (f"  |<T|d>|^2 {r['T_dot_d']:.4f}" if k == "old" else "")
                print(f"  {key + ' ' + k:10s} {r['f_ssT']:7.4f} {r['f_eeT']:7.4f} {r['F_T']:7.4f} {r['w_d2e']:7.4f} {r['F_Tsel']:7.4f}{extra}")
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        json.dump(out, open(os.path.join(HERE, "data", f"fm_desc_{name}_N{N}.json"), "w"), indent=1, default=float)
        log("saved")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def models():
    """Microscopic Ising Hamiltonians used in this folder: name -> (Vl(N), h).

A    : the letter's model, (V0, V1, h) = (4.75, 1, 3.16) (Zhu et al. 2210.13482).
MV   : matrix-vector / Gaussian form factor model of 2611.12071, original-model row xi = 1.2 of their Table 3
       (g0, g1) = (3.12263, 0.87209), h = 1, R^2 = N; pseudopotentials from mv_pseudo.py (N-dependent, V_l for all l),
       multiplied by 3.16 together with h so that h = 3.16 (overall scale only).  Not retuned.
Others are added by tune.py results (fixed V_l, h tuned by the spectral cost).

[research file: eb_drec/examples/ising_variants/models.py]
    """
    import os, json
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/models.py')))
    _MV = None


    def mv_V(N, row="xi1.2"):
        global _MV
        if _MV is None:
            _MV = json.load(open(os.path.join(HERE, "mv_pseudo.json")))
        return tuple(3.16 * x for x in _MV[row][str(N)])


    TUNED = os.path.join(HERE, "tuned.json")


    def get(name, N):
        if "@" in name:                       # e.g. "A@3.30": model A's pseudopotentials with h overridden (detuning check)
            base, hh = name.split("@"); return get(base, N)[0], float(hh)
        if name == "A":
            return (4.75, 1.0), 3.16
        if name == "MV":
            return mv_V(N), 3.16
        t = json.load(open(TUNED))[name]
        return tuple(t["Vl"]), float(t["h"])
    return namespace(locals(), globals())


@section
def mv_pseudo():
    """Haldane pseudopotentials of the matrix-vector (Gaussian form-factor) Ising model, arXiv:2611.12071.

Their Eq. (2.24): V_{2s-L} = sum_k U_k (-1)^{2s+L} (2s+1) {L s s; k s s} F(k(k+1), s),
U_k = (g0/R^2)(2k+1) - (g1/R^4)(2k+1) k(k+1), R^2 = N, h = 1.
F_orig = (2s+1) (s k s; -s 0 s)^2 (LLL form factor, row "3j"); F_xi = exp(-xi k(k+1)/(2s)).
Check: row 3j (g0, g1) = (3.40160, 1.23267) at N = 16 must give V0 ~ 1.458, V1 ~ 0.3189, V_{l>=2} = 0.
usage: python mv_pseudo.py  -> mv_pseudo.json (V_l for N = 8..16, xi = 1.2 and 3j rows, h = 1)

[research file: eb_drec/examples/ising_variants/mv_pseudo.py]
    """
    import json, os
    from sympy import Rational, S
    from sympy.physics.wigner import wigner_6j, wigner_3j

    ROWS = {"3j": (None, 3.40160, 1.23267), "xi1.2": (1.2, 3.12263, 0.87209)}


    def pseudo(N, xi, g0, g1):
        s2 = N - 1; s = Rational(s2, 2); R2 = N
        import math
        U = [(g0 / R2) * (2 * k + 1) - (g1 / R2 ** 2) * (2 * k + 1) * k * (k + 1) for k in range(s2 + 1)]
        if xi is None:
            F = [float((2 * s + 1) * wigner_3j(s, k, s, -s, 0, s) ** 2) for k in range(s2 + 1)]
        else:
            F = [math.exp(-xi * k * (k + 1) / float(s2)) for k in range(s2 + 1)]   # 2s = N-1
        V = []
        for l in range(s2 + 1):
            L = s2 - l
            v = sum(U[k] * (-1) ** (s2 + L) * N * float(wigner_6j(L, s, s, k, s, s)) * F[k] for k in range(s2 + 1))
            V.append(v)
        return V

    def main():
        out = {}
        for name, (xi, g0, g1) in ROWS.items():
            out[name] = {}
            for N in range(8, 19, 2):
                V = pseudo(N, xi, g0, g1); out[name][N] = V
                print(name, N, " ".join(f"{x:.5f}" for x in V[:5]), flush=True)
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/mv_pseudo.py'))), "mv_pseudo.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def tune():
    """Spectral (conformality) cost and h tuning at fixed pseudopotentials.

cost(N, Vl, h) = rms over ten low levels (sigma, eps, d sigma, d eps, box sigma, d^2 sigma, d^2 eps, box eps, eps',
sigma_{mu nu}) of Delta_H - Delta_CFT, with Delta_T = 3 (lowest l=2, Z2+, P+).  Levels picked by (l, Z2, P, k).
usage: python -B tune.py scan  N  V0,V1[,V2..]  h1:h2:n      (coarse scan, prints)
       python -B tune.py tune  N  name V0,V1[,..] hlo hhi     (bounded Brent, writes tuned.json[name])

[research file: eb_drec/examples/ising_variants/tune.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/tune.py'))); FS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    sys.path.insert(0, FS)
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve
    LEV = [("sigma", 0, -1, 1, 0, 0.518149), ("eps", 0, 1, 1, 1, 1.412625), ("dsigma", 1, -1, 1, 0, 1.518149),
           ("deps", 1, 1, 1, 0, 2.412625), ("boxsigma", 0, -1, 1, 1, 2.518149), ("d2sigma", 2, -1, 1, 0, 2.518149),
           ("d2eps", 2, 1, 1, 1, 3.412625), ("boxeps", 0, 1, 1, 2, 3.412625), ("epsp", 0, 1, 1, 3, 3.82968),
           ("sigmamunu", 2, -1, 1, 1, 4.180305)]


    def levels(N, Vl, h, nev=36, sp_=None):
        if sp_ is None:
            sp_ = solve(N, Vl=Vl, h=h, nev=nev, verbose=False, full_threshold=3000)
        E, L, Z, P = sp_.energies, sp_.ell, sp_.z2, sp_.parity * int(sp_.parity[0])
        order = np.argsort(E)
        def pick(l, z, p, k):
            idx = [i for i in order if L[i] == l and Z[i] == z and P[i] == p]
            return idx[k] if len(idx) > k else None
        iT = pick(2, 1, 1, 0); E0 = E[order[0]]
        D = {"T": 3.0}
        for (nm, l, z, p, k, d) in LEV:
            i = pick(l, z, p, k); D[nm] = None if i is None else float(3 * (E[i] - E0) / (E[iT] - E0))
        return D


    def cost(D):
        r = [(D[nm] - d) for (nm, l, z, p, k, d) in LEV if D[nm] is not None]
        return float(np.sqrt(np.mean(np.square(r)))) if len(r) == len(LEV) else np.inf


    def main():
        mode, N = sys.argv[1], int(sys.argv[2])
        if mode == "scan":
            Vl = tuple(float(x) for x in sys.argv[3].split(",")); a, b, n = sys.argv[4].split(":")
            for h in np.linspace(float(a), float(b), int(n)):
                D = levels(N, Vl, h); print(f"N={N} V={Vl} h={h:.3f} cost={cost(D):.4f}  " +
                                             " ".join(f"{nm}={D[nm]:.3f}" for nm in ("sigma", "eps", "epsp", "sigmamunu")), flush=True)
        elif mode == "tune":
            from scipy.optimize import minimize_scalar
            name = sys.argv[3]; Vl = tuple(float(x) for x in sys.argv[4].split(",")); lo, hi = float(sys.argv[5]), float(sys.argv[6])
            t0 = time.time(); hist = []
            def f(h):
                c = cost(levels(N, Vl, h)); hist.append((float(h), c)); print(f"  h={h:.4f} cost={c:.5f}", flush=True); return c
            r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 2e-3})
            D = levels(N, Vl, r.x)
            path = os.path.join(HERE, "tuned.json"); T = json.load(open(path)) if os.path.exists(path) else {}
            T[name] = {"Vl": list(Vl), "h": round(float(r.x), 4), "N_tune": N, "cost": float(r.fun), "levels": D, "hist": hist}
            json.dump(T, open(path, "w"), indent=1); print(f"{name}: h*={r.x:.4f} cost={r.fun:.5f} ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def gs_scale_variants():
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
usage: python -B gs_scale.py N [l2max=2] [Lmax=2] [lmin=1] [lmax=N//2]   -> data/kbar_gsS_N{N}_l{l2max}.npz

[research file: eb_drec/examples/ising_variants/gs_scale.py]
    """
    import os, sys, time, types, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/gs_scale.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    VL, HF = (4.75, 1.0), 3.16   # (copied from ../../gs_scale.py; drec import removed)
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


    def build_basis(N, psi0, secs, l2max, Lmax, log, pvac=1, chans2="1xzy", record=None, extra_fn=None, gram_cut=1e-10):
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
        if extra_fn is not None:                      # (ising_variants) extra raw vectors, e.g. three-body
            extra_fn(add)
        Jp = build_jplus_fast(b0, secs[1])
        Vs, Ls, zs, ps = [], [], [], []
        for key in sorted(blocks):
            X = np.array(blocks[key]).T
            w, U = np.linalg.eigh(X.T @ X)
            k = w > gram_cut * w.max()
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
def extra_basis():
    """Trial-space enlargements beyond the letter's (one-body + two-body, j <= 2) space.

spec string, '+'-separated:
  3b:<flavors>:<jmax>   three-body states  sum CG CG n^a_{j1,-Q} [n^b_{j2 q2} n^c_{j3 q3}]_{J23,Q} |0>, coupled to L <= 2,
                        over multisets of channels (a,j) with flavor in <flavors> (subset of 1xzy, (1,0) excluded), j <= jmax.
  The raw vectors go through the same Z2/P split and per-(L,Z2,P) Gram orthonormalisation as the base space.

[research file: eb_drec/examples/ising_variants/extra_basis.py]
    """
    import itertools, numpy as np
    _fs_opsfast = fuzzy; build_density_mode_fast = _fs_opsfast.build_density_mode_fast   # was: from fs.opsfast import build_density_mode_fast
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j
    CH = {"1": np.eye(2), "x": np.array([[0., 1], [1, 0]]), "z": np.diag([1., -1]), "y": np.array([[0., 1], [-1, 0]])}


    def cg(j1, m1, j2, m2, J, M):
        return (-1) ** (j1 - j2 + M) * np.sqrt(2 * J + 1) * w3j(j1, j2, J, m1, m2, -M)


    def three_body_fn(N, psi0, secs, flavors, jmax, Lmax=2, log=print):
        chans = [(a, j) for j in range(jmax + 1) for a in flavors if not (a == "1" and j == 0)]
        cache = {}

        def op(a, j, q, Mf):                       # n^a_{j q}: sector Mf -> Mf + q
            k = (a, j, q, Mf)
            if k not in cache:
                cache[k] = build_density_mode_fast(secs[Mf], secs[Mf + q], j, q, CH[a])
            return cache[k]

        def fn(add):
            one = {}                                # n^c_{j3 q3}|0>
            for (c, j3) in chans:
                for q3 in range(-j3, j3 + 1):
                    one[(c, j3, q3)] = op(c, j3, q3, 0) @ psi0
            cnt = 0
            for i1, i2, i3 in itertools.combinations_with_replacement(range(len(chans)), 3):
                (a, j1), (b, j2), (c, j3) = chans[i3], chans[i2], chans[i1]   # a outermost
                for J23 in range(abs(j2 - j3), j2 + j3 + 1):
                    pair = {}
                    for Q in range(-min(J23, j1), min(J23, j1) + 1):
                        v = 0
                        for q3 in range(-j3, j3 + 1):
                            q2 = Q - q3
                            if abs(q2) > j2 or abs(q2 + q3) > 2: continue
                            cc = cg(j2, q2, j3, q3, J23, Q)
                            if abs(cc) < 1e-14: continue
                            v = v + cc * (op(b, j2, q2, q3) @ one[(c, j3, q3)])
                        if not np.isscalar(v): pair[Q] = v
                    for L in range(abs(j1 - J23), min(j1 + J23, Lmax) + 1):
                        st = 0
                        for Q, v in pair.items():
                            cc = cg(j1, -Q, J23, Q, L, 0)
                            if abs(cc) < 1e-14: continue
                            st = st + cc * (op(a, j1, -Q, Q) @ v)
                        if not np.isscalar(st):
                            add(st, L); cnt += 1
            log(f"  three-body {flavors} j<={jmax}: {cnt} raw states, {len(cache)} operators")
            cache.clear()
        return fn


    def make_extra_fn(spec, N, psi0, secs, log=print):
        fns = []
        for part in spec.split("+"):
            kind, *args = part.split(":")
            if kind == "3b":
                fns.append(three_body_fn(N, psi0, secs, args[0], int(args[1]), log=log))
            else:
                raise ValueError(part)
        def fn(add):
            for f in fns: f(add)
        return fn
    return namespace(locals(), globals())


@section
def run_model():
    """Letter pipeline (ground-state trial space, caps N/2-2..N/2, schemes C and G) for any Ising model in models.py.

Outputs, for H eigenstates and for D_rec states (C, G), at one N:
  * calibrated spectrum (Delta_T = 3) of labelled levels, picked by (l, Z2, P, k) sector order;
  * fidelities |<a_H|a_rec>|^2 of every labelled level and the best-overlap H partner of each rec level;
  * capture weights ||P_S a_H||^2 of the labelled H states in the trial space S;
  * OPE ratios: the letter's five plus the Hu-He-Zhu (2303.08844) catalog, with reconstructed vacuum (rec) and with
    the input ground state as vacuum (rec0: even states orthogonalised against |0>);
  * floor dependence (p_min = 1e-12, 1e-14, 1e-16) and sum |w|.
usage: python -B run_model.py MODEL N [nevH=50] [chans2=xz] [l2max=2] [extra=none]  -> out/<MODEL>_N<N>[tag].json

[research file: eb_drec/examples/ising_variants/run_model.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/run_model.py'))); FS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    sys.path.insert(0, HERE); sys.path.insert(0, FS)
    G = globals()['gs_scale_variants']()   # was: import gs_scale as G
    models = globals()['models']()   # was: import models
    _fs_spectrum = fuzzy; solve = _fs_spectrum.solve   # was: from fs.spectrum import solve
    _fs_fockfast = fuzzy; FastBasis = _fs_fockfast.FastBasis   # was: from fs.fockfast import FastBasis
    _fs_opsfast = fuzzy; build_density_mode_fast, build_jplus_fast = _fs_opsfast.build_density_mode_fast, _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_density_mode_fast, build_jplus_fast

    S15 = np.sqrt(15 / 8); ZM = np.diag([1., -1.]); XM = np.array([[0., 1.], [1., 0.]])
    # labelled levels: name, l, Z2, P, k (k-th in its sector, ascending), CFT dimension
    LEV = [("0", 0, 1, 1, 0, 0.0), ("sigma", 0, -1, 1, 0, 0.518149), ("eps", 0, 1, 1, 1, 1.412625),
           ("dsigma", 1, -1, 1, 0, 1.518149), ("deps", 1, 1, 1, 0, 2.412625), ("boxsigma", 0, -1, 1, 1, 2.518149),
           ("d2sigma", 2, -1, 1, 0, 2.518149), ("T", 2, 1, 1, 0, 3.0), ("d2eps", 2, 1, 1, 1, 3.412625),
           ("boxeps", 0, 1, 1, 2, 3.412625), ("epsp", 0, 1, 1, 3, 3.82968), ("sigmamunu", 2, -1, 1, 1, 4.180305),
           ("box2sigma", 0, -1, 1, 2, 4.518149), ("sigmap", 0, -1, 1, 3, 5.2906)]
    # reference values: bootstrap where it exists (conventions of 2303.08844), else None
    REF = {"f_sse": 1.0519, "f_sse[nx]": 1.0519, "f_eee": 1.5324, "f_ssT": 0.3261, "f_eeT": 0.8892,
           "f_sse'": 0.0530, "f_eee'": 1.5360, "f_s'se": 0.0572, "f_s'se[nx]": 0.0572, "f_s'se'": None, "f_s'es'": None,
           "f_s'sT": 0.0, "f_TeT": None, "f_esS": 0.3892, "f_e'sS": None}
    HHZ = {"f_sse": 1.0539, "f_eee": 1.5441, "f_sse'": 0.0529, "f_eee'": 1.566, "f_s'se": 0.0515, "f_s'se'": 1.294,
           "f_s'es'": 2.98, "f_ssT": 0.3248, "f_s'sT": 0.00007, "f_eeT": 0.8951, "f_TeT": 0.8658, "f_esS": 0.400,
           "f_e'sS": 0.18256}


    def geo(l, n):
        c = 1 - 2 * l / n; s = np.sqrt(1 - c * c)
        return dict(V=(np.pi / 2) * (1 - c) ** 2 / s, dA=2 * np.pi * s, C=2 * np.pi * c, G=2 * np.pi * c * c / s)


    def lam(caps, n, conds):
        Gm = np.array([[geo(l, n)[k] for l in caps] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(Gm, r)


    def picks(L, Z, P, order):
        out = {}
        srt = np.argsort(order)
        for (nm, l, z, p, k, d) in LEV:
            idx = [i for i in srt if L[i] == l and Z[i] == z and P[i] == p]
            out[nm] = int(idx[k]) if len(idx) > k else None
        return out


    def ope(vecs, pk, ops, vac=None):
        """All ratios.  vecs columns; pk: name -> column.  vac: replace the vacuum by this vector (even states
        orthogonalised against it).  Phases: <0|n^z_00|s> > 0, <0|n^x_00|e> > 0, <0|n^x_20|T> > 0; magnitudes reported."""
        v = {k: vecs[:, i].copy() for k, i in pk.items() if i is not None}
        if vac is not None:
            v["0"] = vac.copy()
            for k in ("eps", "boxeps", "epsp"):
                if k in v:
                    w = v[k] - (vac @ v[k]) * vac; v[k] = w / np.linalg.norm(w)
        me = lambda a, op, b: float(v[a] @ (ops[op] @ v[b]))
        for k, op, ref in (("sigma", "z0", "0"), ("eps", "x0", "0"), ("T", "x2", "0")):
            if me(ref, op, k) < 0: v[k] *= -1
        zs, xe, x00 = me("0", "z0", "sigma"), me("0", "x0", "eps"), me("0", "x0", "0")
        has = lambda *ks: all(k in v for k in ks)
        f = {"f_sse": me("sigma", "z0", "eps") / zs,
             "f_sse[nx]": (me("sigma", "x0", "sigma") - x00) / xe,
             "f_eee": (me("eps", "x0", "eps") - x00) / xe,
             "f_ssT": S15 * me("sigma", "z2", "T") / zs,
             "f_eeT": S15 * me("eps", "x2", "T") / xe,
             "f_TeT": (me("T", "x0", "T") - x00) / xe}
        if has("epsp"):
            f["f_sse'"] = me("sigma", "z0", "epsp") / zs; f["f_eee'"] = me("eps", "x0", "epsp") / xe
        if has("sigmap"):
            f["f_s'se"] = me("sigmap", "z0", "eps") / zs; f["f_s'se[nx]"] = me("sigmap", "x0", "sigma") / xe
            f["f_s'es'"] = (me("sigmap", "x0", "sigmap") - x00) / xe; f["f_s'sT"] = S15 * me("sigmap", "z2", "T") / zs
            if has("epsp"):
                f["f_s'se'"] = me("sigmap", "z0", "epsp") / zs
        if has("sigmamunu"):
            f["f_esS"] = S15 * me("eps", "z2", "sigmamunu") / zs
            if has("epsp"):
                f["f_e'sS"] = S15 * me("epsp", "z2", "sigmamunu") / zs
        return {k: abs(x) for k, x in f.items()}


    CACHE = os.environ.get("IV_CACHE", fuzzy.work_file("eb_drec/examples/ising_variants/Hcache"))   # was: a scratch folder of the research machine
    GRAM_CUT = float(os.environ.get("IV_GRAMCUT", "1e-10"))


    def solve_cached(N, model, Vl, h, nevH):
        """H eigenpairs (comparison only), cached on disk because N = 14 ED dominates the cost."""
        import types
        os.makedirs(CACHE, exist_ok=True); path = os.path.join(CACHE, f"H_{model}_N{N}_nev{nevH}.npz")
        if os.path.exists(path):
            d = np.load(path); sp_ = types.SimpleNamespace(**{k: d[k] for k in d.files})
            assert np.allclose(sp_.Vl, Vl) and float(sp_.h) == h
            sp_.basis = FastBasis((N - 1) / 2, N, N * (N - 1) // 2); return sp_
        sp_ = solve(N, Vl=Vl, h=h, nev=nevH, verbose=False, full_threshold=3000)
        np.savez(path, energies=sp_.energies, ell=sp_.ell, z2=sp_.z2, parity=sp_.parity, ell_res=sp_.ell_res,
                 z2_res=sp_.z2_res, parity_res=sp_.parity_res, vectors=sp_.vectors, Vl=np.array(Vl), h=h)
        return sp_


    def build(N, model, nevH=50, ch2="xz", l2max=2, extra="none", floors=(1e-14,), log=print):
        Vl, h = models.get(model, N)
        s = (N - 1) / 2; M0 = N * (N - 1) // 2; t0 = time.time()
        sp_ = solve_cached(N, model, Vl, h, nevH)
        pvac = int(sp_.parity[0]); b0 = sp_.basis; psi0 = sp_.vectors[:, 0].copy()
        log(f"{model} N={N}: Vl={tuple(round(x, 4) for x in Vl[:4])} h={h} solve nev={nevH} ({time.time()-t0:.0f}s)")
        secs = {0: b0}
        for m in range(1, max(l2max, 2) + 1):
            secs[m] = FastBasis(s, N, M0 + m); secs[-m] = FastBasis(s, N, M0 - m)
        efn = None
        if extra != "none":
            extra_basis = globals()['extra_basis']()   # was: import extra_basis
            efn = extra_basis.make_extra_fn(extra, N, psi0, secs, log)
        V, L, z2, P = G.build_basis(N, psi0, secs, l2max, 2, lambda m: None, pvac, chans2=ch2, extra_fn=efn, gram_cut=GRAM_CUT)
        n = V.shape[1]
        hc = N // 2; caps = [hc - 2, hc - 1, hc]
        log(f"  basis {n} ({time.time()-t0:.0f}s)")
        kbf = {}
        for fl in floors:
            G.FLOOR = fl
            Kb = {c: G.cap_K_blocks(psi0, G.block_index(b0.states, N, c, G.a_keys(c)))[0] for c in caps}
            tot = {c: np.zeros((n, n)) for c in caps}
            ix = np.arange(n); Vm = V
            for m in range(0, 3):
                if m > 0:
                    keep = np.nonzero(L[ix] >= m)[0]; Jp = build_jplus_fast(secs[m - 1], secs[m]); Ls = L[ix[keep]]
                    Vm = (Jp @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - (m - 1) * m)[None, :]; ix = ix[keep]; del Jp
                for c in caps:
                    Gm = G.gram_K(Vm, G.block_index(secs[m].states, N, c, G.a_keys(c)), Kb[c], None)
                    if m > 0:
                        p = P[ix]; Gm = Gm * (1 + p[:, None] * p[None, :])
                    tot[c][np.ix_(ix, ix)] += Gm
            del Vm
            kbf[fl] = {c: (lambda t: (t + t.T) / 2)(tot[c] * (L[:, None] == L[None, :]) / (2 * L[:, None] + 1)) for c in caps}
            log(f"  caps {caps} floor {fl:g} ({time.time()-t0:.0f}s)")
        G.FLOOR = 1e-14
        ops = {"z0": build_density_mode_fast(b0, b0, 0, 0, ZM), "x0": build_density_mode_fast(b0, b0, 0, 0, XM),
               "z2": build_density_mode_fast(b0, b0, 2, 0, ZM), "x2": build_density_mode_fast(b0, b0, 2, 0, XM)}
        return dict(N=N, model=model, Vl=list(Vl), h=h, sp=sp_, V=V, L=L, z2=z2, P=P, kbf=kbf, caps=caps, ops=ops,
                    pvac=pvac, n=n, psi0=psi0)


    def rec_states(B, conds, floor=1e-14):
        L, z2, P, n = B["L"], B["z2"], B["P"], B["n"]; kb = B["kbf"][floor]; cc = B["caps"]
        w = lam(cc, B["N"], conds); D = sum(wi * kb[x] for x, wi in zip(cc, w))
        ev = np.zeros(n); U = np.zeros((n, n))
        for key in set(zip(L.tolist(), z2.tolist(), P.tolist())):
            ii = np.nonzero((L == key[0]) & (z2 == key[1]) & (P == key[2]))[0]
            e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
        return ev, U, w


    def calib(order, pk):
        e0, eT = order[pk["0"]], order[pk["T"]]
        return {k: (None if i is None else float(3 * (order[i] - e0) / (eT - e0))) for k, i in pk.items()}, float(eT - e0)


    def analyse(B, log=print):
        sp_ = B["sp"]; LH, ZH, PH, EH = sp_.ell, sp_.z2, sp_.parity * B["pvac"], sp_.energies; VH = sp_.vectors
        pH = picks(LH, ZH, PH, EH); DH, _ = calib(EH, pH)
        res = {"N": B["N"], "model": B["model"], "Vl": B["Vl"], "h": B["h"], "basis": B["n"], "caps": B["caps"],
               "sectors": {f"{l},{z},{p}": int(np.sum((B['L'] == l) & (B['z2'] == z) & (B['P'] == p)))
                           for (l, z, p) in sorted(set(zip(B['L'].tolist(), B['z2'].tolist(), B['P'].tolist())))}}
        res["H"] = {"Delta": DH, "ope": ope(VH, pH, B["ops"]), "labels_res": {k: (None if i is None else
                    [float(sp_.ell_res[i]), float(sp_.z2_res[i]), float(sp_.parity_res[i])]) for k, i in pH.items()}}
        cov = B["V"].T @ VH                                  # trial-space components of the H states
        res["capture"] = {k: (None if i is None else float(np.sum(cov[:, i] ** 2))) for k, i in pH.items()}
        psi0 = B["psi0"]
        for sch, conds in (("C", ("V", "dA", "C")), ("G", ("V", "dA", "G"))):
            out = {}
            for fl in B["kbf"]:
                ev, U, w = rec_states(B, conds, fl)
                Phi = B["V"] @ U
                pR = picks(B["L"], B["z2"], B["P"], ev)
                Dr, scale = calib(ev, pR)
                row = {"Delta": Dr, "uncal_T": scale, "w": list(map(float, w)), "sum_abs_w": float(np.abs(w).sum())}
                row["ope"] = ope(Phi, pR, B["ops"])
                if fl == 1e-14:
                    row["ope"] = ope(Phi, pR, B["ops"]); row["ope_vac0"] = ope(Phi, pR, B["ops"], vac=psi0)
                    ov = VH.T @ Phi                              # <a_H | b_rec>
                    row["fid"] = {k: (None if (pR[k] is None or pH[k] is None) else float(ov[pH[k], pR[k]] ** 2)) for k in pR}
                    best = {}
                    for k, j in pR.items():
                        if j is None: continue
                        col = ov[:, j] ** 2; o = np.argsort(-col)[:3]
                        best[k] = [[float(col[i]), float(3 * (EH[i] - EH[pH['0']]) / (EH[pH['T']] - EH[pH['0']])),
                                    int(LH[i]), int(ZH[i]), int(PH[i])] for i in o]
                    row["best_H"] = best
                    row["ovlab"] = {k: {kh: float(ov[pH[kh], j] ** 2) for kh in pH if pH[kh] is not None}
                                    for k, j in pR.items() if j is not None}
                    # mixed: H states with one state replaced by its rec counterpart (attribution of the T channels)
                    for k in ("sigma", "eps", "T"):
                        Psi = VH.copy(); Psi[:, pH[k]] = Phi[:, pR[k]]
                        row[f"ope_swap_{k}"] = ope(Psi, pH, B["ops"])
                out[f"{fl:g}"] = row
            res[sch] = out
        return res


    def main():
        a = sys.argv[1:]
        model, N = a[0], int(a[1]); nevH = int(a[2]) if len(a) > 2 else 50
        ch2 = a[3] if len(a) > 3 else "xz"; l2max = int(a[4]) if len(a) > 4 else 2; extra = a[5] if len(a) > 5 else "none"
        t0 = time.time(); log = lambda m: print(m, flush=True)
        B = build(N, model, nevH, ch2, l2max, extra, floors=(1e-12, 1e-14, 1e-16), log=log)
        res = analyse(B, log)
        tag = ("" if ch2 == "xz" else f"_{ch2}") + ("" if l2max == 2 else f"_l{l2max}") + ("" if extra == "none" else
               "_" + extra.replace(":", "")) + ("" if GRAM_CUT == 1e-10 else f"_g{GRAM_CUT:g}")
        os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
        path = os.path.join(HERE, "out", f"{model}_N{N}{tag}.json"); json.dump(res, open(path, "w"), indent=1)
        keys = ["f_sse", "f_sse[nx]", "f_eee", "f_ssT", "f_eeT"]
        log(f"{'':6s} " + " ".join(f"{k:>10s}" for k in keys))
        for nm, o in (("H", res["H"]["ope"]), ("C", res["C"]["1e-14"]["ope"]), ("G", res["G"]["1e-14"]["ope"])):
            log(f"{nm:6s} " + " ".join(f"{o[k]:10.4f}" for k in keys))
        log("Delta H  " + " ".join(f"{k}={v:.3f}" for k, v in res["H"]["Delta"].items() if v is not None))
        log("Delta C  " + " ".join(f"{k}={v:.3f}" for k, v in res["C"]["1e-14"]["Delta"].items() if v is not None))
        log("capture  " + " ".join(f"{k}={v:.4f}" for k, v in res["capture"].items() if v is not None))
        log(f"done {time.time()-t0:.0f}s -> {os.path.relpath(path, HERE)}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def desc_model():
    """Descendant-projected stress tensor for the four Ising Hamiltonians of the Letter (App. C 2, Table VIII).

Runs the model-A pipeline (ope_gs.build, ope_desc.dipole_blocks / ratios / lowest_orth) with the pseudopotentials and
field of models.get(MODEL, N), so model A reproduces data/ope_desc_N{N}.json and open_items/audit_C_alpha_scan_N{N}.json.
Letter notation:
  |T_rec>  lowest reconstructed (L, Z2) = (2, +) state;  |T_proj> lowest one orthogonal to d_rec = P_(L=2) B_z|deps_rec>,
  B_z = K_{N/2}^(1), the hemisphere vector operator (ope_desc 'hemi');
  |T_sel>  combination of T_H and d2eps_H with <deps_H|K^app|T_sel> = 0, K^app_ij = (1 - D_i + D_j)(B_z)_ij / 2, H gaps
           calibrated by Delta_T = 3, H states taken through their components in the trial space (as audit_C_alpha_scan);
  schemes C, G = grow_C, grow_G (caps N/2-2..N/2).
Check: the unprojected estimators equal out/{MODEL}_N{N}.json (run_model.py, floor 1e-14), printed as 'check'.
usage: python -B desc_model.py MODEL N   -> out/{MODEL}_N{N}_desc.json

[research file: eb_drec/examples/ising_variants/desc_model.py]
    """
    import os, sys, json, time, resource
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/desc_model.py'))); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
    sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(ROOT))
    models = globals()['models']()   # was: import models
    O = bootstrap.ope_gs()   # was: import ope_gs as O
    M = bootstrap.ope_mixing()   # was: import ope_mixing as M
    _ope_desc = globals()['ope_desc'](); dipole_blocks, ratios, lowest_orth = _ope_desc.dipole_blocks, _ope_desc.ratios, _ope_desc.lowest_orth   # was: from ope_desc import dipole_blocks, ratios, lowest_orth


    def main():
        name, N = sys.argv[1], int(sys.argv[2]); t0 = time.time()
        rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
        log = lambda m: print(f"[{time.time()-t0:6.0f}s {rss():5.2f}GB] {m}", flush=True)
        Vl, hf = models.get(name, N)
        O.VL, O.HF = Vl, hf                                   # ope_gs.build reads these module globals
        B = O.build(N, "xz", 30, lambda m: None); B["N"] = N; h = N // 2
        log(f"{name} N={N}: Vl={tuple(round(x, 4) for x in Vl)} h={hf}, basis {B['n']}")
        sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
        iH = M.picks(LH, ZH, PH, EH); E0, ET = EH[iH["0"]], EH[iH["T"]]; DH = 3 * (EH - E0) / (ET - E0)
        L, z2, P, V = B["L"], B["z2"], B["P"], B["V"]
        hst = lambda l, z, d0: min([j for j in range(len(EH)) if LH[j] == l and ZH[j] == z], key=lambda j: abs(DH[j] - d0))
        j_de, j_d2e = hst(1, 1, 2.41), hst(2, 1, 3.41)
        Lam = dipole_blocks(B, h)
        log(f"hemisphere dipole done; D_H(deps) = {DH[j_de]:.3f}, D_H(d2eps) = {DH[j_d2e]:.3f}")
        vH = {k: sp.vectors[:, iH[k]] for k in iH}; cH = V.T @ sp.vectors
        out = {"model": name, "N": N, "Vl": list(Vl), "h": hf, "DH_de": float(DH[j_de]), "DH_d2e": float(DH[j_d2e]),
               "H": ratios(vH, B["ops"])}
        # T_sel (K-primary, components in B), as open_items/audit_C_alpha_scan.py with the hemisphere generator
        kT = (cH[:, j_de] @ Lam @ cH[:, iH["T"]]) * (1 - DH[j_de] + DH[iH["T"]]) / 2
        kd = (cH[:, j_de] @ Lam @ cH[:, j_d2e]) * (1 - DH[j_de] + DH[j_d2e]) / 2; phi = np.arctan2(-kT, kd)
        TK = np.cos(phi) * vH["T"] + np.sin(phi) * sp.vectors[:, j_d2e]
        out["T_sel"] = dict(ratios(dict(vH, T=TK), B["ops"]), w_d2e=float(np.sin(phi) ** 2))
        ref = json.load(open(os.path.join(HERE, "out", f"{name}_N{N}.json")))
        for scheme, key in (("grow_C", "C"), ("grow_G", "G")):
            cc, cd = O.combos_for(N)[scheme]
            ev, Phi = O.rec_states(B, cc, cd); ir = M.picks(L, z2, P, ev)
            Dfull = sum(wi * B["kb"][x] for x, wi in zip(cc, O.lam(cc, N, cd)))
            coords = V.T @ Phi
            i_de = [i for i in np.argsort(ev) if L[i] == 1 and z2[i] == 1][0]
            iiT = np.nonzero((L == 2) & (z2 == 1) & (P == P[ir["T"]]))[0]
            base = {k: Phi[:, ir[k]] for k in ("0", "s", "e", "T")}
            row = {"old": dict(ratios(base, B["ops"]), F_T=float((vH["T"] @ base["T"]) ** 2),
                               w_d2e=float((sp.vectors[:, j_d2e] @ base["T"]) ** 2))}
            d = Lam @ coords[:, i_de]; dT = d[iiT] / np.linalg.norm(d[iiT])
            t, _ = lowest_orth(Dfull[np.ix_(iiT, iiT)], dT); vT = V[:, iiT] @ t
            row["hemi"] = dict(ratios(dict(base, T=vT), B["ops"]), F_T=float((vH["T"] @ vT) ** 2),
                               w_d2e=float((sp.vectors[:, j_d2e] @ vT) ** 2),
                               F_d_vs_d2eH=float(((V[:, iiT] @ dT) @ sp.vectors[:, j_d2e]) ** 2),
                               F_Tsel=float((TK @ vT) ** 2))
            row["check"] = {k: ref[key]["1e-14"]["ope"][k] for k in ("f_ssT", "f_eeT")}
            out[key] = row
        out["check_H"] = {k: ref["H"]["ope"][k] for k in ("f_ssT", "f_eeT")}
        print(f"\n=== {name} N={N}   (this run / run_model.py)")
        print(f"  H      f_ssT {out['H']['f_ssT']:.4f}/{out['check_H']['f_ssT']:.4f}  f_eeT {out['H']['f_eeT']:.4f}/{out['check_H']['f_eeT']:.4f}")
        print(f"  T_sel  f_ssT {out['T_sel']['f_ssT']:.4f}  f_eeT {out['T_sel']['f_eeT']:.4f}  w(d2e) {out['T_sel']['w_d2e']:.4f}")
        for key in ("C", "G"):
            r = out[key]
            print(f"  {key} old  f_ssT {r['old']['f_ssT']:.4f}/{r['check']['f_ssT']:.4f}  f_eeT {r['old']['f_eeT']:.4f}/{r['check']['f_eeT']:.4f}"
                  f"  F_T {r['old']['F_T']:.4f} w {r['old']['w_d2e']:.4f}")
            print(f"  {key} proj f_ssT {r['hemi']['f_ssT']:.4f}  f_eeT {r['hemi']['f_eeT']:.4f}  F_T {r['hemi']['F_T']:.4f} w {r['hemi']['w_d2e']:.4f}"
                  f"  F(d,d2eH) {r['hemi']['F_d_vs_d2eH']:.4f}  F(T_sel) {r['hemi']['F_Tsel']:.4f}")
        json.dump(out, open(os.path.join(HERE, "out", f"{name}_N{N}_desc.json"), "w"), indent=1, default=float)
        log("saved")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def admix():
    """Admixtures of nearby H states in the reconstructed states, and the implied D_rec error matrix elements.

First-order mixing: |i_rec> = |i> + sum_j m_ji/(Delta_i - Delta_j) |j>, so |m_ji| ~ sqrt(w_j) |Delta_i - Delta_j|
(H dimensions, Delta_T = 3).  If |m| is model-independent while w is not, the model dependence of an OPE discrepancy
comes from the H level spacing (a property of the microscopic model) and not from the reconstruction.
usage: python admix.py [N ...]   -> prints markdown; admix.json

[research file: eb_drec/examples/ising_variants/admix.py]
    """
    import os, sys, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/admix.py')))
    PAIRS = [("T", "d2eps"), ("sigma", "boxsigma"), ("eps", "boxeps"), ("eps", "epsp"), ("epsp", "boxeps"),
             ("sigmamunu", "d2sigma"), ("sigmap", "box2sigma")]


    def main():
        Ns = [int(x) for x in sys.argv[1:]] or [10, 12, 14]
        out = {}; lines = ["| N | model | scheme | " + " | ".join(f"w({b}→{a}) / m" for a, b in PAIRS) + " |",
                           "|" + "---|" * (3 + len(PAIRS))]
        for N in Ns:
            for m in ("A", "B", "V2", "MV"):
                p = os.path.join(HERE, "out", f"{m}_N{N}.json")
                if not os.path.exists(p): continue
                r = json.load(open(p)); DH = r["H"]["Delta"]
                for s in ("C", "G"):
                    ov = r[s]["1e-14"].get("ovlab")
                    if ov is None: continue
                    cells = []
                    for a, b in PAIRS:
                        if a not in ov or b not in ov[a] or DH.get(a) is None or DH.get(b) is None:
                            cells.append("—"); continue
                        w = ov[a][b]; mm = np.sqrt(w) * abs(DH[a] - DH[b])
                        out[f"{N}/{m}/{s}/{a}<-{b}"] = {"w": w, "gap": DH[b] - DH[a], "m": mm}
                        cells.append(f"{w:.4f} / {mm:.3f}")
                    lines.append(f"| {N} | {m} | {s} | " + " | ".join(cells) + " |")
        json.dump(out, open(os.path.join(HERE, "admix.json"), "w"), indent=1)
        print("\n".join(lines))
        # H gaps
        print("\n| N | model | Δ_σ | Δ_ε | Δ_∂²ε−3 | Δ_□σ−Δ_σ | Δ_ε'−Δ_□ε |\n|---|---|---|---|---|---|---|")
        for N in Ns:
            for m in ("A", "B", "V2", "MV"):
                p = os.path.join(HERE, "out", f"{m}_N{N}.json")
                if not os.path.exists(p): continue
                D = json.load(open(p))["H"]["Delta"]
                print(f"| {N} | {m} | {D['sigma']:.3f} | {D['eps']:.3f} | {D['d2eps']-3:.3f} | {D['boxsigma']-D['sigma']:.3f} | {D['epsp']-D['boxeps']:.3f} |")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def make_tables():
    """Markdown tables from out/*.json  ->  TABLES.md (all numbers; RESULTS.md quotes from here).
usage: python make_tables.py

[research file: eb_drec/examples/ising_variants/make_tables.py]
    """
    import os, json, glob
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/make_tables.py')))
    _run_model = globals()['run_model'](); LEV, REF, HHZ = _run_model.LEV, _run_model.REF, _run_model.HHZ   # was: from run_model import LEV, REF, HHZ

    NAMES = {"sigma": "σ", "eps": "ε", "dsigma": "∂σ", "deps": "∂ε", "boxsigma": "□σ", "d2sigma": "∂²σ", "T": "T",
             "d2eps": "∂²ε", "boxeps": "□ε", "epsp": "ε'", "sigmamunu": "σ_μν", "box2sigma": "□²σ", "sigmap": "σ'"}
    CORE = ["f_sse", "f_sse[nx]", "f_eee", "f_ssT", "f_eeT"]
    CAT = ["f_sse'", "f_eee'", "f_s'se", "f_s'se[nx]", "f_s'se'", "f_s'es'", "f_s'sT", "f_TeT", "f_esS", "f_e'sS"]
    FN = {"f_sse": "f_σσε", "f_sse[nx]": "f^(x)_σσε", "f_eee": "f_εεε", "f_ssT": "f_σσT", "f_eeT": "f_εεT",
          "f_sse'": "f_σσε'", "f_eee'": "f_εεε'", "f_s'se": "f_σ'σε", "f_s'se[nx]": "f^(x)_σ'σε", "f_s'se'": "f_σ'σε'",
          "f_s'es'": "f_σ'εσ'", "f_s'sT": "f_σ'σT", "f_TeT": "f_TεT", "f_esS": "f_εσσ_μν", "f_e'sS": "f_ε'σσ_μν"}
    MODELS = ["A", "B", "V2", "MV"]


    def load(model, N, tag=""):
        p = os.path.join(HERE, "out", f"{model}_N{N}{tag}.json")
        return json.load(open(p)) if os.path.exists(p) else None


    def fmt(x, d=3):
        return "—" if x is None else f"{x:.{d}f}"


    def spectrum_table(model, Ns, tag=""):
        R = {N: load(model, N, tag) for N in Ns}; Ns = [N for N in Ns if R[N]]
        if not Ns: return ""
        hdr = "| level | CFT | " + " | ".join(f"H {N}" for N in Ns) + " | " + " | ".join(f"C {N}" for N in Ns) + " | " + \
              " | ".join(f"G {N}" for N in Ns) + " |"
        out = [hdr, "|" + "---|" * (2 + 3 * len(Ns))]
        for (nm, l, z, p, k, d) in LEV[1:]:
            if nm == "T": continue
            row = [NAMES[nm], f"{d:.3f}"] + [fmt(R[N]["H"]["Delta"][nm]) for N in Ns] + \
                  [fmt(R[N][s]["1e-14"]["Delta"][nm]) for s in ("C", "G") for N in Ns]
            out.append("| " + " | ".join(row) + " |")
        out.append("| uncalibrated Δ_T | 3 | " + " | ".join("" for N in Ns) + " | " +
                   " | ".join(fmt(R[N][s]["1e-14"]["uncal_T"]) for s in ("C", "G") for N in Ns) + " |")
        return "\n".join(out)


    def fid_table(model, Ns, keys, tag=""):
        R = {N: load(model, N, tag) for N in Ns}; Ns = [N for N in Ns if R[N]]
        out = ["| state | " + " | ".join(f"capture {N}" for N in Ns) + " | " + " | ".join(f"F_C {N}" for N in Ns) + " | " +
               " | ".join(f"F_G {N}" for N in Ns) + " |", "|" + "---|" * (1 + 3 * len(Ns))]
        for nm in keys:
            out.append("| " + " | ".join([NAMES.get(nm, "0")] + [fmt(R[N]["capture"][nm], 4) for N in Ns] +
                                         [fmt(R[N][s]["1e-14"]["fid"][nm], 4) for s in ("C", "G") for N in Ns]) + " |")
        return "\n".join(out)


    def ope_table(model, Ns, keys, tag="", vac0=False):
        R = {N: load(model, N, tag) for N in Ns}; Ns = [N for N in Ns if R[N]]
        out = ["| ratio | bootstrap | " + " | ".join(f"H {N}" for N in Ns) + " | " + " | ".join(f"C {N}" for N in Ns) + " | " +
               " | ".join(f"G {N}" for N in Ns) + " |", "|" + "---|" * (2 + 3 * len(Ns))]
        k2 = "ope_vac0" if vac0 else "ope"
        for f in keys:
            out.append("| " + " | ".join([FN[f], fmt(REF.get(f), 4)] + [fmt(R[N]["H"]["ope"].get(f), 4) for N in Ns] +
                                         [fmt(R[N][s]["1e-14"][k2].get(f), 4) for s in ("C", "G") for N in Ns]) + " |")
        return "\n".join(out)


    def pct(a, b):
        return None if (a is None or b is None or b == 0) else 100 * (a / b - 1)


    def discrepancy_table(N, keys, tag="", models=MODELS, vac0=False):
        out = ["| model | scheme | " + " | ".join(FN[f] for f in keys) + " | F_σ | F_ε | F_T |", "|" + "---|" * (5 + len(keys))]
        k2 = "ope_vac0" if vac0 else "ope"
        for m in models:
            r = load(m, N, tag)
            if not r: continue
            for s in ("C", "G"):
                o = r[s]["1e-14"]; fid = o["fid"]
                out.append("| " + " | ".join([m, s] + [fmt(pct(o[k2].get(f), r["H"]["ope"].get(f)), 2) for f in keys] +
                                             [fmt(fid["sigma"], 4), fmt(fid["eps"], 4), fmt(fid["T"], 4)]) + " |")
        return "\n".join(out)


    def checks_table(model, Ns, tag=""):
        """floor dependence: max |Delta(1e-12) - Delta(1e-14)|, |Delta(1e-16) - Delta(1e-14)| over levels up to sigma_munu."""
        out = ["| N | basis | scheme | Σ|w| | max ΔΔ (1e-12) | max ΔΔ (1e-16) | max rel Δf (1e-12) | max rel Δf (1e-16) |",
               "|---|---|---|---|---|---|---|---|"]
        lv = [nm for (nm, *_r) in LEV[1:12]]
        for N in Ns:
            r = load(model, N, tag)
            if not r: continue
            for s in ("C", "G"):
                o = r[s]; d14 = o["1e-14"]["Delta"]
                dm = lambda fl: max(abs(o[fl]["Delta"][k] - d14[k]) for k in lv if d14[k] is not None and o[fl]["Delta"][k] is not None)
                f14 = o["1e-14"]["ope"]
                df = lambda fl: (max(abs(o[fl]["ope"][k] / f14[k] - 1) for k in CORE) if "ope" in o[fl] else float("nan"))
                out.append(f"| {N} | {r['basis']} | {s} | {o['1e-14']['sum_abs_w']:.2f} | {dm('1e-12'):.1e} | {dm('1e-16'):.1e} |"
                           f" {df('1e-12'):.1e} | {df('1e-16'):.1e} |")
        return "\n".join(out)


    def catalog_table(Ns, tag, model="A", vac0=False):
        R = {N: load(model, N, tag) for N in Ns}; Ns = [N for N in Ns if R[N]]
        k2 = "ope_vac0" if vac0 else "ope"
        out = ["| ratio | bootstrap | 2303.08844 | " + " | ".join(f"H {N} | C {N} | G {N}" for N in Ns) + " |",
               "|" + "---|" * (3 + 3 * len(Ns))]
        for f in CORE + CAT:
            row = [FN[f], fmt(REF.get(f), 4), fmt(HHZ.get(f), 4)]
            for N in Ns:
                row += [fmt(R[N]["H"]["ope"].get(f), 4)] + [fmt(R[N][s]["1e-14"][k2].get(f), 4) for s in ("C", "G")]
            out.append("| " + " | ".join(row) + " |")
        return "\n".join(out)


    def convergence_table(N, tags, model="A", scheme="G"):
        R = {t: load(model, N, t) for t in tags}; tags = [t for t in tags if R[t]]
        out = ["| ratio | H | " + " | ".join(f"{t or 'base'} ({R[t]['basis']})" for t in tags) + " |", "|" + "---|" * (2 + len(tags))]
        for f in CORE + CAT:
            out.append("| " + " | ".join([FN[f], fmt(R[tags[0]]["H"]["ope"].get(f), 4)] +
                                         [fmt(R[t][scheme]["1e-14"]["ope"].get(f), 4) for t in tags]) + " |")
        for k in ("epsp", "sigmamunu", "sigmap"):
            out.append("| capture " + NAMES[k] + " | | " + " | ".join(fmt(R[t]["capture"][k], 4) for t in tags) + " |")
            out.append(f"| F_{scheme} " + NAMES[k] + " | | " + " | ".join(fmt(R[t][scheme]["1e-14"]["fid"][k], 3) for t in tags) + " |")
            out.append(f"| Δ_{scheme} " + NAMES[k] + f" | {fmt(R[tags[0]]['H']['Delta'][k])} | " +
                       " | ".join(fmt(R[t][scheme]["1e-14"]["Delta"][k]) for t in tags) + " |")
        return "\n".join(out)


    def main():
        L = ["# Tables (generated by make_tables.py from out/*.json)\n"]
        for m in MODELS:
            r = load(m, 12) or load(m, 10)
            if not r: continue
            L += [f"## Model {m}: Vl(N=12) = {[round(x, 4) for x in r['Vl'][:5]]}, h = {r['h']}\n", "### Spectrum (Δ_T = 3)\n",
                  spectrum_table(m, [10, 12, 14]), "\n### Five letter ratios (magnitudes)\n", ope_table(m, [10, 12, 14], CORE),
                  "\n### Capture weights and fidelities\n", fid_table(m, [10, 12, 14], ["0", "sigma", "eps", "T", "boxeps", "epsp", "sigmamunu", "sigmap"]),
                  "\n### Checks\n", checks_table(m, [10, 12, 14]), ""]
        for tag in ("", "_3bxz1"):
            for N in (10, 12, 14):
                if not any(load(m, N, tag) for m in MODELS): continue
                L += [f"## Discrepancy 100(|f_rec|/|f_H| - 1), N = {N}, trial space '{tag or 'base'}', reconstructed vacuum\n",
                      discrepancy_table(N, CORE, tag),
                      f"\n## Same, input ground state as vacuum, N = {N}, '{tag or 'base'}'\n", discrepancy_table(N, CORE, tag, vac0=True), ""]
        for tag in ("_3bxz1", ""):
            L += [f"## Catalog, model A, trial space '{tag or 'base'}', reconstructed vacuum\n", catalog_table([12, 14], tag),
                  f"\n## Catalog, model A, '{tag or 'base'}', input vacuum\n", catalog_table([12, 14], tag, vac0=True),
                  "\n", fid_table("A", [10, 12, 14], ["0", "sigma", "eps", "T", "boxeps", "epsp", "sigmamunu", "box2sigma", "sigmap"], tag),
                  "\n", spectrum_table("A", [10, 12, 14], tag), "\n", checks_table("A", [10, 12, 14], tag), ""]
        tags = ["", "_3bxz1", "_1xzy", "_1xzy_3bxz1", "_3bxz2"]
        for s in ("C", "G"):
            L += [f"## Trial-space convergence, model A, N = 12, scheme {s}\n", convergence_table(12, tags, scheme=s), ""]
        open(os.path.join(HERE, "TABLES.md"), "w").write("\n".join(L))
        print("\n".join(L))

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def ope_mps_analyze():
    """OPE ratios from DMRG runs with EB_OPE=1 (data/kbar_mps_N*_chi*_ope.npz): D_rec eigenvectors in the
orthonormal basis -> raw MPS coefficients (C) -> matrix elements from R_{a l}.  Same ratios/gauge as ope_gs.py.
usage: python -B ope_mps_analyze.py file.npz [...]

[research file: eb_drec/ope_mps_analyze.py]
    """
    import os, sys, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/ope_mps_analyze.py'))); sys.path.insert(0, HERE)
    _ope_gs = bootstrap.ope_gs(); lam, S15, REF = _ope_gs.lam, _ope_gs.S15, _ope_gs.REF   # was: from ope_gs import lam, S15, REF


    def ope_mps(path, combos=None):
        d = np.load(path); N = int(d["N"]); L, Z, P = d["L"], d["z2"], d["P"]; C = d["C"]
        caps = sorted(int(k[4:]) for k in d.files if k.startswith("kbar")); h = N // 2
        combos = combos or {"grow_C": ((h - 2, h - 1, h), ("V", "dA", "C")), "grow_G": ((h - 2, h - 1, h), ("V", "dA", "G"))}
        R = {"z0": d["R_z0"], "x0": d["R_x0"], "z2": d["R_z2"], "x2": d["R_x2"]}
        res = {"N": N}
        for name, (cc, cd) in combos.items():
            w = lam(cc, N, cd); D = sum(wi * d[f"kbar{x}"] for x, wi in zip(cc, w)); n = D.shape[0]
            ev = np.zeros(n); U = np.zeros((n, n))
            for key in set(zip(L.tolist(), Z.tolist(), P.tolist())):
                ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
            coef = C @ U                                   # raw coefficients of each D_rec eigenvector
            def pick(l, z, k, p=None):
                idx = [i for i in np.argsort(ev) if L[i] == l and Z[i] == z and (p is None or P[i] == p)]
                return idx[k]
            c = {k: coef[:, i].copy() for k, i in (("0", pick(0, 1, 0, 1)), ("s", pick(0, -1, 0, 1)), ("e", pick(0, 1, 1, 1)), ("T", pick(2, 1, 0)))}
            me = lambda a, op, b: float(c[a] @ R[op] @ c[b])
            for k, op in (("s", "z0"), ("e", "x0"), ("T", "x2")):
                if me("0", op, k) < 0: c[k] *= -1
            res[name] = {"f_sse": me("s", "z0", "e") / me("0", "z0", "s"),
                         "f_sse[nx]": (me("s", "x0", "s") - me("0", "x0", "0")) / me("0", "x0", "e"),
                         "f_eee": (me("e", "x0", "e") - me("0", "x0", "0")) / me("0", "x0", "e"),
                         "f_ssT": S15 * me("s", "z2", "T") / me("0", "z0", "s"),
                         "f_eeT": S15 * me("e", "x2", "T") / me("0", "x0", "e"), "caps": list(cc)}
        return res

    def main():
        for p in sys.argv[1:]:
            r = ope_mps(p); json.dump(r, open(p.replace(".npz", "_ope.json"), "w"), indent=1)
            print(os.path.basename(p))
            for name in ("grow_C", "grow_G"):
                print(f"  {name:8s} " + " ".join(f"{k}={r[name][k]:.4f}" for k in REF))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def ope_mps_desc():
    """Descendant-projected f_ssT from a mps_dipole.py run (the 'hemi' entry of ope_desc.py, in the MPS basis).
Letter notation: Lambda = B_z, d = |d_rec>, T_new = |T_proj> at the DMRG sizes N = 16, 18 (Fig. 1(b), filled symbols).

D_rec of schemes grow_C / grow_G from the caps (h-2, h-1, h) in the orthonormal basis (as ope_mps_analyze.py);
Lambda = C^T Lam_raw C is the k = 1 part of the hemisphere K_h.  d = Lambda |d eps_rec>, restricted to the T sector
(L = 2, Z2 = +, P = P_T); T_new = lowest D_rec eigenvector orthogonal to d.  Ratios from the raw elements R_*.
usage: python -B ope_mps_desc.py data/kbar_mps_N{N}_chi{chi}_dip.npz [...]   -> data/ope_mps_desc_N{N}_chi{chi}.json

[research file: eb_drec/ope_mps_desc.py]
    """
    import os, sys, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/ope_mps_desc.py'))); sys.path.insert(0, HERE)
    _ope_gs = bootstrap.ope_gs(); lam, S15 = _ope_gs.lam, _ope_gs.S15   # was: from ope_gs import lam, S15


    def lowest_orth(Dsec, dsec):
        Q = np.eye(len(dsec)) - np.outer(dsec, dsec); U, sv, _ = np.linalg.svd(Q); Cq = U[:, sv > 0.5]
        e, W = np.linalg.eigh(Cq.T @ Dsec @ Cq); return Cq @ W[:, 0], e[0]


    def analyse(path):
        d = np.load(path); N = int(d["N"]); L, Z, P, C = d["L"], d["z2"], d["P"], d["C"]; h = N // 2
        R = {"z0": d["R_z0"], "x0": d["R_x0"], "z2": d["R_z2"], "x2": d["R_x2"]}
        Lam = C.T @ d["Lam_raw"] @ C; Lam = 0.5 * (Lam + Lam.T)
        res = {"N": N, "chi": int(d["chi"]), "trunc": float(d["trunc"])}
        for name, cd in (("grow_C", ("V", "dA", "C")), ("grow_G", ("V", "dA", "G"))):
            cc = (h - 2, h - 1, h); w = lam(cc, N, cd); D = sum(wi * d[f"kbar{x}"] for x, wi in zip(cc, w)); n = D.shape[0]
            ev = np.zeros(n); U = np.zeros((n, n))
            for key in set(zip(L.tolist(), Z.tolist(), P.tolist())):
                ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
            order = np.argsort(ev)
            pick = lambda l, z, k, p=None: [i for i in order if L[i] == l and Z[i] == z and (p is None or P[i] == p)][k]
            ir = {"0": pick(0, 1, 0, 1), "s": pick(0, -1, 0, 1), "e": pick(0, 1, 1, 1), "T": pick(2, 1, 0)}
            i_de = pick(1, 1, 0)
            iiT = np.nonzero((L == 2) & (Z == 1) & (P == P[ir["T"]]))[0]

            def ratios(vT):
                c = {k: C @ U[:, ir[k]] for k in ("0", "s", "e")}; c["T"] = C @ vT
                me = lambda a, op, b: float(c[a] @ (R[op] @ c[b]))
                for k, op in (("s", "z0"), ("e", "x0"), ("T", "x2")):
                    if me("0", op, k) < 0: c[k] = -c[k]
                return {"f_ssT": abs(S15 * me("s", "z2", "T") / me("0", "z0", "s")),
                        "f_eeT": abs(S15 * me("e", "x2", "T") / me("0", "x0", "e")),
                        "f_sse": abs(me("s", "z0", "e") / me("0", "z0", "s"))}
            row = {"old": ratios(U[:, ir["T"]])}
            # checks: Lambda eps -> d eps ; split of d between the T sector and the rest of L = 2
            u1 = (Lam @ U[:, ir["e"]]) * (L == 1); F_e = float((U[:, i_de] @ u1) ** 2 / (u1 @ u1))
            dv = Lam @ U[:, i_de]; d2 = dv * (L == 2); dT = dv[iiT]; frac = float(dT @ dT / (d2 @ d2)); dT = dT / np.linalg.norm(dT)
            t, _ = lowest_orth(D[np.ix_(iiT, iiT)], dT); vT = np.zeros(n); vT[iiT] = t
            lowT = [i for i in order if i in set(iiT.tolist())][:2]
            row["hemi"] = dict(ratios(vT), F_deps_from_eps=F_e, d_frac_in_Tsector=frac,
                               overlap_with_old_T=float((U[:, ir["T"]] @ vT) ** 2),
                               d_in_span2=float(np.linalg.norm(U[np.ix_(iiT, lowT)].T @ dT) ** 2))
            if 2 * h == N:
                sel = (L == 2) & (Z == -1)
                if np.any(np.abs(d["Lam_raw"][np.ix_(d["rawL"] == 2, d["rawL"] == 1)]) > 0) and -1 in d["dip_z"].tolist():
                    l1s = pick(1, -1, 0); l2s = pick(2, -1, 0); w2 = (Lam @ U[:, l1s]) * sel
                    row["check_dsig_to_d2sig"] = float((U[:, l2s] @ w2) ** 2 / (w2 @ w2))
            res[name] = row
            print(f"N={N} {name}: old f_ssT {row['old']['f_ssT']:.5f}  hemi f_ssT {row['hemi']['f_ssT']:.5f} f_eeT {row['hemi']['f_eeT']:.5f} "
                  f"| f_sse {row['old']['f_sse']:.6f} | eps->deps {F_e:.4f} d in T-sector {frac:.4f} |<T_old|T_new>|^2 {row['hemi']['overlap_with_old_T']:.4f}"
                  + (f" dsig->d2sig {row['check_dsig_to_d2sig']:.4f}" if "check_dsig_to_d2sig" in row else ""), flush=True)
        out = os.path.join(HERE, "data", f"ope_mps_desc_N{N}_chi{int(d['chi'])}.json")
        json.dump(res, open(out, "w"), indent=1)
        return res

    def main():
        for p in sys.argv[1:]:
            analyse(p)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def hdmrg_desc():
    """Hamiltonian-state points of Fig. 1(b) at the DMRG sizes: |f_ssT| of |T_H> and of |T_sel>, the combination of |T_H> and
|d2 eps_H> selected by the one-component primary condition (Eqs. (Kpart) and (projected-primary) of the Letter;
audit_C_alpha_scan.py, generator 'hemi'), from DMRG eigenstates.  Letter notation: Lam = B_z, T_K = |T_sel>.

States (same chain, Hamiltonian and density MPOs as mps_drec.py / hdmrg_ope.py):
  |0>   lowest (2Lz=0, Z2=+);  |sigma> lowest (2Lz=0, Z2=-);
  |d eps> lowest (2Lz=2, Z2=+)  [M=1 component of the L=1 descendant of eps];
  |T>, |d2 eps> two lowest (2Lz=4, Z2=+)  [M=2 components; the L=2 sector has nothing else below Delta ~ 4].
  M=0, -1 (and M=1 for L=2) components by J-, normalised to one (Condon-Shortley phases, as mps_dipole.py).
Delta_H = 3 (E - E0) / (E_T - E0).
Primary condition (FFK, as audit_C_alpha_scan.py):  Lam = k=1, q=0 part of the hemisphere K_A between M=0 states, from the
M=-1,0,+1 elements by Wigner-Eckart (dipole_mps in mps_dipole.py);  k_X = <d eps|Lam|X> (1 - D_deps + D_X)/2 for X = T, d2 eps;
phi = atan2(-k_T, k_d2e);  T_K = cos(phi) T + sin(phi) d2eps.
NOTE: the ED script evaluates Lam between the H states projected onto the raw basis B; here the elements are the full
ones.  hdmrg_desc_edcheck (scratch) measures the difference in ED.
States are pickled to data/hdmrg_desc_N{N}_chi{chi}/ so a stopped run resumes.
usage: python -B hdmrg_desc.py N chi [chi_b]   -> data/hdmrg_desc_N{N}_chi{chi}.json
chi_b (default chi): bond dimension of the J- lowering.  At N=16 the M=-1 states show <H>-E up to 5e-2 (chi_b=chi) and
1.3e-1 (chi_b=2chi): the shift GROWS with chi_b, so it is not truncation but the small high-L admixture of the DMRG states,
which repeated J- amplifies.  The results do not care: f_ssT_H identical, primary f_ssT 0.308154 vs 0.308157
(data/hdmrg_desc_N16_chi1600_chib3200.json).  Same at N=18 (chi=2000): d2e M=-1 shift 0.18 (chi_b=chi) -> 0.48
(chi_b=4000), f_ssT_H 0.270822 vs 0.270820, primary f_ssT 0.310960 vs 0.310968 (data/hdmrg_desc_N18_chi2000_chib4000.json).

[research file: eb_drec/hdmrg_desc.py]
    """
    import os, sys, json, time, pickle, numpy as np
    from types import SimpleNamespace
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/hdmrg_desc.py'))); sys.path.insert(0, HERE)
    from tenpy.models.model import MPOModel
    _mps_drec = dmrg.mps_drec(); Chain, apply, gs_projections, pair_elements, KF = _mps_drec.Chain, _mps_drec.apply, _mps_drec.gs_projections, _mps_drec.pair_elements, _mps_drec.KF   # was: from mps_drec import Chain, apply, gs_projections, pair_elements, KF
    _mps_dipole = dmrg.mps_dipole(); jminus_mpo, cg = _mps_dipole.jminus_mpo, _mps_dipole.cg   # was: from mps_dipole import jminus_mpo, cg
    _hdmrg_ope = dmrg.hdmrg_ope(); run = _hdmrg_ope.run   # was: from hdmrg_ope import run
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "twist"))
    _test_dmrg_ising = dmrg.test_dmrg_ising(); occupied_for = _test_dmrg_ising.occupied_for   # was: from test_dmrg_ising import occupied_for

    S15 = np.sqrt(15 / 8)


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); h = N // 2; nb = 2 * h
        chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); sd = os.path.join(HERE, "data", f"hdmrg_desc_N{N}_chi{chi}"); os.makedirs(sd, exist_ok=True)
        E, st, tr = {}, {}, {}

        def get(name, occ, ortho=()):
            p = os.path.join(sd, name + ".pkl")
            if os.path.exists(p):
                E[name], st[name], tr[name] = pickle.load(open(p, "rb")); log(f"{name}: loaded E={E[name]:.10f}"); return
            if not ortho:
                E[name], st[name], tr[name] = run(ch, chi, occ)
            else:
                # TeNPy projects H for orthogonal_to, so the projected-out direction sits at 0: shift H -> H - C (C via the
                # conserved particle number) so that the target lies below 0 (N=8 test: unshifted it returned T itself).
                C = max(E[o] for o in ortho) + 2 * (max(E[o] for o in ortho) - E["0"])
                ne = len(ch.occ); Hs = ch.H.H_MPO + ch.bilinear_mpo([(i, i, -C / ne) for i in range(2 * N)])
                chs = SimpleNamespace(H=MPOModel(ch.lat, Hs), lat=ch.lat, order=ch.order)
                Es, st[name], tr[name] = run(chs, chi, occ, ortho=[st[o] for o in ortho]); E[name] = Es + C
                log(f"  shifted by C={C:.4f}; check <H> = {float(np.real(ch.H.H_MPO.expectation_value(st[name]))):.10f}, "
                    f"max |<{name}|ortho>| {max(abs(st[name].overlap(st[o])) for o in ortho):.1e}")
            pickle.dump((E[name], st[name], tr[name]), open(p, "wb"))
            log(f"{name}: E={E[name]:.10f} trunc {tr[name]:.1e} max chi {max(st[name].chi)}")

        get("0", ch.occ)
        get("s", occupied_for(N, False, 0, -1))
        get("de", occupied_for(N, False, 2, +1))
        get("T", occupied_for(N, False, 4, +1))
        get("d2e", occupied_for(N, False, 4, +1), ortho=("T",))
        E0 = E["0"]; D = {k: 3 * (E[k] - E0) / (E["T"] - E0) for k in E}
        log("Delta_H: " + "  ".join(f"{k} {D[k]:.5f}" for k in ("s", "de", "T", "d2e")) + "   (ED N=14: de 2.404, d2e 3.404)")
        out = {"N": N, "chi": chi, "chi_b": chi_b, "E": E, "Delta_H": D, "trunc": tr, "overlap_T_d2e": abs(st["T"].overlap(st["d2e"]))}

        # lower to M = 1, 0, -1 with J- (unit norm); check <H> is unchanged
        Jm = jminus_mpo(ch); comp = {}; Hmpo = ch.H.H_MPO; chk = {}
        for name, L, Mtop in (("de", 1, 1), ("T", 2, 2), ("d2e", 2, 2)):
            v = st[name]; comp[(name, Mtop)] = v
            for M in range(Mtop - 1, -2, -1):
                w = apply(Jm, v, chi_b); nrm = float(np.sqrt(np.real(w.overlap(w))))
                expect = np.sqrt(L * (L + 1) - (M + 1) * M); w.norm /= nrm; comp[(name, M)] = w; v = w
                eH = float(np.real(Hmpo.expectation_value(w)))
                chk[f"{name}_M{M}"] = dict(norm_over_CS=nrm / expect, dE=eH - E[name])
                log(f"  {name} M={M:+d}: |J-v|/CS {nrm/expect:.8f}  <H>-E {eH-E[name]:+.2e}")
        out["lowering_checks"] = chk

        # H-state OPE ratio (hdmrg_ope.py / ope_desc.ratios convention, magnitudes)
        z0, z2 = ch.density_mpo("z", 0, 0), ch.density_mpo("z", 2, 0)
        a = float(np.real(st["0"].overlap(apply(z0, st["s"], 2 * chi))))
        bT = float(np.real(st["s"].overlap(apply(z2, comp[("T", 0)], 2 * chi))))
        bd = float(np.real(st["s"].overlap(apply(z2, comp[("d2e", 0)], 2 * chi))))
        out.update(me_0zs=a, me_sz2T=bT, me_sz2d2e=bd, f_ssT_H=abs(S15 * bT / a))
        log(f"H: f_ssT {abs(S15*bT/a):.6f}   (<s|z2|d2e>/<s|z2|T> {bd/bT:+.4f})")

        # hemisphere K_A between (T, de) and (d2e, de) at M = -1, 0, 1 -> k = 1 part
        gs = st["0"]; S2 = gs.get_SL(nb) ** 2; S2 = S2 / S2.sum(); kap = {nb: -np.log(np.maximum(S2, 1e-14)) - KF}
        X = {k: gs_projections(gs, v, [nb]) for k, v in comp.items()}
        G = {}
        for name in ("T", "d2e"):
            for M in (-1, 0, 1):
                vi, vj = comp[(name, M)], comp[("de", M)]
                ov = float(np.real(vi.overlap(vj)))
                G[(name, M)] = KF * ov + float(np.real(pair_elements(vi, vj, X[(name, M)], X[("de", M)], [nb], kap)[nb]))
        A21 = np.array([[cg(1, Mm, k, 0, 2, Mm) for k in (1, 2, 3)] for Mm in (-1, 0, 1)]); A21i = np.linalg.inv(A21)
        c21 = cg(1, 0, 1, 0, 2, 0)
        Lam = {name: c21 * (A21i @ np.array([G[(name, M)] for M in (-1, 0, 1)]))[0] for name in ("T", "d2e")}
        kT = Lam["T"] * (1 - D["de"] + D["T"]) / 2; kd = Lam["d2e"] * (1 - D["de"] + D["d2e"]) / 2
        phi = float(np.arctan2(-kT, kd))
        fK = abs(S15 * (np.cos(phi) * bT + np.sin(phi) * bd) / a)
        out.update(G={f"{k[0]}_M{k[1]}": v for k, v in G.items()}, Lam=Lam, phi=phi, K_primary_weight_d2e=float(np.sin(phi) ** 2),
                   K_primary_f_ssT=fK, Lam_ratio_T_over_d2e=float(Lam["T"] / Lam["d2e"]))
        log(f"primary condition: <T|Lam|de>/<d2e|Lam|de> {Lam['T']/Lam['d2e']:+.5f}  weight(d2e) {np.sin(phi)**2:.5f}  f_ssT {fK:.6f}")
        json.dump(out, open(os.path.join(HERE, "data", f"hdmrg_desc_N{N}_chi{chi}.json"), "w"), indent=1)
        log("done")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def dmrg_model():
    """D_rec and Hamiltonian-state comparison by DMRG for the four Ising Hamiltonians of this folder.

Route = the letter's validated chain (../../mps_drec.py, hdmrg_ope.py, hdmrg_desc.py); only the couplings change.
  * Interaction: fs.pseudo.haldane_V(s, Vl) in the twist-code layout (checked: G0*I_delta + G1*I_lap = haldane_V(s, A G)
    to 1e-14 at N = 6, 8, 9, identity index order), so V2's V_2 and MV's full V_l list enter exactly.
  * D_rec side: GS -> raw basis (one-body 1,x,z,iy; two-body x,z, l <= 2, L <= 2) -> cap matrices for (h-2, h-1, h) ->
    OPE elements R_{a l} (mps_drec.build_raw / kbar_mps / ope_raw).
  * H side: |0>, |sigma> (2Lz=0, Z2-), |eps> (2Lz=0, Z2+, orthogonal to |0>), |T>, |d2eps> (2Lz=4, Z2+), lowered to M=0
    by J-; overlaps <H_k|raw_i> give fidelities and the T <- d2eps mixing weight; H-state OPE ratios by MPO application.
usage: python -B dmrg_model.py MODEL N chi        -> dmrg/<MODEL>_N<N>_chi<chi>.npz/.json
       python -B dmrg_model.py --analyze file.npz [...]

[research file: eb_drec/examples/ising_variants/dmrg_model.py]
    """
    import os, sys, json, time, pickle, numpy as np
    from types import SimpleNamespace
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/dmrg_model.py'))); EB = os.path.dirname(os.path.dirname(HERE)); FS = os.path.dirname(EB)
    for p in (HERE, EB, FS, os.path.join(FS, "twist")):
        sys.path.insert(0, p)
    models = globals()['models']()   # was: import models
    S15 = np.sqrt(15 / 8)
    STATES = os.environ.get("IV_DMRG_STATES", fuzzy.work_file("eb_drec/examples/ising_variants/dmrg_states"))
    LEV = [("0", 0, 1, 1, 0), ("sigma", 0, -1, 1, 0), ("eps", 0, 1, 1, 1), ("dsigma", 1, -1, 1, 0), ("deps", 1, 1, 1, 0),
           ("boxsigma", 0, -1, 1, 1), ("d2sigma", 2, -1, 1, 0), ("T", 2, 1, 1, 0), ("d2eps", 2, 1, 1, 1), ("boxeps", 0, 1, 1, 2)]
    HK = {"0": "0", "sigma": "s", "eps": "e", "T": "T0", "d2eps": "d2e0"}      # rec label -> H-state key


    def model_problem(N, model):
        _twist = fuzzy.twist(); orbital_ms, W_TABLE = _twist.orbital_ms, _twist.W_TABLE   # was: from twist import orbital_ms, W_TABLE
        _test_dmrg_ising = dmrg.test_dmrg_ising(); occupied_for = _test_dmrg_ising.occupied_for   # was: from test_dmrg_ising import occupied_for
        _fs_pseudo = fuzzy; haldane_V = _fs_pseudo.haldane_V   # was: from fs.pseudo import haldane_V
        Vl, h = models.get(model, N); s = (N - 1) / 2; mp = orbital_ms(N, False)
        mode_m = list(mp) + list(mp)
        charges = [(1, int(round(2 * m)), 0) for m in mp] + [(1, int(round(2 * m)), 1) for m in mp]
        V = haldane_V(s, tuple(Vl)); off = {0: 0, 1: N}; terms = {}
        for (al, alp, be, bep), Wv in W_TABLE.items():
            for a1 in range(N):
                for a2 in range(N):
                    for a3 in range(N):
                        a4 = a1 + a2 - a3
                        if not 0 <= a4 < N:
                            continue
                        v = 0.5 * Wv * V[a1, a2, a3, a4]
                        if abs(v) < 1e-13:
                            continue
                        k = (off[al] + a1, off[be] + a2, off[bep] + a3, off[alp] + a4); terms[k] = terms.get(k, 0.0) + v
        terms = [(k[0], k[1], k[2], k[3], v) for k, v in terms.items() if abs(v) > 1e-13]
        return mode_m, charges, ["N", "2Lz", "Z2"], [1, 1, 2], terms, [-h] * N + [+h] * N, occupied_for(N, False, 0, +1)


    def ovl(v, w):
        """<v|w>; 0 across charge sectors (get_total_charge of DMRG states is not reliable for Z2, so let TeNPy decide)."""
        try:
            return float(np.real(v.overlap(w)))
        except Exception:
            return 0.0


    def compute(model, N, chi):
        mps_drec = dmrg.mps_drec()   # was: import mps_drec
        mps_drec.ising_problem = lambda NN, alpha, sector: model_problem(NN, model)
        _mps_drec = dmrg.mps_drec(); Chain, apply, build_raw, kbar_mps, ope_raw = _mps_drec.Chain, _mps_drec.apply, _mps_drec.build_raw, _mps_drec.kbar_mps, _mps_drec.ope_raw   # was: from mps_drec import Chain, apply, build_raw, kbar_mps, ope_raw
        _mps_dipole = dmrg.mps_dipole(); jminus_mpo = _mps_dipole.jminus_mpo   # was: from mps_dipole import jminus_mpo
        _hdmrg_ope = dmrg.hdmrg_ope(); run = _hdmrg_ope.run   # was: from hdmrg_ope import run
        _test_dmrg_ising = dmrg.test_dmrg_ising(); occupied_for = _test_dmrg_ising.occupied_for   # was: from test_dmrg_ising import occupied_for
        from tenpy.models.model import MPOModel
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2; caps = [h - 2, h - 1, h]
        sd = os.path.join(STATES, f"{model}_N{N}_chi{chi}"); os.makedirs(sd, exist_ok=True)
        E, st, tr = {}, {}, {}

        def get(name, occ, ortho=()):                      # as hdmrg_desc.get (shifted H for excited states)
            p = os.path.join(sd, name + ".pkl")
            if os.path.exists(p):
                E[name], st[name], tr[name] = pickle.load(open(p, "rb"))      # may be a letter run's state (symlink): check <H>
                log(f"{name}: loaded, <H>-E {float(np.real(ch.H.H_MPO.expectation_value(st[name]))) - E[name]:+.1e}"); return
            if not ortho:
                E[name], st[name], tr[name] = run(ch, chi, occ)
            else:
                # target must sit below 0 after the shift (TeNPy puts the projected-out direction at 0): for eps use
                # E0 + 10 gap_sigma (eps/sigma = 2.73), for d2eps E_T + 2 gap_T (as hdmrg_desc.py)
                C = (E["0"] + 10 * (E["s"] - E["0"])) if ortho == ("0",) else max(E[o] for o in ortho) + 2 * (max(E[o] for o in ortho) - E["0"])
                Hs = ch.H.H_MPO + ch.bilinear_mpo([(i, i, -C / len(ch.occ)) for i in range(2 * N)])
                Es, st[name], tr[name] = run(SimpleNamespace(H=MPOModel(ch.lat, Hs), lat=ch.lat, order=ch.order), chi, occ,
                                             ortho=[st[o] for o in ortho]); E[name] = Es + C
            pickle.dump((E[name], st[name], tr[name]), open(p, "wb"))
            log(f"{name}: E={E[name]:.10f} trunc {tr[name]:.1e} max chi {max(st[name].chi)}")

        get("0", ch.occ); gs = st["0"]
        for c in caps:
            S2 = gs.get_SL(2 * c) ** 2; log(f"  cap {c}: rank {len(S2)}, smallest S^2 {S2.min():.1e}")
        get("s", occupied_for(N, False, 0, -1)); get("e", ch.occ, ortho=("0",))
        get("T", occupied_for(N, False, 4, +1)); get("d2e", occupied_for(N, False, 4, +1), ortho=("T",))
        Jm = jminus_mpo(ch); m0 = {}
        for name in ("T", "d2e"):
            v = st[name]
            for M in (1, 0):
                v = apply(Jm, v, chi); v.norm /= float(np.sqrt(np.real(v.overlap(v))))
            m0[name] = v; log(f"  {name} M=0: <H>-E {float(np.real(ch.H.H_MPO.expectation_value(v))) - E[name]:+.1e}")
        Hst = {"0": gs, "s": st["s"], "e": st["e"], "T0": m0["T"], "d2e0": m0["d2e"]}
        # H-state OPE ratios (ope() of run_model.py, magnitudes)
        op = {k: ch.density_mpo(a, l, 0) for k, (a, l) in {"z0": ("z", 0), "x0": ("x", 0), "z2": ("z", 2), "x2": ("x", 2)}.items()}
        me = lambda a, o, b: float(np.real(Hst[a].overlap(apply(op[o], Hst[b], 2 * chi))))
        zs, xe, x00 = me("0", "z0", "s"), me("0", "x0", "e"), me("0", "x0", "0")
        opeH = {"f_sse": me("s", "z0", "e") / zs, "f_sse[nx]": (me("s", "x0", "s") - x00) / xe,
                "f_eee": (me("e", "x0", "e") - x00) / xe, "f_ssT": S15 * me("s", "z2", "T0") / zs,
                "f_eeT": S15 * me("e", "x2", "T0") / xe, "f_ssd2e": S15 * me("s", "z2", "d2e0") / zs}
        opeH = {k: abs(v) for k, v in opeH.items()}; log("H ope: " + " ".join(f"{k} {v:.6f}" for k, v in opeH.items()))
        # D_rec side
        states, labels, keys = build_raw(ch, gs, chi, log)
        out = kbar_mps(ch, gs, states, labels, caps, chi, log); out.update(ope_raw(ch, states, labels, chi, log))
        for k, v in Hst.items():
            out[f"ov_{k}"] = np.array([ovl(v, w) for w in states])
        E0 = E["0"]; DH = {k: 3 * (E[k] - E0) / (E["T"] - E0) for k in E}
        out.update(E0=E0, chi=chi, N=N, model=model, Vl=np.array(models.get(model, N)[0]), h=models.get(model, N)[1])
        path = os.path.join(HERE, "dmrg", f"{model}_N{N}_chi{chi}.npz"); os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **out)
        json.dump({"model": model, "N": N, "chi": chi, "E": E, "Delta_H": DH, "trunc": tr, "ope_H": opeH,
                   "max_chi": {k: int(max(v.chi)) for k, v in st.items()}}, open(path.replace(".npz", "_H.json"), "w"), indent=1)
        log(f"done -> {os.path.basename(path)}  basis {len(out['L'])}")
        return path


    def lowcheck(model, N, chi, chib):
        """Redo the J- lowering of T, d2eps at bond dim chib (saved states, same SVD compression), refresh the overlaps
        and H-side T-channel ratios -> dmrg/<M>_N<N>_chi<chi>_low<chib>.npz/_H.json (analyze() works on it)."""
        mps_drec = dmrg.mps_drec()   # was: import mps_drec
        mps_drec.ising_problem = lambda NN, alpha, sector: model_problem(NN, model)
        _mps_drec = dmrg.mps_drec(); Chain, apply, build_raw = _mps_drec.Chain, _mps_drec.apply, _mps_drec.build_raw   # was: from mps_drec import Chain, apply, build_raw
        _mps_dipole = dmrg.mps_dipole(); jminus_mpo = _mps_dipole.jminus_mpo   # was: from mps_dipole import jminus_mpo
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); sd = os.path.join(STATES, f"{model}_N{N}_chi{chi}")
        E, st = {}, {}
        for k in ("0", "s", "e", "T", "d2e"):
            E[k], st[k], _ = pickle.load(open(os.path.join(sd, k + ".pkl"), "rb"))
        Jm = jminus_mpo(ch); m0 = {}
        for name in ("T", "d2e"):
            low = {}
            for cb in (chi, chib):
                v = st[name]
                for M in (1, 0):
                    v = apply(Jm, v, cb); v.norm /= float(np.sqrt(np.real(v.overlap(v))))
                low[cb] = v; log(f"  {name} M=0 chib {cb}: <H>-E {float(np.real(ch.H.H_MPO.expectation_value(v))) - E[name]:+.2e}")
            log(f"  {name}: 1 - |<v_chi|v_chib>|^2 = {1 - abs(low[chi].overlap(low[chib]))**2:.2e}"); m0[name] = low[chib]
        Hst = {"0": st["0"], "s": st["s"], "e": st["e"], "T0": m0["T"], "d2e0": m0["d2e"]}
        op = {k: ch.density_mpo(a, l, 0) for k, (a, l) in {"z0": ("z", 0), "x0": ("x", 0), "z2": ("z", 2), "x2": ("x", 2)}.items()}
        me = lambda a, o, b: float(np.real(Hst[a].overlap(apply(op[o], Hst[b], 2 * chi))))
        zs, xe = me("0", "z0", "s"), me("0", "x0", "e")
        src = os.path.join(HERE, "dmrg", f"{model}_N{N}_chi{chi}"); Hj = json.load(open(src + "_H.json"))
        for k, (a, o, b, n) in {"f_ssT": ("s", "z2", "T0", zs), "f_eeT": ("e", "x2", "T0", xe), "f_ssd2e": ("s", "z2", "d2e0", zs)}.items():
            new = abs(S15 * me(a, o, b) / n); log(f"  H {k}: chib {chi} {Hj['ope_H'][k]:.8f} -> chib {chib} {new:.8f}"); Hj["ope_H"][k] = new
        states, _, _ = build_raw(ch, st["0"], chi, log)
        out = dict(np.load(src + ".npz"))
        for k in ("T0", "d2e0"):
            new = np.array([ovl(Hst[k], w) for w in states]); log(f"  ov_{k}: max change {np.abs(new - out['ov_' + k]).max():.2e}")
            out["ov_" + k] = new
        path = f"{src}_low{chib}.npz"; np.savez(path, **out); Hj["chib_lowering"] = chib
        json.dump(Hj, open(path.replace(".npz", "_H.json"), "w"), indent=1)
        return path


    def chicheck(model, N, chi, chi2, floor=None):
        """D_rec side redone from the saved ground state SVD-truncated to chi2 (raw states, caps, OPE elements at chi2);
        H states as saved -> dmrg/<M>_N<N>_chi<chi>_tr<chi2>.npz/_H.json. The change bounds the chi error of the D_rec side."""
        mps_drec = dmrg.mps_drec()   # was: import mps_drec
        mps_drec.ising_problem = lambda NN, alpha, sector: model_problem(NN, model)
        if floor:
            mps_drec.np = _FloorNumpy(floor); mps_drec.KF = -np.log(floor)
        _mps_drec = dmrg.mps_drec(); Chain, apply, build_raw, kbar_mps, ope_raw = _mps_drec.Chain, _mps_drec.apply, _mps_drec.build_raw, _mps_drec.kbar_mps, _mps_drec.ope_raw   # was: from mps_drec import Chain, apply, build_raw, kbar_mps, ope_raw
        _mps_dipole = dmrg.mps_dipole(); jminus_mpo = _mps_dipole.jminus_mpo   # was: from mps_dipole import jminus_mpo
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2; caps = [h - 2, h - 1, h]; sd = os.path.join(STATES, f"{model}_N{N}_chi{chi}")
        st = {k: pickle.load(open(os.path.join(sd, k + ".pkl"), "rb"))[1] for k in ("0", "s", "e", "T", "d2e")}
        gs = st["0"].copy(); err = gs.compress_svd({"chi_max": chi2, "svd_min": 1e-14}); gs.canonical_form()
        log(f"GS truncated {chi} -> {max(gs.chi)}: fidelity {abs(gs.overlap(st['0']))**2:.12f}")
        for c in caps:
            S2 = gs.get_SL(2 * c) ** 2; log(f"  cap {c}: rank {len(S2)}, smallest S^2 {S2.min():.1e}")
        Jm = jminus_mpo(ch); Hst = {"0": st["0"], "s": st["s"], "e": st["e"]}
        for name in ("T", "d2e"):
            v = st[name]
            for M in (1, 0):
                v = apply(Jm, v, chi); v.norm /= float(np.sqrt(np.real(v.overlap(v))))
            Hst[name + "0"] = v
        states, labels, keys = build_raw(ch, gs, chi2, log)
        out = kbar_mps(ch, gs, states, labels, caps, chi2, log); out.update(ope_raw(ch, states, labels, chi2, log))
        for k, v in Hst.items():
            out[f"ov_{k}"] = np.array([ovl(v, w) for w in states])
        src = os.path.join(HERE, "dmrg", f"{model}_N{N}_chi{chi}"); old = np.load(src + ".npz")
        for k in ("E0", "N", "model", "Vl", "h"):
            out[k] = old[k]
        out["chi"] = chi2
        path = f"{src}_tr{chi2}" + (f"_f{floor:.0e}" if floor else "") + ".npz"; np.savez(path, **out)
        Hj = json.load(open(src + "_H.json")); Hj["gs_truncated_to"] = chi2
        json.dump(Hj, open(path.replace(".npz", "_H.json"), "w"), indent=1)
        return path


    class _FloorNumpy:
        """numpy proxy for mps_drec: np.maximum(S2, 1e-14) -> np.maximum(S2, floor) (kbar_mps is the only such call)."""
        def __init__(self, floor):
            self.floor = floor

        def __getattr__(self, k):
            return getattr(np, k)

        def maximum(self, a, b):
            return np.maximum(a, self.floor if b == 1e-14 else b)


    def refloor(model, N, chi, floor):
        """Cap matrices recomputed with spectrum floor p_min = floor (kappa_f = -log floor), saved states, same raw basis;
        OPE elements and overlaps reused -> dmrg/<M>_N<N>_chi<chi>_f<floor>.npz/_H.json. At floor >= the smallest
        retained S^2 the DMRG Schmidt spectrum is complete, so these numbers carry no tail-truncation error."""
        mps_drec = dmrg.mps_drec()   # was: import mps_drec
        mps_drec.ising_problem = lambda NN, alpha, sector: model_problem(NN, model)
        mps_drec.np = _FloorNumpy(floor); mps_drec.KF = -np.log(floor)
        _mps_drec = dmrg.mps_drec(); Chain, build_raw, kbar_mps = _mps_drec.Chain, _mps_drec.build_raw, _mps_drec.kbar_mps   # was: from mps_drec import Chain, build_raw, kbar_mps
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2; caps = [h - 2, h - 1, h]
        gs = pickle.load(open(os.path.join(STATES, f"{model}_N{N}_chi{chi}", "0.pkl"), "rb"))[1]
        states, labels, keys = build_raw(ch, gs, chi, log)
        new = kbar_mps(ch, gs, states, labels, caps, chi, log)
        src = os.path.join(HERE, "dmrg", f"{model}_N{N}_chi{chi}"); out = dict(np.load(src + ".npz"))
        log("Gram/basis unchanged: max |dC| %.1e" % np.abs(np.abs(new["C"]) - np.abs(out["C"])).max())
        for c in caps:
            out[f"kbar{c}"] = new[f"kbar{c}"]
        path = f"{src}_f{floor:.0e}.npz"; np.savez(path, **out)
        Hj = json.load(open(src + "_H.json")); Hj["floor"] = floor
        json.dump(Hj, open(path.replace(".npz", "_H.json"), "w"), indent=1)
        return path


    def analyze(path):
        _ope_gs = bootstrap.ope_gs(); lam = _ope_gs.lam   # was: from ope_gs import lam
        d = np.load(path); Hj = json.load(open(path.replace(".npz", "_H.json")))
        N = int(d["N"]); L, Z, P, C = d["L"], d["z2"], d["P"], d["C"]; h = N // 2; caps = (h - 2, h - 1, h)
        R = {k: d[f"R_{k}"] for k in ("z0", "x0", "z2", "x2")}; DH = Hj["Delta_H"]
        res = {"model": str(d["model"]), "N": N, "chi": int(d["chi"]), "basis": int(len(L)),
               "H": {"Delta": {"sigma": DH["s"], "eps": DH["e"], "T": 3.0, "d2eps": DH["d2e"]}, "ope": Hj["ope_H"]}}
        for sch in ("C", "G"):
            w = lam(caps, N, ("V", "dA", sch)); D = sum(wi * d[f"kbar{x}"] for x, wi in zip(caps, w)); n = D.shape[0]
            ev = np.zeros(n); U = np.zeros((n, n))
            for key in set(zip(L.tolist(), Z.tolist(), P.tolist())):
                ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
            coef = C @ U
            pk = {}
            for nm, l, z, p, k in LEV:
                idx = [i for i in np.argsort(ev) if L[i] == l and Z[i] == z and P[i] == p]
                pk[nm] = idx[k] if k < len(idx) else None
            e0, eT = ev[pk["0"]], ev[pk["T"]]
            Dl = {nm: float(3 * (ev[i] - e0) / (eT - e0)) for nm, i in pk.items() if i is not None}
            c = {nm: coef[:, pk[nm]].copy() for nm in ("0", "sigma", "eps", "T", "d2eps")}
            m = lambda a, o, b: float(c[a] @ R[o] @ c[b])
            zs, xe, x00 = m("0", "z0", "sigma"), m("0", "x0", "eps"), m("0", "x0", "0")
            ope = {"f_sse": m("sigma", "z0", "eps") / zs, "f_sse[nx]": (m("sigma", "x0", "sigma") - x00) / xe,
                   "f_eee": (m("eps", "x0", "eps") - x00) / xe, "f_ssT": S15 * m("sigma", "z2", "T") / zs,
                   "f_eeT": S15 * m("eps", "x2", "T") / xe}
            fid = {nm: float((d[f"ov_{HK[nm]}"] @ c[nm]) ** 2) for nm in HK}
            wTd = float((d["ov_d2e0"] @ c["T"]) ** 2)
            res[sch] = {"Delta": Dl, "ope": {k: abs(v) for k, v in ope.items()}, "fid": fid,
                        "w_T_d2eps": wTd, "m_T_d2eps": float(np.sqrt(wTd) * abs(DH["d2e"] - 3.0)), "weights": list(map(float, w))}
        json.dump(res, open(path.replace(".npz", "_analysis.json"), "w"), indent=1)
        return res

    def main():
        if sys.argv[1] == "--analyze":
            for p in sys.argv[2:]:
                r = analyze(p); print(os.path.basename(p), json.dumps({k: r[k] for k in ("H", "C", "G")})[:2000])
        elif sys.argv[1] == "--refloor":
            r = analyze(refloor(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])))
            print(json.dumps({k: r[k] for k in ("C", "G")})[:1500])
        elif sys.argv[1] == "--chicheck":
            fl = float(sys.argv[6]) if len(sys.argv) > 6 else None
            p = chicheck(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), fl)
            r, r0 = analyze(p), analyze(p.split("_tr")[0] + (f"_f{fl:.0e}" if fl else "") + ".npz")
            for s in ("C", "G"):
                dev = {k: r[s]["ope"][k] / r0[s]["ope"][k] - 1 for k in r[s]["ope"]}; dev.update({"D_" + k: r[s]["Delta"][k] - r0[s]["Delta"][k] for k in r[s]["Delta"]})
                dev.update({"F_" + k: r[s]["fid"][k] - r0[s]["fid"][k] for k in r[s]["fid"]}); dev["w"] = r[s]["w_T_d2eps"] - r0[s]["w_T_d2eps"]
                print(s, "change chi -> chi2:", " ".join(f"{k} {v:+.1e}" for k, v in dev.items()))
        elif sys.argv[1] == "--lowcheck":
            r = analyze(lowcheck(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])))
            for s in ("C", "G"):
                print(s, "fid", {k: round(v, 5) for k, v in r[s]["fid"].items()}, "w", f"{r[s]['w_T_d2eps']:.3e}", "m", f"{r[s]['m_T_d2eps']:.4f}")
        else:
            analyze(compute(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def make_dmrg_tables():
    """Tables of the 'DMRG sizes' section: ED (out/<M>_N<N>.json, base space, floor 1e-14) for N <= 14 and the DMRG route
(dmrg/<M>_N<N>_chi<chi>_analysis.json, same 44-state space) above.  Imported by make_results.py.

[research file: eb_drec/examples/ising_variants/make_dmrg_tables.py]
    """
    import os, json, glob, math
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/ising_variants/make_dmrg_tables.py')))
    MODELS = ["A", "B", "V2", "MV"]
    CORE = ["f_sse", "f_sse[nx]", "f_eee", "f_ssT", "f_eeT"]
    FN = {"f_sse": "f_σσε", "f_sse[nx]": "f^(x)_σσε", "f_eee": "f_εεε", "f_ssT": "f_σσT", "f_eeT": "f_εεT"}
    NM = {"sigma": "σ", "eps": "ε", "dsigma": "∂σ", "deps": "∂ε", "boxsigma": "□σ", "d2sigma": "∂²σ", "T": "T", "d2eps": "∂²ε",
          "boxeps": "□ε"}


    def dmrg(m, N, fl="1e-14"):
        """highest-chi production analysis; fl = '1e-12' picks the refloored file (dmrg_model.py --refloor)."""
        tag = "" if fl == "1e-14" else "_f" + fl
        pat = os.path.join(HERE, "dmrg", f"{m}_N{N}_chi*{tag}_analysis.json")
        f = sorted([p for p in glob.glob(pat) if all(x not in p.split("_chi")[1].replace(tag, "") for x in ("_low", "_tr", "_f"))],
                   key=lambda p: int(p.split("chi")[1].split("_")[0]))
        return json.load(open(f[-1])) if f else None


    def ed(m, N, fl="1e-14"):
        p = os.path.join(HERE, "out", f"{m}_N{N}.json")
        if not os.path.exists(p): return None
        r = json.load(open(p)); o = {"H": {"Delta": r["H"]["Delta"], "ope": r["H"]["ope"]}, "chi": "ED"}
        for s in ("C", "G"):
            E = r[s][fl]; o[s] = {"Delta": E["Delta"], "ope": E["ope"]}
            if "ovlab" in E:                                     # fidelities and overlaps are stored at 1e-14 only
                w = E["ovlab"]["T"]["d2eps"]
                o[s].update(fid=E["fid"], w_T_d2eps=w, m_T_d2eps=math.sqrt(w) * abs(r["H"]["Delta"]["d2eps"] - 3))
        return o


    def rows(Ns_ed=(12, 14), Ns_dm=(16, 18), fl="1e-14"):
        for m in MODELS:
            for N in Ns_ed + Ns_dm:
                r = ed(m, N, fl) if N in Ns_ed else dmrg(m, N, fl)
                if r: yield m, N, r


    def gate_table(N=12):
        out = ["| model | χ | max deviation, H side | max deviation, C | max deviation, G | worst entry |", "|---|---|---|---|---|---|"]
        for m in MODELS:
            a, e = dmrg(m, N), json.load(open(os.path.join(HERE, "out", f"{m}_N{N}.json")))
            if not a: continue
            dev = {"H": {}, "C": {}, "G": {}}
            for k, v in a["H"]["Delta"].items(): dev["H"][f"Δ_{NM[k]}"] = v - e["H"]["Delta"][k]
            for k in CORE: dev["H"][FN[k]] = a["H"]["ope"][k] - e["H"]["ope"][k]
            for s in ("C", "G"):
                E = e[s]["1e-14"]
                for k, v in a[s]["Delta"].items(): dev[s][f"Δ_{NM.get(k, k)}"] = v - E["Delta"][k]
                for k in CORE: dev[s][FN[k]] = a[s]["ope"][k] - E["ope"][k]
                for k, v in a[s]["fid"].items(): dev[s][f"F_{NM.get(k, k)}"] = v - E["fid"][k]
                dev[s]["w(T ← ∂²ε)"] = a[s]["w_T_d2eps"] - E["ovlab"]["T"]["d2eps"]
            mx = {s: max(abs(x) for x in dev[s].values()) for s in dev}
            ws, wk = max(((s, k) for s in dev for k in dev[s]), key=lambda sk: abs(dev[sk[0]][sk[1]]))
            out.append(f"| {m} | {a['chi']} | {mx['H']:.1e} | {mx['C']:.1e} | {mx['G']:.1e} | {wk} ({ws}) |")
        return "\n".join(out)


    def spectrum_table(levels=("sigma", "eps", "dsigma", "deps", "boxsigma", "d2sigma", "d2eps", "boxeps"), Ns=(16, 18)):
        out = ["| model | N | χ | " + " | ".join(f"{NM[k]}: H / C / G" for k in levels) + " |", "|" + "---|" * (3 + len(levels))]
        for m in MODELS:
            for N in Ns:
                r = dmrg(m, N)
                if not r: continue
                cells = []
                for k in levels:
                    h = r["H"]["Delta"].get(k); hs = f"{h:.3f}" if h is not None else "—"
                    cells.append(f"{hs} / {r['C']['Delta'][k]:.3f} / {r['G']['Delta'][k]:.3f}")
                out.append(f"| {m} | {N} | {r['chi']} | " + " | ".join(cells) + " |")
        return "\n".join(out)


    def ope_table(Ns=(16, 18)):
        out = ["| model | N | χ | " + " | ".join(f"{FN[k]}: H / C / G" for k in CORE) + " |", "|" + "---|" * (3 + len(CORE))]
        for m in MODELS:
            for N in Ns:
                r = dmrg(m, N)
                if not r: continue
                out.append(f"| {m} | {N} | {r['chi']} | " + " | ".join(
                    f"{r['H']['ope'][k]:.4f} / {r['C']['ope'][k]:.4f} / {r['G']['ope'][k]:.4f}" for k in CORE) + " |")
        return "\n".join(out)


    def disc_table(scheme, fl="1e-14"):
        out = ["| model | N | method | " + " | ".join(FN[k] for k in CORE) + " |", "|" + "---|" * (3 + len(CORE))]
        for m, N, r in rows(fl=fl):
            out.append(f"| {m} | {N} | {'ED' if r['chi'] == 'ED' else 'DMRG χ=' + str(r['chi'])} | " +
                       " | ".join(f"{100 * (r[scheme]['ope'][k] / r['H']['ope'][k] - 1):+.2f}" for k in CORE) + " |")
        return "\n".join(out)


    def fid_table(fl="1e-14"):
        ks = ["sigma", "eps", "T", "d2eps"]
        out = ["| model | N | method | " + " | ".join(f"F_{NM[k]} (C / G)" for k in ks) + " |", "|" + "---|" * (3 + len(ks))]
        for m, N, r in rows(fl=fl):
            out.append(f"| {m} | {N} | {'ED' if r['chi'] == 'ED' else 'DMRG'} | " +
                       " | ".join(f"{r['C']['fid'][k]:.4f} / {r['G']['fid'][k]:.4f}" for k in ks) + " |")
        return "\n".join(out)


    def mix_table(fl="1e-14"):
        out = ["| model | N | method | gap Δ_∂²ε − 3 (H) | C: w, m | G: w, m |", "|---|---|---|---|---|---|"]
        for m, N, r in rows(fl=fl):
            out.append(f"| {m} | {N} | {'ED' if r['chi'] == 'ED' else 'DMRG'} | {r['H']['Delta']['d2eps'] - 3:.3f} | "
                       f"{r['C']['w_T_d2eps']:.1e}, {r['C']['m_T_d2eps']:.3f} | {r['G']['w_T_d2eps']:.1e}, {r['G']['m_T_d2eps']:.3f} |")
        return "\n".join(out)


    def _changes(a, r):
        """max |change| from production r to control a: Delta (abs), OPE ratios (relative), fidelities and w (abs)."""
        out = {}
        for sc in ("C", "G"):
            out[sc] = (max(abs(a[sc]["Delta"][k] - r[sc]["Delta"][k]) for k in r[sc]["Delta"]),
                       max(abs(a[sc]["ope"][k] / r[sc]["ope"][k] - 1) for k in CORE),
                       max(abs(a[sc]["fid"][k] - r[sc]["fid"][k]) for k in r[sc]["fid"]),
                       abs(a[sc]["w_T_d2eps"] - r[sc]["w_T_d2eps"]))
        return out


    def control_table():
        """Lowering at smaller chi (_low<chib>) and ground state truncated before the D_rec side (_tr<chi2>)."""
        out = ["| control | model | N | Δ levels, C / G | OPE ratios (relative), C / G | fidelities, C / G | w(T ← ∂²ε), C / G | H-side f_σσT, f_εεT (relative) |",
               "|---|---|---|---|---|---|---|---|"]
        for p in sorted(glob.glob(os.path.join(HERE, "dmrg", "*_low*_analysis.json")) + sorted(glob.glob(os.path.join(HERE, "dmrg", "*_tr*_analysis.json")))):
            b = os.path.basename(p); m, NN, chi, tag = b.split("_")[:4]; N = int(NN[1:])
            if N < 16: continue
            fl = "_f1e-12" if "_f1e-12" in b else ""
            base = os.path.join(HERE, "dmrg", f"{m}_N{N}_{chi}{fl}"); a, r = json.load(open(p)), json.load(open(base + "_analysis.json"))
            c = {sc: [f"{x:.1e}" if x else "—" for x in v] for sc, v in _changes(a, r).items()}; kind = (f"J⁻ lowering at χ_b = {tag[3:]} instead of {chi[3:]}" if tag.startswith("low")
                                        else f"ground state truncated {chi[3:]} → {tag[2:]}, floor {fl[2:] or '1e-14'}")
            Ha, Hr = a["H"]["ope"], r["H"]["ope"]
            hs = max(abs(Ha[k] / Hr[k] - 1) for k in ("f_ssT", "f_eeT"))
            hs = f"{hs:.1e}" if tag.startswith("low") else "— (not recomputed)"
            out.append(f"| {kind} | {m} | {N} | " + " | ".join(f"{c['C'][i]} / {c['G'][i]}" for i in range(4)) + f" | {hs} |")
        return "\n".join(out)


    def floor_shift_table(Ns_ed=(12, 14), Ns_dm=(16, 18)):
        """f_rec/f_H - 1 in % at floor 1e-12 minus the same at 1e-14 (ED for N <= 14, DMRG above)."""
        out = ["| model | N | method | " + " | ".join(f"{FN[k]}: C / G" for k in CORE) + " |", "|" + "---|" * (3 + len(CORE))]
        for m in MODELS:
            for N in Ns_ed + Ns_dm:
                r14, r12 = (ed(m, N), ed(m, N, "1e-12")) if N in Ns_ed else (dmrg(m, N), dmrg(m, N, "1e-12"))
                if not (r14 and r12): continue
                d = lambda sc, k: 100 * (r12[sc]["ope"][k] - r14[sc]["ope"][k]) / r14["H"]["ope"][k]
                out.append(f"| {m} | {N} | {'ED' if N in Ns_ed else 'DMRG'} | " + " | ".join(f"{d('C', k):+.2f} / {d('G', k):+.2f}" for k in CORE) + " |")
        return "\n".join(out)


    def weights_table(Ns=(12, 14, 16, 18)):
        """cap weights of the two schemes (ope_gs.lam); sum |w| is the amplification of the floored spectrum tail."""
        import sys
        for q in (os.path.dirname(os.path.dirname(HERE)), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))):
            if q not in sys.path: sys.path.insert(0, q)
        _ope_gs = bootstrap.ope_gs(); lam = _ope_gs.lam   # was: from ope_gs import lam
        out = ["| N | caps | C: w | C: Σ\\|w\\| | G: w | G: Σ\\|w\\| |", "|---|---|---|---|---|---|"]
        for N in Ns:
            h = N // 2; caps = (h - 2, h - 1, h); row = [f"{N}", ", ".join(map(str, caps))]
            for sc in ("C", "G"):
                w = lam(caps, N, ("V", "dA", sc)); row += [", ".join(f"{x:+.2f}" for x in w), f"{sum(abs(x) for x in w):.1f}"]
            out.append("| " + " | ".join(row) + " |")
        return "\n".join(out)


    def chi_sentence(m="A", N=16, chi=1600):
        """one computed sentence on the ground-state truncation control (dmrg_model.py --chicheck), both floors."""
        parts = []
        for tag, fl in (("", "1e-14"), ("_f1e-12", "1e-12")):
            g = sorted(glob.glob(os.path.join(HERE, "dmrg", f"{m}_N{N}_chi{chi}_tr*{tag}_analysis.json")))
            g = [p for p in g if tag or "_f1e" not in p]
            if not g: continue
            a = json.load(open(g[0])); r = json.load(open(os.path.join(HERE, "dmrg", f"{m}_N{N}_chi{chi}{tag}_analysis.json")))
            c = _changes(a, r); chi2 = g[0].split("_tr")[1].split("_")[0]
            sc = lambda k: max(abs(a[s_]["ope"][k] / r[s_]["ope"][k] - 1) for s_ in ("C", "G"))
            parts.append(f"at floor {fl}, OPE ratios move by at most {100 * max(sc(k) for k in CORE[:3]):.2f}% in the scalar "
                         f"channels and {100 * max(sc(k) for k in CORE[3:]):.1f}% in the T channels, dimensions by "
                         f"{max(c['C'][0], c['G'][0]):.3f}, fidelities by {max(c['C'][2], c['G'][2]):.1e}")
        if not parts: return "(control not run)"
        return (f"Truncating the model-{m} ground state at N = {N} from χ = {chi} to {chi2} before the reconstruction "
                "is a stronger cut than the one between χ = 1600 and exact. Under it, " + "; ".join(parts) + ".")


    def cost_table(logs=("dmrg_gate12.log", "dmrg_prod.log", "dmrg_lowcheck.log", "dmrg_floor.log", "dmrg_chi12.log")):
        """wall time and peak memory per job, read from the queue logs (/usr/bin/time -l)."""
        out = ["| job | wall time (min) | peak memory (GB) | log |", "|---|---|---|---|"]
        for lg in logs:
            p = os.path.join(HERE, lg)
            if not os.path.exists(p): continue
            job = real = None
            for line in open(p):
                if line.startswith("--- ") and not line.startswith("--- rc"):
                    job = line[4:].rsplit(" (", 1)[0].strip()
                elif line.strip().endswith(" real") or " real " in line:
                    real = float(line.split()[0])
                elif "peak memory footprint" in line and job:
                    out.append(f"| {job} | {real / 60:.0f} | {int(line.split()[0]) / 1e9:.1f} | `{lg}` |"); job = None
        return "\n".join(out)

    def main():
        for f in (gate_table, control_table, spectrum_table, ope_table, lambda: disc_table("C"), lambda: disc_table("G"), fid_table, mix_table,
                  lambda: disc_table("C", "1e-12"), lambda: disc_table("G", "1e-12"), floor_shift_table):
            print(f()); print()

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_mps():
    """Scheme F at the DMRG sizes (Ising model A): one self-consistent run per (N, chi), as ../mps_dipole.py, with the
complement cap added.

In the chain (../mps_drec.py) the cap of l orbitals is the bottom cap, sites 0..2l-1, and its K is stored in the
low-rank form K = kappa_f 1 + sum_k (kappa_k - kappa_f)|k><k| with |k> the GS left Schmidt states at bond 2l.
That form already contains the kernel at the floor kappa_f = -log 1e-14, so the complement of the cap l_F, the top
N - l_F orbitals, enters as the bottom cap of N - l_F orbitals at bond 2(N - l_F): the rotation average does not
distinguish top from bottom caps.  For even N, l_F = N/2 - 1 and N - l_F = N/2 + 1.

Run (identical to mps_dipole.main except for the cap list and the output path):
  ground state, raw basis, hemisphere dipole Lam_raw, rotation-averaged caps (h-2, h-1, h, h+1), OPE elements R_*.
usage: OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_mps.py N chi [chi_b]
       -> full_modular/data/kbar_mps_N{N}_chi{chi}_dipF.npz ; analysis: fm_mps_analyse.py

[research file: eb_drec/full_modular/fm_mps.py]
    """
    import os, sys, time
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_mps.py')))
    EB = os.path.dirname(HERE)
    sys.path.insert(0, EB)
    _mps_drec = dmrg.mps_drec(); Chain, build_raw, kbar_mps, ope_raw = _mps_drec.Chain, _mps_drec.build_raw, _mps_drec.kbar_mps, _mps_drec.ope_raw   # was: from mps_drec import Chain, build_raw, kbar_mps, ope_raw
    _mps_dipole = dmrg.mps_dipole(); dipole_mps = _mps_dipole.dipole_mps   # was: from mps_dipole import dipole_mps


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        assert N % 2 == 0
        zs = tuple(int(x) for x in os.environ.get("EB_DIP_Z", "1").split(","))
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2
        E, gs, st = ch.ground_state(chi)
        log(f"N={N} chi={chi}: E={E:.12f} max chi {max(gs.chi)} trunc {st['max_trunc_err'][-1]:.1e} sweeps {len(st['E'])}")
        caps = [h - 2, h - 1, h, h + 1]
        for c in caps:
            S2 = gs.get_SL(2 * c) ** 2; S2 = S2 / S2.sum()
            log(f"  cap {c}: Schmidt rank {len(S2)}, smallest p {S2.min():.1e}, weight below 1e-14 {S2[S2 < 1e-14].sum():.1e}")
        states, labels, keys = build_raw(ch, gs, chi_b, log)
        log("  basis built")
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        path = os.path.join(HERE, "data", f"kbar_mps_N{N}_chi{chi}_dipF.npz")
        out = dict(dipole_mps(ch, gs, states, labels, h, chi_b, zs, log))
        np.savez(path, **out, N=N, chi=chi, chi_b=chi_b, E0=E, trunc=st["max_trunc_err"][-1])     # checkpoint
        log(f"  checkpoint -> {os.path.basename(path)}")
        out.update(kbar_mps(ch, gs, states, labels, caps, chi_b, log))
        log("  caps done")
        out.update(ope_raw(ch, states, labels, chi_b, log))
        out.update(E0=E, chi=chi, chi_b=chi_b, trunc=st["max_trunc_err"][-1], caps=np.array(caps),
                   schmidt=np.array([gs.get_SL(2 * c).min() ** 2 for c in caps]))
        np.savez(path, **out)
        log(f"done -> {os.path.relpath(path, EB)}  basis {len(out['L'])}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def fm_mps_analyse():
    """Schemes C, G and F from a fm_mps.py run: five OPE estimators before projection, and f_ssT, f_eeT after the
descendant projection with the hemisphere generator (as ../ope_mps_analyze.py and ../ope_mps_desc.py).

  C, G : caps (h-2, h-1, h), conditions (V, dA, C) / (V, dA, G)  (ope_gs.lam);
  F    : D = (Kbar_{h-1} - Kbar_{h+1}) / Vhat(h-1),  Vhat = -2 pi cot theta  (fm_drec.geo_hat).
Gaps are in uncalibrated D units (for F these are the raw dimensions).  The vacuum residual of Khat checks purity.
Checks against production (C and G): ../data/ope_mps_desc_N{N}_chi{chi}.json (projected) when present.
usage: ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_mps_analyse.py file_dipF.npz [...]
       -> full_modular/data/fm_mps_N{N}_chi{chi}.json

[research file: eb_drec/full_modular/fm_mps_analyse.py]
    """
    import os, sys, json
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_mps_analyse.py')))
    EB = os.path.dirname(HERE)
    sys.path.insert(0, EB); sys.path.insert(0, HERE)
    _ope_gs = bootstrap.ope_gs(); lam, S15, REF = _ope_gs.lam, _ope_gs.S15, _ope_gs.REF   # was: from ope_gs import lam, S15, REF
    _fm_drec = bootstrap.fm_drec(); geo_hat = _fm_drec.geo_hat   # was: from fm_drec import geo_hat


    def lowest_orth(Dsec, dsec):
        Q = np.eye(len(dsec)) - np.outer(dsec, dsec); U, sv, _ = np.linalg.svd(Q); Cq = U[:, sv > 0.5]
        e, W = np.linalg.eigh(Cq.T @ Dsec @ Cq); return Cq @ W[:, 0], e[0]


    def analyse(path):
        d = np.load(path); N = int(d["N"]); L, Z, P, C = d["L"], d["z2"], d["P"], d["C"]; h = N // 2
        R = {"z0": d["R_z0"], "x0": d["R_x0"], "z2": d["R_z2"], "x2": d["R_x2"]}
        Lam = C.T @ d["Lam_raw"] @ C; Lam = 0.5 * (Lam + Lam.T)
        Vh = geo_hat(h - 1, N)["V"]
        Ds = {}
        for name, cd in (("C", ("V", "dA", "C")), ("G", ("V", "dA", "G"))):
            cc = (h - 2, h - 1, h); Ds[name] = sum(wi * d[f"kbar{x}"] for x, wi in zip(cc, lam(cc, N, cd)))
        Khat = d[f"kbar{h - 1}"] - d[f"kbar{h + 1}"]; Ds["F"] = Khat / Vh
        res = {"N": N, "chi": int(d["chi"]), "trunc": float(d["trunc"]), "Vhat": Vh, "lF": h - 1,
               "schmidt_min_p": d["schmidt"].tolist() if "schmidt" in d.files else None}
        for name, D in Ds.items():
            n = D.shape[0]; ev = np.zeros(n); U = np.zeros((n, n))
            for key in set(zip(L.tolist(), Z.tolist(), P.tolist())):
                ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
            order = np.argsort(ev)
            pick = lambda l, z, k, p=None: [i for i in order if L[i] == l and Z[i] == z and (p is None or P[i] == p)][k]
            ir = {"0": pick(0, 1, 0, 1), "s": pick(0, -1, 0, 1), "e": pick(0, 1, 1, 1), "T": pick(2, 1, 0),
                  "ds": pick(1, -1, 0), "de": pick(1, 1, 0)}
            iiT = np.nonzero((L == 2) & (Z == 1) & (P == P[ir["T"]]))[0]

            def ratios(vT):
                c = {k: C @ U[:, ir[k]] for k in ("0", "s", "e")}; c["T"] = C @ vT
                me = lambda a, op, b: float(c[a] @ (R[op] @ c[b]))
                for k, op in (("s", "z0"), ("e", "x0"), ("T", "x2")):
                    if me("0", op, k) < 0: c[k] = -c[k]
                return {"f_sse": abs(me("s", "z0", "e") / me("0", "z0", "s")),
                        "f_sse[nx]": abs((me("s", "x0", "s") - me("0", "x0", "0")) / me("0", "x0", "e")),
                        "f_eee": abs((me("e", "x0", "e") - me("0", "x0", "0")) / me("0", "x0", "e")),
                        "f_ssT": abs(S15 * me("s", "z2", "T") / me("0", "z0", "s")),
                        "f_eeT": abs(S15 * me("e", "x2", "T") / me("0", "x0", "e"))}
            row = {"old": ratios(U[:, ir["T"]]), "gaps": {k: float(ev[i] - ev[ir["0"]]) for k, i in ir.items() if k != "0"}}
            dv = Lam @ U[:, ir["de"]]; dT = dv[iiT] / np.linalg.norm(dv[iiT])
            t, _ = lowest_orth(D[np.ix_(iiT, iiT)], dT); vT = np.zeros(n); vT[iiT] = t
            u1 = (Lam @ U[:, ir["e"]]) * (L == 1)
            row["hemi"] = dict(ratios(vT), F_deps_from_eps=float((U[:, ir["de"]] @ u1) ** 2 / (u1 @ u1)),
                               overlap_with_old_T=float((U[:, ir["T"]] @ vT) ** 2))
            res[name] = row
        # purity check: Khat annihilates the vacuum (raw state 0 is |0>; orthonormal coords by least squares)
        u0, *_ = np.linalg.lstsq(C, np.eye(C.shape[0])[:, 0], rcond=None)
        u0 = u0 / np.linalg.norm(u0)
        res["vac_residual"] = float(np.linalg.norm(Khat @ u0) / np.linalg.norm(Khat, 2))
        prod = os.path.join(EB, "data", f"ope_mps_desc_N{N}_chi{res['chi']}.json")
        if os.path.exists(prod):
            p = json.load(open(prod))
            res["check_vs_production"] = max(abs(res[k]["hemi"][q] - p[g]["hemi"][q]) for k, g in (("C", "grow_C"), ("G", "grow_G"))
                                              for q in ("f_ssT", "f_eeT"))
        out = os.path.join(HERE, "data", f"fm_mps_N{N}_chi{res['chi']}.json")
        json.dump(res, open(out, "w"), indent=1)
        print(f"N={N} chi={res['chi']} trunc {res['trunc']:.1e}: vacuum residual of Khat {res['vac_residual']:.1e}, "
              f"C/G projected vs production {res.get('check_vs_production', 'n/a')}")
        print(f"  {'':8s} " + " ".join(f"{k:>10s}" for k in REF) + "   proj f_ssT  proj f_eeT  | gaps s e T ds de")
        for k in ("C", "G", "F"):
            r = res[k]
            print(f"  {k:8s} " + " ".join(f"{r['old'][q]:10.4f}" for q in REF) + f"   {r['hemi']['f_ssT']:10.4f}  {r['hemi']['f_eeT']:10.4f}"
                  + "  | " + " ".join(f"{r['gaps'][q]:.3f}" for q in ("s", "e", "T", "ds", "de")))
        return res

    def main():
        for p in sys.argv[1:]:
            analyse(p)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_mps_model():
    """Scheme F at N = 18 by DMRG for the Ising Hamiltonians B, V2, MV, from their saved ground states.

Follows ../examples/ising_variants/dmrg_model.refloor at the production floor 1e-14:
  saved GS (IV_DMRG_STATES/<M>_N<N>_chi<chi>/0.pkl) -> raw basis (mps_drec.build_raw) -> caps (h-2, h-1, h, h+1)
  (mps_drec.kbar_mps; cap h+1 = complement of the cap l_F = h-1, see fm_mps.py);
  OPE elements R_*, Hamiltonian overlaps ov_* and H data are reused from the production run dmrg/<M>_N<N>_chi<chi>.npz.
Analysis as dmrg_model.analyze (T-calibrated dimensions, |f|, fidelities) for C, G and
  F : D = (Kbar_{h-1} - Kbar_{h+1}) / Vhat(h-1).
Check: C and G reproduce dmrg/<M>_N<N>_chi<chi>_analysis.json, and the orthonormalisation C matches production.
usage: OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_mps_model.py MODEL N chi
       -> full_modular/data/mps_<M>_N<N>_chi<chi>_F.npz and _analysis.json

[research file: eb_drec/full_modular/fm_mps_model.py]
    """
    import os, sys, json, time, pickle
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_mps_model.py')))
    EB = os.path.dirname(HERE)
    IV = os.path.join(EB, "examples", "ising_variants")
    sys.path.insert(0, IV); sys.path.insert(0, HERE)
    DM = globals()['dmrg_model']()   # was: import dmrg_model as DM
    _fm_drec = bootstrap.fm_drec(); geo_hat = _fm_drec.geo_hat   # was: from fm_drec import geo_hat


    def build(model, N, chi):
        mps_drec = dmrg.mps_drec()   # was: import mps_drec
        mps_drec.ising_problem = lambda NN, alpha, sector: DM.model_problem(NN, model)
        _mps_drec = dmrg.mps_drec(); Chain, build_raw, kbar_mps = _mps_drec.Chain, _mps_drec.build_raw, _mps_drec.kbar_mps   # was: from mps_drec import Chain, build_raw, kbar_mps
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2; caps = [h - 2, h - 1, h, h + 1]
        src = os.path.join(IV, "dmrg", f"{model}_N{N}_chi{chi}")
        p = os.path.join(DM.STATES, f"{model}_N{N}_chi{chi}", "0.pkl")
        own = os.path.join(HERE, "dmrg_states", f"{model}_N{N}_chi{chi}", "0.pkl")
        if not os.path.exists(p):                  # production state not saved (N = 16): redo the GS as dmrg_model.compute
            p = own
            if not os.path.exists(p):
                _hdmrg_ope = dmrg.hdmrg_ope(); run = _hdmrg_ope.run   # was: from hdmrg_ope import run
                E0, psi, tr = run(ch, chi, ch.occ)
                os.makedirs(os.path.dirname(p), exist_ok=True); pickle.dump((E0, psi, tr), open(p, "wb"))
                log(f"GS recomputed: E={E0:.10f} trunc {tr:.1e} max chi {max(psi.chi)}")
        E0 = pickle.load(open(p, "rb"))[0]
        log(f"GS from {p}: E0 - production E0 = {E0 - float(np.load(src + '.npz')['E0']):+.1e}")
        gs = pickle.load(open(p, "rb"))[1]
        for c in caps:
            S2 = gs.get_SL(2 * c) ** 2; S2 = S2 / S2.sum()
            log(f"  cap {c}: Schmidt rank {len(S2)}, smallest p {S2.min():.1e}")
        states, labels, keys = build_raw(ch, gs, chi, log)
        new = kbar_mps(ch, gs, states, labels, caps, chi, log)
        out = dict(np.load(src + ".npz"))
        dC = float(np.abs(np.abs(new["C"]) - np.abs(out["C"])).max())
        log(f"Gram/basis vs production: max |dC| {dC:.1e}")
        # The orthonormal basis comes from eigh of the Gram blocks, so its vectors carry arbitrary signs.
        # R_*, ov_* and C are production's; express the new caps in production's basis,
        # O_jk = <e_j^prod | e_k^new> = (C_prod^T G0 C_new)_jk,  Kbar_prod-basis = O Kbar_new O^T.
        O = out["C"].T @ new["G0"] @ new["C"]
        flips = int((np.diag(O) < 0).sum())
        log(f"basis overlap with production: {flips} sign flips, max |O - sign diag| "
            f"{np.abs(O - np.diag(np.sign(np.diag(O)))).max():.1e}, max |O O^T - 1| {np.abs(O @ O.T - np.eye(len(O))).max():.1e}")
        for c in caps:
            out[f"kbar{c}"] = O @ new[f"kbar{c}"] @ O.T
        out["check_dC"] = dC
        path = os.path.join(HERE, "data", f"mps_{model}_N{N}_chi{chi}_F.npz")
        np.savez(path, **out)
        return path, src


    def analyze(path, src):
        _ope_gs = bootstrap.ope_gs(); lam = _ope_gs.lam   # was: from ope_gs import lam
        d = np.load(path); Hj = json.load(open(src + "_H.json"))
        N = int(d["N"]); L, Z, P, C = d["L"], d["z2"], d["P"], d["C"]; h = N // 2; caps = (h - 2, h - 1, h)
        R = {k: d[f"R_{k}"] for k in ("z0", "x0", "z2", "x2")}
        Vh = geo_hat(h - 1, N)["V"]
        Ds = {s: sum(wi * d[f"kbar{x}"] for x, wi in zip(caps, lam(caps, N, ("V", "dA", s)))) for s in ("C", "G")}
        Ds["F"] = (d[f"kbar{h - 1}"] - d[f"kbar{h + 1}"]) / Vh
        res = {"model": str(d["model"]), "N": N, "chi": int(d["chi"]), "Vhat": Vh, "check_dC": float(d["check_dC"]),
               "H": {"ope": Hj["ope_H"]}}
        for sch, D in Ds.items():
            n = D.shape[0]; ev = np.zeros(n); U = np.zeros((n, n))
            for key in set(zip(L.tolist(), Z.tolist(), P.tolist())):
                ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
                e, u = np.linalg.eigh(D[np.ix_(ii, ii)]); ev[ii] = e; U[np.ix_(ii, ii)] = u
            coef = C @ U; pk = {}
            for nm, l, z, p, k in DM.LEV:
                idx = [i for i in np.argsort(ev) if L[i] == l and Z[i] == z and P[i] == p]
                pk[nm] = idx[k] if k < len(idx) else None
            e0, eT = ev[pk["0"]], ev[pk["T"]]
            c = {nm: coef[:, pk[nm]].copy() for nm in ("0", "sigma", "eps", "T", "d2eps")}
            m = lambda a, o, b: float(c[a] @ R[o] @ c[b])
            zs, xe, x00 = m("0", "z0", "sigma"), m("0", "x0", "eps"), m("0", "x0", "0")
            ope = {"f_sse": m("sigma", "z0", "eps") / zs, "f_sse[nx]": (m("sigma", "x0", "sigma") - x00) / xe,
                   "f_eee": (m("eps", "x0", "eps") - x00) / xe, "f_ssT": DM.S15 * m("sigma", "z2", "T") / zs,
                   "f_eeT": DM.S15 * m("eps", "x2", "T") / xe}
            res[sch] = {"Delta": {nm: float(3 * (ev[i] - e0) / (eT - e0)) for nm, i in pk.items() if i is not None},
                        "raw": {nm: float(ev[i] - e0) for nm, i in pk.items() if i is not None},
                        "ope": {k: abs(v) for k, v in ope.items()},
                        "fid": {nm: float((d[f"ov_{DM.HK[nm]}"] @ c[nm]) ** 2) for nm in DM.HK},
                        "w_T_d2eps": float((d["ov_d2e0"] @ c["T"]) ** 2)}
        prod = json.load(open(src + "_analysis.json"))
        res["check_CG_vs_production"] = max(abs(res[s]["ope"][k] - prod[s]["ope"][k]) for s in ("C", "G") for k in res[s]["ope"])
        json.dump(res, open(path.replace(".npz", "_analysis.json"), "w"), indent=1)
        print(f"{res['model']} N={N} chi={res['chi']}: |dC| {res['check_dC']:.1e}, C/G vs production {res['check_CG_vs_production']:.1e}")
        keys = ("f_sse", "f_sse[nx]", "f_eee", "f_ssT", "f_eeT")
        print(f"  {'':4s} " + " ".join(f"{k:>10s}" for k in keys))
        print(f"  {'H':4s} " + " ".join(f"{abs(res['H']['ope'][k]):10.4f}" for k in keys))
        for s in ("C", "G", "F"):
            print(f"  {s:4s} " + " ".join(f"{res[s]['ope'][k]:10.4f}" for k in keys)
                  + f"   fid T {res[s]['fid']['T']:.4f}  raw s {res[s]['raw']['sigma']:.3f} e {res[s]['raw']['eps']:.3f} T {res[s]['raw']['T']:.3f}")
        return res


    def realign(model, N, chi):
        """Repair an output written before the basis alignment in build() existed (V2 N=18 on 2026-12-14).
        The run's own C was not saved, so the per-block signs s are fitted from the caps shared with production,
        s_a s_b Kbar_new = Kbar_prod for caps h-2, h-1, h, and then applied to every cap, including the complement h+1."""
        import itertools
        src = os.path.join(IV, "dmrg", f"{model}_N{N}_chi{chi}")
        path = os.path.join(HERE, "data", f"mps_{model}_N{N}_chi{chi}_F.npz")
        q = np.load(src + ".npz"); out = dict(np.load(path)); h = N // 2
        L, Z, P = out["L"], out["z2"], out["P"]; s = np.ones(len(L)); worst = 0.0
        for key in sorted(set(zip(L.tolist(), Z.tolist(), P.tolist()))):
            ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
            best = None
            for sg in itertools.product((1.0, -1.0), repeat=len(ii) - 1):
                v = np.array((1.0,) + sg)
                r = max(np.abs(np.outer(v, v) * out[f"kbar{c}"][np.ix_(ii, ii)] - q[f"kbar{c}"][np.ix_(ii, ii)]).max()
                        for c in (h - 2, h - 1, h))
                if best is None or r < best[0]:
                    best = (r, v)
            s[ii] = best[1]; worst = max(worst, best[0])
            if (best[1] < 0).any():
                print(f"  block {key}: signs {best[1].astype(int).tolist()}, residual {best[0]:.1e}")
        for c in (h - 2, h - 1, h, h + 1):
            out[f"kbar{c}"] = np.outer(s, s) * out[f"kbar{c}"]
        print(f"realigned {path}: {int((s < 0).sum())} sign flips, worst cap residual after alignment {worst:.1e}")
        np.savez(path, **out)
        return path, src

    def main():
        model, N, chi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        if len(sys.argv) > 4 and sys.argv[4] == "--realign":
            analyze(*realign(model, N, chi))
        else:
            analyze(*build(model, N, chi))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_refloor():
    """Floor test for the DMRG entries of scheme F in tab:isingmodels (the test that sets the dashes for C and G).

Production test for C and G (../examples/ising_variants/dmrg_model.refloor and make_dmrg_tables.floor_shift_table):
recompute the cap matrices at p_min = 1e-12 from the saved ground state and the same raw basis, reuse the OPE
elements, overlaps and H data, and compare  100 (f_rec(1e-12) - f_rec(1e-14)) / f_H  with 20 percentage points.
Here the same test for F = (Kbar_{h-1} - Kbar_{h+1}) / Vhat(h-1), with the caps h-2, h-1, h, h+1 at both floors in one
pass: the floor enters K only through kappa_f and kappa_k = -log max(S_k^2, p_min), so one pair environment serves
both floors.

States: B, V2, MV as fm_mps_model.py (production states, chi 1600 at N = 16 and 2000 at N = 18).  Model A uses
../data/hdmrg_desc_N<N>_chi<chi>/0.pkl, the ground states of ../examples/ising_variants/dmrg/A_N<N>_chi<chi>, which is
what production refloored for model A.  The printed A entries of F use chi 2400, whose ground state was not saved.
The new caps are rotated into production's orthonormal basis, O = C_prod^T G0 C_new (see fm_mps_model.build).
Checks: C and G at each floor against production dmrg/<M>_N<N>_chi<chi>{,_f1e-12}_analysis.json; F at 1e-14 against
data/mps_<M>_N<N>_chi<chi>_F_analysis.json (B, V2, MV).
Model A also gets the hemisphere dipole at 1e-14, held fixed as in tab:fullscan, for the projected f_ssT and f_eeT.
usage: OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_refloor.py MODEL N chi
       -> data/refloor_<M>_N<N>_chi<chi>_p<floor>.npz and _analysis.json (A: also _proj.json); summary data/refloor_<M>_N<N>_chi<chi>.json

[research file: eb_drec/full_modular/fm_refloor.py]
    """
    import os, sys, json, time, pickle
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_refloor.py')))
    EB = os.path.dirname(HERE)
    IV = os.path.join(EB, "examples", "ising_variants")
    sys.path.insert(0, IV); sys.path.insert(0, HERE)
    DM = globals()['dmrg_model']()   # was: import dmrg_model as DM
    FMM = globals()['fm_mps_model']()   # was: import fm_mps_model as FMM

    FLOORS = (1e-14, 1e-12)
    KEYS = ("f_sse", "f_sse[nx]", "f_eee", "f_ssT", "f_eeT")


    def kbar_floors(ch, gs, states, labels, caps, chi_b, floors, log=print):
        """mps_drec.kbar_mps at several floors at once (same arithmetic per floor)."""
        _mps_drec = dmrg.mps_drec(); apply, gs_projections = _mps_drec.apply, _mps_drec.gs_projections   # was: from mps_drec import apply, gs_projections
        from tenpy.networks.mps import MPSEnvironment
        import tenpy.linalg.np_conserved as npc
        bonds = [2 * c for c in caps]; KFs = [-np.log(f) for f in floors]; kaps = []
        for f, KF in zip(floors, KFs):
            kap = {}
            for n in bonds:
                S2 = gs.get_SL(n) ** 2; S2 = S2 / S2.sum()
                kap[n] = -np.log(np.maximum(S2, f)) - KF
            kaps.append(kap)

        def pair_multi(vi, vj, Xi, Xj):
            env = MPSEnvironment(vi, vj); nrm = vi.norm * vj.norm; out = [dict() for _ in floors]
            for n in sorted(bonds, reverse=True):
                RP = env.get_RP(n - 1)
                for q, kap in enumerate(kaps):
                    Y = npc.tensordot(Xi[n].conj().scale_axis(kap[n], "vR"), Xj[n], axes=("vR", "vR*"))
                    Y = Y.scale_axis(vi.get_SL(n), "vR*").scale_axis(vj.get_SL(n), "vR")
                    out[q][n] = nrm * npc.inner(Y, RP, axes=[["vR*", "vR"], ["vL*", "vL"]])
            return out

        nraw = len(states); L = labels[:, 0]; Z = labels[:, 1]; P = labels[:, 2]
        same = (L[:, None] == L[None, :]) & (Z[:, None] == Z[None, :]) & (P[:, None] == P[None, :])
        G0 = np.zeros((nraw, nraw)); tot = [{c: np.zeros((nraw, nraw)) for c in caps} for _ in floors]
        ix = np.arange(nraw); vecs = list(states); t0 = time.time()
        for m in range(0, int(L.max()) + 1):
            if m > 0:
                keep = [k for k, i in enumerate(ix) if L[i] >= m]
                Jp = ch.jplus_mpo(); new = []
                for k in keep:
                    i = ix[k]; v = apply(Jp, vecs[k], chi_b); v.norm /= np.sqrt(L[i] * (L[i] + 1) - (m - 1) * m)
                    new.append(v)
                ix = ix[keep]; vecs = new
            X = [gs_projections(gs, v, bonds) for v in vecs]
            Gm = np.zeros((len(ix), len(ix))); Km = [{c: np.zeros((len(ix), len(ix))) for c in caps} for _ in floors]
            for a in range(len(ix)):
                for b in range(a, len(ix)):
                    i, j = ix[a], ix[b]
                    if not same[i, j]:
                        continue
                    ov = (vecs[a].overlap(vecs[b])).real
                    els = pair_multi(vecs[a], vecs[b], X[a], X[b])
                    Gm[a, b] = Gm[b, a] = ov
                    for q in range(len(floors)):
                        for c in caps:
                            Km[q][c][a, b] = Km[q][c][b, a] = (KFs[q] * ov + els[q][2 * c]).real
            fac = np.ones((len(ix), len(ix))) if m == 0 else (1.0 + P[ix][:, None] * P[ix][None, :])
            for q in range(len(floors)):
                for c in caps:
                    tot[q][c][np.ix_(ix, ix)] += Km[q][c] * fac
            if m == 0:
                G0 = Gm.copy()
            log(f"  sector M={m}: {len(ix)} states ({time.time()-t0:.0f}s)")
        keys = sorted(set(map(tuple, labels.tolist())))
        cols, Lo = [], []
        for key in keys:
            ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
            w, U = np.linalg.eigh(G0[np.ix_(ii, ii)])
            k = w > 1e-10 * w.max()
            cols.append((ii, U[:, k] / np.sqrt(w[k]))); Lo += [key[0]] * k.sum()
        C = np.zeros((nraw, len(Lo))); c0 = 0
        for ii, Cblk in cols:
            C[np.ix_(ii, np.arange(c0, c0 + Cblk.shape[1]))] = Cblk; c0 += Cblk.shape[1]
        out = {"C": C, "G0": G0, "kbar": {}}
        for q, f in enumerate(floors):
            out["kbar"][f] = {}
            for c in caps:
                kb = tot[q][c] * same / (2 * L[:, None] + 1)
                kb = C.T @ ((kb + kb.T) / 2) @ C
                out["kbar"][f][c] = (kb + kb.T) / 2
        return out


    def main(model, N, chi):
        mps_drec = dmrg.mps_drec()   # was: import mps_drec
        mps_drec.ising_problem = lambda NN, alpha, sector: DM.model_problem(NN, model)
        _mps_drec = dmrg.mps_drec(); Chain, build_raw = _mps_drec.Chain, _mps_drec.build_raw   # was: from mps_drec import Chain, build_raw
        _mps_dipole = dmrg.mps_dipole(); dipole_mps = _mps_dipole.dipole_mps   # was: from mps_dipole import dipole_mps
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2; caps = [h - 2, h - 1, h, h + 1]; tag = f"{model}_N{N}_chi{chi}"
        src = os.path.join(IV, "dmrg", tag)
        if model == "A":
            p = os.path.join(EB, "data", f"hdmrg_desc_N{N}_chi{chi}", "0.pkl")
        else:
            p = os.path.join(DM.STATES, tag, "0.pkl")
            if not os.path.exists(p):
                p = os.path.join(HERE, "dmrg_states", tag, "0.pkl")
        E0, gs, tr = pickle.load(open(p, "rb"))
        base = dict(np.load(src + ".npz"))
        log(f"GS from {p}: E0 - production E0 = {E0 - float(base['E0']):+.1e}, trunc {tr:.1e}")
        for c in caps:
            S2 = gs.get_SL(2 * c) ** 2; S2 = S2 / S2.sum()
            log(f"  cap {c}: Schmidt rank {len(S2)}, smallest p {S2.min():.1e}, "
                f"weight in [1e-14, 1e-12) {S2[(S2 >= 1e-14) & (S2 < 1e-12)].sum():.1e} on {int(((S2 >= 1e-14) & (S2 < 1e-12)).sum())} states")
        states, labels, keys = build_raw(ch, gs, chi, log)
        new = kbar_floors(ch, gs, states, labels, caps, chi, FLOORS, log)
        dC = float(np.abs(np.abs(new["C"]) - np.abs(base["C"])).max())
        O = base["C"].T @ new["G0"] @ new["C"]
        log(f"Gram/basis vs production: max |dC| {dC:.1e}; {int((np.diag(O) < 0).sum())} sign flips, "
            f"max |O - sign diag| {np.abs(O - np.diag(np.sign(np.diag(O)))).max():.1e}, max |O O^T - 1| {np.abs(O @ O.T - np.eye(len(O))).max():.1e}")
        extra = {}
        if model == "A":
            extra = dict(dipole_mps(ch, gs, states, labels, h, chi, (1,), log))
            extra.update(trunc=tr, schmidt=np.array([gs.get_SL(2 * c).min() ** 2 for c in caps]))
        summ = {"model": model, "N": N, "chi": chi, "state": os.path.relpath(p, EB), "check_dC": dC, "floors": {}}
        for f in FLOORS:
            out = dict(base); out.update(extra); out["check_dC"] = dC
            for c in caps:
                out[f"kbar{c}"] = O @ new["kbar"][f][c] @ O.T
            path = os.path.join(HERE, "data", f"refloor_{tag}_p{f:.0e}.npz"); np.savez(path, **out)
            res = FMM.analyze(path, src if f == 1e-14 else f"{src}_f{f:.0e}")
            row = {s: res[s]["ope"] for s in ("C", "G", "F")}
            row.update(H=res["H"]["ope"], check_CG_vs_production=res["check_CG_vs_production"],
                       fid_T={s: res[s]["fid"]["T"] for s in ("C", "G", "F")})
            if model == "A":
                FA = globals()['fm_mps_analyse']()   # was: import fm_mps_analyse as FA
                pr = FA.analyse(path)
                written = os.path.join(HERE, "data", f"fm_mps_N{N}_chi{chi}.json")
                os.replace(written, path.replace(".npz", "_proj.json"))
                row["proj"] = {s: {k: pr[s]["hemi"][k] for k in ("f_ssT", "f_eeT")} for s in ("C", "G", "F")}
                row["vac_residual"] = pr["vac_residual"]
            summ["floors"][f"{f:.0e}"] = row
        old = os.path.join(HERE, "data", f"mps_{tag}_F_analysis.json")
        if os.path.exists(old):
            o = json.load(open(old))
            summ["check_F14_vs_stored"] = max(abs(summ["floors"]["1e-14"]["F"][k] - o["F"]["ope"][k]) for k in KEYS)
        a, b = summ["floors"]["1e-14"], summ["floors"]["1e-12"]
        summ["shift_pp"] = {s: {k: 100 * (b[s][k] - a[s][k]) / abs(a["H"][k]) for k in KEYS} for s in ("C", "G", "F")}
        json.dump(summ, open(os.path.join(HERE, "data", f"refloor_{tag}.json"), "w"), indent=1)
        print(f"{tag}: C/G vs production at 1e-14 {a['check_CG_vs_production']:.1e}, at 1e-12 {b['check_CG_vs_production']:.1e}; "
              f"F(1e-14) vs stored {summ.get('check_F14_vs_stored', float('nan')):.1e}")
        print("  shift 100 (f(1e-12) - f(1e-14)) / f_H, percentage points:")
        print(f"  {'':4s} " + " ".join(f"{k:>10s}" for k in KEYS))
        for s in ("C", "G", "F"):
            print(f"  {s:4s} " + " ".join(f"{summ['shift_pp'][s][k]:+10.2f}" for k in KEYS))

    def _run():
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def h_eps_desc():
    """Hamiltonian-state |f_eeT| with |T_sel> at the DMRG sizes: the dotted H entries of the projected A rows in tab:isingmodels.

../hdmrg_desc.py computed |0>, |sigma>, |d eps>, |T>, |d2 eps> (model A, pickled in ../data/hdmrg_desc_N<N>_chi<chi>/) and
the mixing angle phi of |T_sel> = cos(phi)|T> + sin(phi)|d2 eps> (M = 0 components by J-, unit norm), but not |eps>.
Here |eps> = lowest (2Lz=0, Z2=+) state orthogonal to |0>, as ../hdmrg_ope.py, pickled to dmrg_states/A_N<N>_chi<chi>/e.pkl.
  f_eeT     = |S15 <eps|n^x_20|T> / <0|n^x_00|eps>|                  (unprojected, |T_H>)
  f_eeT_sel = |S15 <eps|n^x_20|T_sel> / <0|n^x_00|eps>|              (projected row, phi from hdmrg_desc json)
Checks: the redone J- lowering reproduces hdmrg_desc's <s|z2|T>, <s|z2|d2e> and K_primary_f_ssT; f_sse and the unprojected
f_eeT against ../examples/ising_variants/dmrg/A_N<N>_chi<chi>_H.json where it exists, else the ED values passed by hand.
usage: OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/h_eps_desc.py N chi
       -> full_modular/data/h_eps_desc_N<N>_chi<chi>.json

[research file: eb_drec/full_modular/h_eps_desc.py]
    """
    import os, sys, json, time, pickle
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/h_eps_desc.py')))
    EB = os.path.dirname(HERE)
    sys.path.insert(0, EB)
    _mps_drec = dmrg.mps_drec(); Chain, apply = _mps_drec.Chain, _mps_drec.apply   # was: from mps_drec import Chain, apply
    _mps_dipole = dmrg.mps_dipole(); jminus_mpo = _mps_dipole.jminus_mpo   # was: from mps_dipole import jminus_mpo
    _hdmrg_ope = dmrg.hdmrg_ope(); run = _hdmrg_ope.run   # was: from hdmrg_ope import run

    S15 = np.sqrt(15 / 8)


    def main(N, chi):
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); sd = os.path.join(EB, "data", f"hdmrg_desc_N{N}_chi{chi}")
        desc = json.load(open(sd + ".json")); chi_b = desc.get("chi_b", chi)
        st, E = {}, {}
        for k in ("0", "s", "T", "d2e"):
            E[k], st[k], _ = pickle.load(open(os.path.join(sd, k + ".pkl"), "rb"))
            assert abs(E[k] - desc["E"][k]) < 1e-12
        own = os.path.join(HERE, "dmrg_states", f"A_N{N}_chi{chi}"); os.makedirs(own, exist_ok=True); pe = os.path.join(own, "e.pkl")
        if os.path.exists(pe):
            E["e"], st["e"], tre = pickle.load(open(pe, "rb")); log(f"eps loaded: E={E['e']:.10f}")
        else:
            E["e"], st["e"], tre = run(ch, chi, ch.occ, ortho=[st["0"]]); pickle.dump((E["e"], st["e"], tre), open(pe, "wb"))
        D = {k: 3 * (E[k] - E["0"]) / (E["T"] - E["0"]) for k in E}
        log(f"eps: E={E['e']:.10f} trunc {tre:.1e} max chi {max(st['e'].chi)} |<0|eps>| {abs(st['0'].overlap(st['e'])):.1e}  "
            f"Delta_sigma {D['s']:.5f} Delta_eps {D['e']:.5f} gap ratio {(E['e']-E['0'])/(E['s']-E['0']):.5f}")

        Jm = jminus_mpo(ch); m0 = {}
        for k in ("T", "d2e"):
            v = st[k]
            for M in (1, 0):
                w = apply(Jm, v, chi_b); w.norm /= float(np.sqrt(np.real(w.overlap(w)))); v = w
            m0[k] = v
        me = lambda bra, a, l, ket: float(np.real(bra.overlap(apply(ch.density_mpo(a, l, 0), ket, 2 * chi))))
        a_z, a_x = me(st["0"], "z", 0, st["s"]), me(st["0"], "x", 0, st["e"])
        zT, zd = me(st["s"], "z", 2, m0["T"]), me(st["s"], "z", 2, m0["d2e"])
        xT, xd = me(st["e"], "x", 2, m0["T"]), me(st["e"], "x", 2, m0["d2e"])
        zse = me(st["s"], "z", 0, st["e"])
        phi = desc["phi"]; c, s = np.cos(phi), np.sin(phi)
        out = {"N": N, "chi": chi, "chi_b": chi_b, "E_eps": E["e"], "trunc_eps": tre, "Delta_eps": D["e"], "phi": phi,
               "me_0x0e": a_x, "me_ex2T": xT, "me_ex2d2e": xd, "f_sse": abs(zse / a_z),
               "f_eeT": abs(S15 * xT / a_x), "f_eeT_sel": abs(S15 * (c * xT + s * xd) / a_x),
               "f_ssT": abs(S15 * zT / a_z), "f_ssT_sel": abs(S15 * (c * zT + s * zd) / a_z)}
        out["check_vs_hdmrg_desc"] = {"me_0zs": a_z - desc["me_0zs"], "me_sz2T": zT - desc["me_sz2T"], "me_sz2d2e": zd - desc["me_sz2d2e"],
                                      "f_ssT_sel": out["f_ssT_sel"] - desc["K_primary_f_ssT"]}
        iv = os.path.join(EB, "examples", "ising_variants", "dmrg", f"A_N{N}_chi{chi}_H.json")
        if os.path.exists(iv):
            o = json.load(open(iv))["ope_H"]
            out["check_vs_ising_variants"] = {k: out[k] - abs(o[k]) for k in ("f_sse", "f_eeT", "f_ssT")}
        json.dump(out, open(os.path.join(HERE, "data", f"h_eps_desc_N{N}_chi{chi}.json"), "w"), indent=1)
        log("checks vs hdmrg_desc: " + "  ".join(f"{k} {v:+.1e}" for k, v in out["check_vs_hdmrg_desc"].items()))
        if "check_vs_ising_variants" in out:
            log("checks vs ising_variants H: " + "  ".join(f"{k} {v:+.1e}" for k, v in out["check_vs_ising_variants"].items()))
        log(f"N={N} chi={chi}: f_sse {out['f_sse']:.4f}  f_ssT {out['f_ssT']:.4f} sel {out['f_ssT_sel']:.4f}  "
            f"f_eeT {out['f_eeT']:.4f} sel {out['f_eeT_sel']:.4f}  (sin^2 phi {s*s:.4f})")

    def _run():
        main(int(sys.argv[1]), int(sys.argv[2]))

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def manuscript_rows():
    """Candidate N = 18 rows for Table tab:isingmodels (App. C2 of the PRL letter), in the table's own format.
Read-only: prints LaTeX rows and the checks behind them; never touches the draft.
Usage: quantum-env python -B manuscript_rows.py [floor]   (floor 1e-14 = table convention, 1e-12 = matched floor)
Model A at N = 18 comes from the paper's chi = 2400 reconstruction (data/kbar_mps_N18_chi2400_ope_ope.json) with
Hamiltonian states from data/hdmrg_ope_N18_chi2000.json, as the N = 16 row of model A does (table caption); the
T-channel Hamiltonian values come from the chi = 2000 variants run, which uses the same Hamiltonian states.

[research file: eb_drec/examples/manuscript_rows.py]
    """
    import os, sys, json
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/manuscript_rows.py')))
    sys.path.insert(0, os.path.join(HERE, "ising_variants"))
    T = globals()['make_dmrg_tables']()   # was: import make_dmrg_tables as T

    def main():
        FL = sys.argv[1] if len(sys.argv) > 1 else "1e-14"
        KEYS = ("f_sse", "f_ssT", "f_eeT")
        PAPER = {"A": ("(4.75,1)", "3.16"), "B": ("(6.5,1)", "3.862"), "V2": ("(4.75,1,0.3)", "3.587"), "MV": ("Ref.~\\cite{Mizohata:2026rbp}", "3.16")}


        def vals(m, N, fl=FL):
            r = T.ed(m, N, fl) if N <= 14 else T.dmrg(m, N, fl)
            if r is None: return None
            out = {s: {k: abs(r[s]["ope"][k]) for k in KEYS} for s in ("H", "C", "G")}
            if m == "A" and N == 18 and fl == "1e-14":            # paper's chi = 2400 reconstruction
                d = os.path.join(HERE, "..", "data")
                mp = json.load(open(os.path.join(d, "kbar_mps_N18_chi2400_ope_ope.json")))
                out["H"]["f_sse"] = abs(json.load(open(os.path.join(d, "hdmrg_ope_N18_chi2000.json")))["f_sse"])
                for s, k in (("C", "grow_C"), ("G", "grow_G")):
                    out[s] = {q: abs(mp[k][q]) for q in KEYS}
            out["chi"] = r.get("chi")
            return out


        print(f"% floor {FL}; unrounded values first, then the LaTeX row")
        for m in ("A", "B", "V2", "MV"):
            v = vals(m, 18)
            if v is None:
                print(f"% {m} N=18: not computed yet"); continue
            print(f"% {m} N=18 (chi {v['chi']}): " + " | ".join(f"{k} " + " ".join(f"{v[s][k]:.5f}" for s in "HCG") for k in KEYS))
            print(" & & & 18 & " + " & ".join(f"{v[s][k]:.3f}" for k in KEYS for s in "HCG") + r" \\")

        print("\n% checks against the App. C2 text (scheme G, f_sse excess over H, %; G/H ratios of the T channels)")
        for m in ("A", "B", "V2", "MV"):
            row = []
            for N in (14, 16, 18):
                v = vals(m, N)
                if v is None: row.append(f"N={N}: -"); continue
                row.append(f"N={N}: sse {100*(v['G']['f_sse']/v['H']['f_sse']-1):+.2f}, ssT {v['G']['f_ssT']/v['H']['f_ssT']:.3f}, eeT {v['G']['f_eeT']/v['H']['f_eeT']:.3f}")
            print(f"% {m}: " + " ; ".join(row))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


STEPS = {'gs_scale': bootstrap.gs_scale,
         'ope_gs': bootstrap.ope_gs,
         'ope_mixing': bootstrap.ope_mixing,
         'fm_drec': bootstrap.fm_drec,
         'mps_drec': dmrg.mps_drec,
         'mps_dipole': dmrg.mps_dipole,
         'hdmrg_ope': dmrg.hdmrg_ope,
         'run_drec': run_drec,
         'ope_desc': ope_desc,
         'audit_C_hgen': audit_C_hgen,
         'audit_C_alpha_scan': audit_C_alpha_scan,
         'fm_desc_model': fm_desc_model,
         'mv_pseudo': mv_pseudo,
         'tune': tune,
         'gs_scale_variants': gs_scale_variants,
         'run_model': run_model,
         'desc_model': desc_model,
         'admix': admix,
         'make_tables': make_tables,
         'ope_mps_analyze': ope_mps_analyze,
         'ope_mps_desc': ope_mps_desc,
         'hdmrg_desc': hdmrg_desc,
         'dmrg_model': dmrg_model,
         'make_dmrg_tables': make_dmrg_tables,
         'fm_mps': fm_mps,
         'fm_mps_analyse': fm_mps_analyse,
         'fm_mps_model': fm_mps_model,
         'fm_refloor': fm_refloor,
         'h_eps_desc': h_eps_desc,
         'manuscript_rows': manuscript_rows}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
