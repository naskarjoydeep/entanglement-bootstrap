"""The fuzzy four-sphere (5d) appendix: a single cap at I = 2, the free-scalar control of the orbital cut, the
preliminary two-cap test at I = 3, and the 5d Yang-Lee point.

Engine (from the fuzzy-S^4 project, verbatim): sp4 (Sp(4) = Spin(5) bases), model (FuzzyS4, the two-flavour I = 2
Hamiltonian with Sp(4) pseudopotentials), run_i2 (Fock basis, spin flip), s4flow (S4Model, the Yang-Lee line),
qian_sign_test / qian_fit / yl_norm (checks of the intra-flavour model of arXiv:2609.00148), s4dmrg and geom (the
I = 3 DMRG model of the fuzzy-S^4 defect project; its Hamiltonian terms are the stored input s4d/terms_i3A.pkl).

I = 2, exact diagonalization (venv): s4_drec (single-cap D_rec, environment S4_HX = 5.454, S4_SUFFIX = _hx5.454 for the
draft's point), s4_ope / s4_ope_full (OPE estimators; S4_THREE = 1 is the three-density trial space of the draft),
s4_desc (descendant projection), s4_drec_fibre (fibre multiplets), s4_drec_report, s4_kernel_diag, s4_charge_test;
s4_yl the 5d Yang-Lee rows; intra_model runs any of these on the intra-flavour Hamiltonian
(intra_model s4_drec, ...), compare_intra / compare_yl_intra / verify_intra compare the two models;
control_3d_singlecap the 3d single-cap control; rs_cap / rs_3d real-space caps; capgeom_d the cap geometry in any d.
Free scalar on R x S^4 (free_scalar/): chain (polar discretisation), caps, soft (band-limited field, orbital cuts),
soft_runs, soft_single, hemi, checks. I = 3, DMRG (quantum environment): s1_gate (ground states, chi ladder),
s1_report, s1_control_I2, s2_rough (two-cap D_rec), s2_report, s2_control_I2_basis. make_s4_tables_v2 writes the
draft's tab_s4_*_v2.tex. The I = 3 MPS pickles (up to 7 MB each) are not stored; s1_gate regenerates them.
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
def sp4():
    """Sp(4) = Spin(5) machinery for the S^4 lowest Landau level.

Setup.  The second Hopf map S^7 -> S^4 realizes the Zhang-Hu 4d quantum Hall LLL at
instanton number p as the degree-p holomorphic polynomials on C^4, i.e. Sym^p(C^4),
of dimension C(p+3,3).  Sp(4) acts on C^4 preserving the symplectic form

    Omega = [[0, I2], [-I2, 0]],

and sp(4) = { X = [[A, B], [C, -A^T]] : B, C symmetric }, dimension 10.

Basis / weights.  With the Cartan diag(h1, h2, -h1, -h2), the C^4 basis vectors
v1..v4 carry weights e1, e2, -e1, -e2.  A monomial z^a with |a| = p therefore has
weight (a1 - a3, a2 - a4).

C2 = sp(4) conventions (e-basis):
    simple roots  a1 = e1 - e2 (short),  a2 = 2 e2 (long)
    fundamental weights  w1 = e1,  w2 = e1 + e2
    rho = w1 + w2 = (2, 1)
    Dynkin (a,b)  <->  e-basis (a+b, b)
Scalar harmonics on S^4 = Spin(5)/Spin(4) are the symmetric traceless tensors, which
in Dynkin labels are exactly the (0,n) -- e-basis (n,n).

[research file: s4/sp4.py]
    """
    from collections import Counter
    from functools import lru_cache
    from itertools import combinations

    import numpy as np

    RHO = (2, 1)


    # ------------------------------------------------------------------ dimensions
    def dim_dynkin(a, b):
        """Weyl dimension formula for C2 in Dynkin labels."""
        return (a + 1) * (b + 1) * (a + 2 * b + 3) * (a + b + 2) // 6


    def e_to_dynkin(x1, x2):
        return (x1 - x2, x2)


    def dynkin_to_e(a, b):
        return (a + b, b)


    # --------------------------------------------------------------- LLL monomials
    @lru_cache(maxsize=None)
    def monomials(p):
        """Exponent tuples of degree p in 4 variables (the LLL basis at flux p)."""
        out = []
        for a1 in range(p + 1):
            for a2 in range(p + 1 - a1):
                for a3 in range(p + 1 - a1 - a2):
                    out.append((a1, a2, a3, p - a1 - a2 - a3))
        return tuple(sorted(out))


    def lll_weights(p):
        """Weight multiplicities of Sym^p(C^4) = the LLL, as {(w1,w2): mult}."""
        w = Counter()
        for a in monomials(p):
            w[(a[0] - a[2], a[1] - a[3])] += 1
        return dict(w)


    # ------------------------------------------------------- tensor decomposition
    def racah_speiser(lam_e, mu_weights):
        """Decompose V(lam) (x) V(mu) into Sp(4) irreps.

        Sums over the weights of mu, shifts by lam + rho, discards weights on a Weyl
        wall, and reflects the rest into the dominant chamber with the Weyl sign.
        Returns {(a,b) Dynkin: multiplicity}.
        """
        out = Counter()
        for (n1, n2), m in mu_weights.items():
            s1, s2 = lam_e[0] + n1 + RHO[0], lam_e[1] + n2 + RHO[1]
            a, b = abs(s1), abs(s2)
            if a == 0 or b == 0 or a == b:      # on a wall -> drops out
                continue
            sgn = 1
            if s1 < 0:
                sgn = -sgn
            if s2 < 0:
                sgn = -sgn
            if a < b:                            # one transposition to sort descending
                a, b = b, a
                sgn = -sgn
            out[e_to_dynkin(a - RHO[0], b - RHO[1])] += m * sgn
        return {k: v for k, v in out.items() if v != 0}


    def end_lll_decomposition(p):
        """Decompose End(LLL) = Sym^p (x) Sym^p into Sp(4) irreps."""
        return racah_speiser(dynkin_to_e(p, 0), lll_weights(p))


    # ------------------------------------------------------------- sp(4) generators
    def sp4_basis():
        """The 10 sp(4) matrices X = [[A,B],[C,-A^T]] with B, C symmetric."""
        gens = []
        for k in range(2):                       # A block: 4 generators
            for l in range(2):
                A = np.zeros((2, 2)); A[k, l] = 1.0
                X = np.zeros((4, 4))
                X[:2, :2] = A
                X[2:, 2:] = -A.T
                gens.append(X)
        for (k, l) in [(0, 0), (0, 1), (1, 1)]:  # B block: 3 (symmetric)
            B = np.zeros((2, 2)); B[k, l] = 1.0; B[l, k] = 1.0
            X = np.zeros((4, 4)); X[:2, 2:] = B
            gens.append(X)
        for (k, l) in [(0, 0), (0, 1), (1, 1)]:  # C block: 3 (symmetric)
            C = np.zeros((2, 2)); C[k, l] = 1.0; C[l, k] = 1.0
            X = np.zeros((4, 4)); X[2:, :2] = C
            gens.append(X)
        return gens


    def check_symplectic(gens, tol=1e-12):
        """X^T Omega + Omega X = 0 for every generator."""
        Om = np.zeros((4, 4)); Om[:2, 2:] = np.eye(2); Om[2:, :2] = -np.eye(2)
        return max(np.abs(X.T @ Om + Om @ X).max() for X in gens) < tol


    def lift_to_symp(X, p):
        """Represent X in sp(4) on Sym^p(C^4) via the derivation sum_ij X_ij z_i d/dz_j."""
        mons = monomials(p)
        idx = {a: i for i, a in enumerate(mons)}
        D = len(mons)
        X = np.asarray(X)
        M = np.zeros((D, D), dtype=X.dtype)   # must not silently truncate complex generators
        for col, a in enumerate(mons):
            for j in range(4):
                if a[j] == 0:
                    continue
                for i in range(4):
                    if X[i, j] == 0.0:
                        continue
                    b = list(a); b[j] -= 1; b[i] += 1
                    M[idx[tuple(b)], col] += X[i, j] * a[j]
        return M


    def casimir(p, gens=None):
        """Quadratic Casimir on Sym^p using the trace form on sp(4)."""
        if gens is None:
            gens = sp4_basis()
            assert check_symplectic(gens)
        G = np.array([[np.trace(X @ Y) for Y in gens] for X in gens])
        Ginv = np.linalg.inv(G)
        reps = [lift_to_symp(X, p) for X in gens]
        D = reps[0].shape[0]
        C = np.zeros((D, D))
        for A in range(len(gens)):
            for B in range(len(gens)):
                if Ginv[A, B] != 0.0:
                    C += Ginv[A, B] * (reps[A] @ reps[B])
        return C, reps


    # ---------------------------------------------- Spin(4) = SU(2)xSU(2) branching
    def spin4_blocks(p):
        """Branch Sym^p(C^4) under Spin(4) = sp(2) + sp(2).

        With Omega as above, span(v1,v3) and span(v2,v4) are orthogonal symplectic
        2-planes, so sp(2) + sp(2) acts as SU(2)_L x SU(2)_R on them and

            Sym^p(C^4) = (+)_{k=0}^{p} (spin k/2)_L (x) (spin (p-k)/2)_R,

        the k-th block having dimension (k+1)(p-k+1).  These blocks are the isospin
        multiplets: SU(2)_L is the instanton gauge group, so k labels the fiber.
        """
        mons = monomials(p)
        blocks = {}
        for i, a in enumerate(mons):
            k = a[0] + a[2]              # degree in the (v1, v3) plane
            blocks.setdefault(k, []).append(i)
        return {k: np.array(v) for k, v in sorted(blocks.items())}


    # ------------------------------------------------- the invariant inner product
    # IMPORTANT.  The generators above span sp(4,R) -- the *non-compact* real form,
    # isomorphic to so(3,2).  Irreducibility is a statement about the complexification and
    # so is unaffected, but any argument that needs *unitarity* (e.g. Schur applied to a
    # one-body density matrix) must use the compact form Sp(2) = USp(4) = Spin(5) together
    # with its invariant inner product -- and the monomial basis is NOT orthonormal for it.
    #
    # Requiring E_ij^dag = E_ji for E_ij = z_i d/dz_j fixes the metric.  With
    # b = a - e_j + e_i one needs  s_b / s_a = (a_i + 1)/a_j, and s_a = prod_k a_k!
    # satisfies exactly that.  So
    #
    #     || z^a ||^2  proportional to  a!  =  prod_k a_k! ,
    #
    # and the orthonormal basis is z^a / sqrt(a!).
    from math import factorial


    def monomial_metric(p):
        """Diagonal Gram matrix ``s_a = prod_k a_k!`` of the invariant inner product."""
        return np.array([float(np.prod([factorial(x) for x in a])) for a in monomials(p)])


    def lift_orthonormal(X, p, s=None):
        """Lift X to Sym^p in the *orthonormal* basis z^a / sqrt(a!)."""
        if s is None:
            s = monomial_metric(p)
        M = lift_to_symp(X, p)
        r = np.sqrt(s)
        # components in the orthonormal basis are v~ = S^{1/2} v, so M~ = S^{1/2} M S^{-1/2}
        return (M * (1.0 / r)[None, :]) * r[:, None]


    def usp4_basis():
        """Compact real form usp(4) = Spin(5): X anti-Hermitian with X^T Omega + Omega X = 0.

        Writing X = [[A, B], [C, -A^T]], the conditions give A anti-Hermitian and C = -B^dag
        with B symmetric: 4 + 6 = 10 real parameters.
        """
        gens = []
        # A anti-Hermitian 2x2 (B = C = 0)
        for M in (np.array([[1j, 0], [0, 0]]), np.array([[0, 0], [0, 1j]]),
                  np.array([[0, 1], [-1, 0]]), np.array([[0, 1j], [1j, 0]])):
            X = np.zeros((4, 4), dtype=complex)
            X[:2, :2] = M
            X[2:, 2:] = -M.T
            gens.append(X)
        # B symmetric complex, C = -B^dag
        for B in (np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 1]]),
                  np.array([[0, 1], [1, 0]]), np.array([[1j, 0], [0, 0]]),
                  np.array([[0, 0], [0, 1j]]), np.array([[0, 1j], [1j, 0]])):
            X = np.zeros((4, 4), dtype=complex)
            X[:2, 2:] = B
            X[2:, :2] = -B.conj().T
            gens.append(X)
        return gens


    def check_compact(p, tol=1e-10):
        """The compact form must act anti-Hermitianly in the orthonormal basis."""
        s = monomial_metric(p)
        worst = 0.0
        for X in usp4_basis():
            Mo = lift_orthonormal(X, p, s)
            worst = max(worst, np.abs(Mo.conj().T + Mo).max())
        return worst
    return namespace(locals(), globals())


@section
def model():
    """Fuzzy S^4 Ising / free-scalar model (Qian arXiv:2609.00148, Sec. 2-3).

Single-particle space: the LLL at instanton level I is the sp(4) irrep (I,0) =
Sym^I(C^4), of dimension d = C(I+3,3).  Two flavors, half filling N_e = d.

Interaction: SO(5) invariance forces the four-fermion matrix block diagonal on the
two-particle channels (Schur), so it is parameterized by one pseudopotential per channel
in (I,0) (x) (I,0).  We obtain the channel projectors as eigenprojectors of the pair
Casimir rather than via sp(4) Clebsch-Gordan coefficients.

Casimir normalization.  sp(4) Dynkin (a,b) maps to so(5) labels
l1 = a/2 + b, l2 = a/2, and C2 = l1(l1+3) + l2(l2+1).  This is the normalization in which
the so(5) vector has C2 = 4 and the symmetric traceless rank-n tensor has C2 = n(n+3) --
matching Qian's table (rank 2 -> 10, and the spin-4 operator quoted at 28).

[research file: s4/model.py]
    """
    import numpy as np
    import scipy.sparse as sp
    from math import comb, factorial
    from itertools import combinations

    _sp4 = globals()['sp4'](); monomials, sp4_basis, lift_to_symp, check_symplectic = _sp4.monomials, _sp4.sp4_basis, _sp4.lift_to_symp, _sp4.check_symplectic   # was: from sp4 import monomials, sp4_basis, lift_to_symp, check_symplectic

    UP, DN = 0, 1


    def c2_so5(a, b):
        """Quadratic Casimir of the sp(4) irrep (a,b) in the so(5) vector = 4 normalization."""
        l1, l2 = a / 2 + b, a / 2
        return l1 * (l1 + 3) + l2 * (l2 + 1)


    class FuzzyS4:
        def __init__(self, I):
            self.I = I
            self.mons = monomials(I)
            self.d = len(self.mons)
            assert self.d == comb(I + 3, 3)
            # so(5) Cartan weights of each orbital
            self.w = np.array([[a[0] - a[2], a[1] - a[3]] for a in self.mons], dtype=int)
            gens = sp4_basis()
            assert check_symplectic(gens)
            self.gens = gens
            # lift_to_symp works in the raw monomial basis z^a, where the invariant metric
            # is diag(a!) rather than the identity.  Conjugate to the orthonormal basis
            # e_a = z^a / sqrt(a!) so that the generators are self-adjoint-closed and the
            # Casimir comes out Hermitian with exact integer spectrum.
            fac = np.array([np.prod([factorial(x) for x in a]) for a in self.mons], float)
            rt = np.sqrt(fac)
            self.reps = [(R * rt[:, None]) / rt[None, :] for R in
                         (lift_to_symp(X, I) for X in gens)]
            G = np.array([[np.trace(X @ Y) for Y in gens] for X in gens])
            self.Ginv = np.linalg.inv(G)
            # calibrate the Casimir scale against c2_so5(I, 0)
            Craw = self._casimir_raw()
            lam = np.trace(Craw) / self.d
            self.cas_scale = c2_so5(I, 0) / lam

        def _casimir_raw(self):
            C = np.zeros((self.d, self.d))
            for A in range(10):
                for B in range(10):
                    g = self.Ginv[A, B]
                    if g != 0.0:
                        C += g * (self.reps[A] @ self.reps[B])
            return C

        # ------------------------------------------------------------ pair channels
        def pair_channels(self, tol=1e-7):
            """Channels of (I,0) (x) (I,0): (C2, dim, exchange parity, projector).

            The pair Casimir is built from the total generators on the d^2-dimensional
            orbital pair space; its eigenspaces are the irreducible channels.
            """
            d = self.d
            Id = np.eye(d)
            tot = [np.kron(R, Id) + np.kron(Id, R) for R in self.reps]
            C = np.zeros((d * d, d * d))
            for A in range(10):
                for B in range(10):
                    g = self.Ginv[A, B]
                    if g != 0.0:
                        C += g * (tot[A] @ tot[B])
            C *= self.cas_scale
            asym = np.abs(C - C.T).max()
            assert asym < 1e-8, f"pair Casimir not Hermitian (asym={asym:.2e})"
            ev, U = np.linalg.eigh(C)
            # exchange operator on the pair space
            X = np.zeros((d * d, d * d))
            for i in range(d):
                for j in range(d):
                    X[j * d + i, i * d + j] = 1.0
            out, k = [], 0
            while k < d * d:
                k2 = k
                while k2 + 1 < d * d and abs(ev[k2 + 1] - ev[k]) < tol:
                    k2 += 1
                W = U[:, k:k2 + 1]
                # split the degenerate block by exchange parity
                par = W.T @ (X @ W)
                pev, pU = np.linalg.eigh(par)
                for sgn in (+1, -1):
                    sel = np.abs(pev - sgn) < 1e-6
                    if sel.sum() == 0:
                        continue
                    V = W @ pU[:, sel]
                    out.append(dict(c2=float(ev[k]), dim=int(sel.sum()), parity=sgn,
                                    P=V @ V.T))
                k = k2 + 1
            return out

        # -------------------------------------------------------------- Hamiltonian
        def interaction_tensor(self, couplings):
            """V[n1,n2,n3,n4] = <n1 n2| sum_ch V_ch P_ch |n4 n3>, matching the 3d index order."""
            d = self.d
            M = np.zeros((d * d, d * d))
            for ch, v in couplings:
                if v != 0.0:
                    M += v * ch["P"]
            return M.reshape(d, d, d, d).transpose(0, 1, 3, 2)

        # ---------------------------------------------------------------- many body
        def basis(self, ne=None):
            """Bitmasks with ne fermions and total so(5) weight (0,0)."""
            ne = self.d if ne is None else ne
            nm = 2 * self.d
            wl = np.repeat(self.w, 2, axis=0)      # weight of mode k = 2i+t
            states = []
            for occ in combinations(range(nm), ne):
                w = wl[list(occ)].sum(axis=0)
                if w[0] == 0 and w[1] == 0:
                    m = 0
                    for k in occ:
                        m |= 1 << k
                    states.append(m)
            states = np.array(sorted(states), dtype=np.int64)
            return states, {int(v): i for i, v in enumerate(states)}


    def _sgn_below(m, k):
        return -1.0 if bin(m & ((1 << k) - 1)).count("1") & 1 else 1.0


    def build_H(fs, V, hx, states, index, inter_flavor=True):
        """H = s * sum V_{n1n2n3n4} c^dag c^dag c c  -  hx sum c^dag sigma^x c.

        ``inter_flavor=True`` reproduces the 3d structure n0*n0 - nz*nz = 4 n_up n_dn, giving
        the up-down quartic; False gives the intra-flavor version implied by a literal
        reading of the '+' sign in Qian Eq. (3.1).
        """
        d, dim = fs.d, len(states)
        rows, cols, vals = [], [], []
        nz = np.argwhere(np.abs(V) > 1e-12)
        flav = [(UP, DN)] if inter_flavor else [(UP, UP), (DN, DN)]

        for col, m in enumerate(states):
            m = int(m)
            for (t1, t2) in flav:
                for (n1, n2, n3, n4) in nz:
                    k1, k2 = 2 * n1 + t1, 2 * n2 + t2
                    k3, k4 = 2 * n3 + t2, 2 * n4 + t1
                    cur, s = m, 1.0
                    ok = True
                    for k in (k4, k3):
                        if not (cur >> k) & 1:
                            ok = False; break
                        s *= _sgn_below(cur, k); cur &= ~(1 << k)
                    if not ok:
                        continue
                    for k in (k2, k1):
                        if (cur >> k) & 1:
                            ok = False; break
                        s *= _sgn_below(cur, k); cur |= 1 << k
                    if not ok:
                        continue
                    j = index.get(cur)
                    if j is None:
                        continue
                    rows.append(j); cols.append(col)
                    vals.append(2.0 * V[n1, n2, n3, n4] * s)
            for i in range(d):
                for (kd, ka) in ((2 * i + UP, 2 * i + DN), (2 * i + DN, 2 * i + UP)):
                    if not (m >> ka) & 1:
                        continue
                    s = _sgn_below(m, ka); cur = m & ~(1 << ka)
                    if (cur >> kd) & 1:
                        continue
                    s *= _sgn_below(cur, kd); cur |= 1 << kd
                    j = index.get(cur)
                    if j is None:
                        continue
                    rows.append(j); cols.append(col); vals.append(-hx * s)
        H = sp.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
        return ((H + H.T) * 0.5).tocsr()
    return namespace(locals(), globals())


@section
def run_i2():
    """Fuzzy S^4 free-scalar model at I=2: resolve Qian's convention ambiguities by ED.

Target (Qian arXiv:2609.00148 Eq. 3.5 and following):
    V_{0,0} = 1 (energy scale), h_x = 5.366, and {1.600, 0.011} for {V_{1,0}, V_{0,1}}
    -- the assignment is swapped between Eq. (3.5) and the captions of Figs. 2 and 3.
    Reported scalar primaries: Delta_phi = 1.38, Delta_phi2 = 2.92, Delta_phi3 = 4.62
    (exact free-scalar values 1.5, 3.0, 4.5).  Calibration: the first
    (C2, R, P) = (10, +, +) state is Delta_T = 5.

[research file: s4/run_i2.py]
    """
    import sys, os, time
    from itertools import combinations

    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    sys.path.insert(0, os.path.dirname(os.path.abspath(fuzzy.work_file('s4/run_i2.py'))))
    _model = globals()['model'](); FuzzyS4, build_H, c2_so5, UP, DN = _model.FuzzyS4, _model.build_H, _model.c2_so5, _model.UP, _model.DN   # was: from model import FuzzyS4, build_H, c2_so5, UP, DN

    TARGET = {"phi": 1.38, "phi2": 2.92, "phi3": 4.62}
    EXACT = {"phi": 1.5, "phi2": 3.0, "phi3": 4.5}


    def full_basis(fs, ne):
        nm = 2 * fs.d
        st = []
        for occ in combinations(range(nm), ne):
            m = 0
            for k in occ:
                m |= 1 << k
            st.append(m)
        st = np.array(sorted(st), dtype=np.int64)
        return st, {int(v): i for i, v in enumerate(st)}


    def sgn_below(m, k):
        return -1.0 if bin(m & ((1 << k) - 1)).count("1") & 1 else 1.0


    def one_body(fs, M, states, index):
        """sum_{i,j,t} M_ij c^dag_{i,t} c_{j,t} as a sparse matrix on `states`."""
        rows, cols, vals = [], [], []
        nzM = np.argwhere(np.abs(M) > 1e-13)
        for col, m in enumerate(states):
            m = int(m)
            for i, j in nzM:
                for t in (UP, DN):
                    ka, kd = 2 * j + t, 2 * i + t
                    if not (m >> ka) & 1:
                        continue
                    s = sgn_below(m, ka); cur = m & ~(1 << ka)
                    if (cur >> kd) & 1:
                        continue
                    s *= sgn_below(cur, kd); cur |= 1 << kd
                    r = index.get(cur)
                    if r is None:
                        continue
                    rows.append(r); cols.append(col); vals.append(M[i, j] * s)
        n = len(states)
        return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


    def spinflip(fs, states, index):
        """R : Psi -> sigma^x Psi, i.e. swap the two flavors on every orbital."""
        rows, cols, vals = [], [], []
        for col, m in enumerate(states):
            m = int(m)
            occ = [k for k in range(2 * fs.d) if (m >> k) & 1]
            cur, s = 0, 1.0
            for k in reversed(occ):                 # build image, rightmost first
                kk = k ^ 1
                if (cur >> kk) & 1:
                    s = 0.0; break
                s *= sgn_below(cur, kk); cur |= 1 << kk
            if s == 0.0:
                continue
            r = index.get(cur)
            if r is None:
                continue
            rows.append(r); cols.append(col); vals.append(s)
        n = len(states)
        return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


    def run(I, hx, v_2_1, v_2_0, nev=80, verbose=True):
        fs = FuzzyS4(I)
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(2 * 2 * I - 2 * I, 1)] if False else chs[(16, 1)], 1.0),
                                   (chs[(12, -1)], v_2_1),
                                   (chs[(6, -1)], v_2_0)])
        st0, ix0 = fs.basis()
        t = time.time()
        H = build_H(fs, V, hx, st0, ix0, inter_flavor=True)
        if verbose:
            print(f"    H: dim={len(st0):,} nnz={H.nnz:,} ({time.time()-t:.0f}s)")
        w, vecs = spla.eigsh(H, k=min(nev, len(st0) - 2), which="SA")
        o = np.argsort(w); w, vecs = w[o], vecs[:, o]

        # --- Casimir and R on the same sector (the Casimir needs the full basis) ---
        stF, ixF = full_basis(fs, fs.d)
        emb = np.array([ixF[int(m)] for m in st0])
        Jt = [one_body(fs, R, stF, ixF) for R in fs.reps]
        R_op = spinflip(fs, st0, ix0)

        big = np.zeros((len(stF), vecs.shape[1]))
        big[emb, :] = vecs
        c2 = np.zeros(vecs.shape[1])
        JB = [J @ big for J in Jt]
        for A in range(10):
            JA_dag = Jt[A].T @ big
            for B in range(10):
                g = fs.Ginv[A, B]
                if g != 0.0:
                    c2 += g * np.einsum("ij,ij->j", JA_dag, JB[B])
        c2 *= fs.cas_scale
        rr = np.einsum("ij,ij->j", vecs, R_op @ vecs)
        return w, c2, rr


    def report(label, w, c2, rr):
        print(f"\n  --- {label} ---")
        # calibrate: first (C2=10, R=+) state is Delta_T = 5
        isT = (np.abs(c2 - 10.0) < 0.15) & (rr > 0)
        if not isT.any():
            print("    no (C2=10, R=+) state found in the window; cannot calibrate")
            return None
        iT = int(np.argmax(isT))
        gap = w[iT] - w[0]
        dims = (w - w[0]) * 5.0 / gap
        scal = np.where(np.abs(c2) < 0.15)[0]           # so(5) scalars
        got = {}
        seq = [(dims[i], rr[i]) for i in scal]
        odd = [d for d, r in seq if r < 0]
        even = [d for d, r in seq if r > 0 and d > 1e-6]
        if odd:
            got["phi"] = odd[0]
        if even:
            got["phi2"] = even[0]
        if len(odd) > 1:
            got["phi3"] = odd[1]
        print(f"    {'op':>6}{'exact':>8}{'Qian':>8}{'this run':>10}{'vs Qian':>10}")
        for k in ("phi", "phi2", "phi3"):
            g = got.get(k)
            gs = f"{g:10.3f}" if g is not None else f"{'--':>10}"
            vq = f"{g - TARGET[k]:+10.3f}" if g is not None else f"{'--':>10}"
            print(f"    {k:>6}{EXACT[k]:>8.2f}{TARGET[k]:>8.2f}{gs}{vq}")
        return got


    # ---------------------------------------------------------------- parity
    _MASK_UP = int("01" * 40, 2)


    def parity_op(fs, states, index):
        """P : Psi_N -> i sigma^y Psi^dag_N, i.e. particle-hole plus flavor flip.

        Same structure as the 3d fuzzy sphere, so the closed-form Jordan-Wigner sign
        derived there applies:  sign = (-1)^{sum_k occupied k + n_up + #doubly-occupied}.
        At half filling it sends weight -> -weight (because sum_N w_N = 0 in a nontrivial
        irrep), hence acts within the weight-(0,0) sector.
        """
        nm = 2 * fs.d
        full = (1 << nm) - 1
        mup = _MASK_UP & full
        rows, cols, vals = [], [], []
        for col, m in enumerate(states):
            m = int(m)
            holes = (~m) & full
            up, dn = holes & mup, holes & ~mup
            new = ((up << 1) | (dn >> 1)) & full
            r = index.get(new)
            if r is None:
                continue
            sk = sum(k for k in range(nm) if (m >> k) & 1)
            nup = bin(m & mup).count("1")
            ndbl = bin((m & (m >> 1)) & mup).count("1")
            rows.append(r); cols.append(col)
            vals.append(-1.0 if (sk + nup + ndbl) & 1 else 1.0)
        n = len(states)
        return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

    def main():
        print("Fuzzy S^4, I = 2, N_e = 10, h_x = 5.366, V_(4,0) = 1")
        outs = {}
        for label, v21, v20 in (("captions: V_(2,1)=1.600, V_(2,0)=0.011", 1.600, 0.011),
                                ("Eq. 3.5:  V_(2,1)=0.011, V_(2,0)=1.600", 0.011, 1.600)):
            w, c2, rr = run(2, 5.366, v21, v20)
            outs[label] = report(label, w, c2, rr)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def s4flow():
    """5d flow from the free scalar to Yang-Lee on the fuzzy S^4, instanton level I = 2 (ED, weight-(0,0) sector).

Model (Qian arXiv:2609.00148, eq. 4.2): the fuzzy-S^4 Ising model with couplings V_{0,0} = 1, V_{0,1} = V_(2,0),
V_{1,0} = V_(2,1) (the label map of fuzzy-s4-i2-reproduced), transverse field h_x and an imaginary longitudinal
field i h_z sum Psi^+ sigma^z Psi.  H is complex symmetric (H^T = H), so right eigenvectors v give left ones as v^T
and the so(5) Casimir C2 and the parity P are read off with the bilinear form v^T O v / v^T v.
Qian's Yang-Lee point at I = 2: V_(2,0) = 1.862, V_(2,1) = 0.061, h_x = 8.913, h_z = 1.179, with T the second
(C2, P) = (10, +) state set to 5, giving Delta_phi = 1.33 and Delta_phi3 = 5.88 (his eq. 4.9).
usage: python s4flow.py check          -> reproduce the I = 2 Yang-Lee point

[research file: s4/s4flow.py]
    """
    import os
    import sys
    import time
    import json
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('s4/s4flow.py')))
    sys.path.insert(0, HERE)
    _model = globals()['model'](); FuzzyS4, build_H, UP = _model.FuzzyS4, _model.build_H, _model.UP   # was: from model import FuzzyS4, build_H, UP
    _run_i2 = globals()['run_i2'](); full_basis, one_body, parity_op = _run_i2.full_basis, _run_i2.one_body, _run_i2.parity_op   # was: from run_i2 import full_basis, one_body, parity_op


    class S4Model:
        def __init__(self, I=2, v20=1.862, v21=0.061, verbose=True):
            t0 = time.time()
            fs = FuzzyS4(I)
            chs = {(round(c['c2']), c['parity']): c for c in fs.pair_channels()}
            V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], v21), (chs[(6, -1)], v20)])
            st, ix = fs.basis()
            self.fs, self.st, self.ix = fs, st, ix
            self.H0 = build_H(fs, V, 0.0, st, ix)
            self.X = build_H(fs, V, 1.0, st, ix) - self.H0                 # = -sum Psi^+ sigma^x Psi
            up = np.zeros(len(st)); dn = np.zeros(len(st))
            for i in range(fs.d):
                up += (st >> np.int64(2 * i + UP)) & 1
                dn += (st >> np.int64(2 * i + 1 - UP)) & 1
            self.Z = sp.diags(up - dn).tocsr()                             # sum Psi^+ sigma^z Psi
            stF, ixF = full_basis(fs, fs.d)
            emb = np.array([ixF[int(m)] for m in st])
            J = [one_body(fs, R, stF, ixF) for R in fs.reps]
            C = None
            for A in range(10):
                for B in range(10):
                    g = fs.Ginv[A, B]
                    if g != 0.0:
                        term = g * (J[A] @ J[B])                    # as in run_i2: c2 = v^T J_A J_B v g^{AB}
                        C = term if C is None else C + term
            self.C2 = (C.tocsr()[emb][:, emb] * fs.cas_scale).tocsr()
            self.P = parity_op(fs, st, ix)
            if verbose:
                comm = abs(self.C2 @ self.H0 - self.H0 @ self.C2).max()
                print(f"[S4 I={I}] dim {len(st):,}, [C2, H0] max {comm:.1e}  [{time.time() - t0:.0f}s]", flush=True)

        def spectrum(self, hx, hz, k=60, sigma=None):
            if hz == 0:                                                    # Hermitian: Lanczos is much faster
                E, Vv = sla.eigsh((self.H0 + hx * self.X).tocsr(), k=k, which='SA', tol=1e-10)
                E = E.astype(complex)
            else:
                H = ((self.H0 + hx * self.X).astype(complex) + 1j * hz * self.Z).tocsr()
                if sigma is None:                                          # ARPACK on the smallest real parts (fast)
                    E, Vv = sla.eigs(H, k=k, which='SR', tol=1e-11, ncv=max(3 * k, 60))
                else:                                                      # shift-invert (100x slower here)
                    E, Vv = sla.eigs(H.tocsc(), k=k, sigma=sigma, which='LM')
            o = np.argsort(E.real)
            E, Vv = E[o], Vv[:, o]
            # C2 and P commute with H, so each (near-)degenerate eigenspace is invariant: diagonalize them there with
            # an orthonormal basis (exact for C2, which is real symmetric; P is read off in the C2 eigenbasis)
            c2 = np.zeros(len(E)); p = np.zeros(len(E))
            i = 0
            while i < len(E):
                j = i + 1
                while j < len(E) and abs(E[j] - E[i]) < 1e-6 * max(1.0, abs(E[i])):
                    j += 1
                Q, _ = np.linalg.qr(Vv[:, i:j])
                ev, U = np.linalg.eigh(Q.conj().T @ (self.C2 @ Q))
                Qc = Q @ U
                k0 = 0
                while k0 < j - i:                          # P (an involution, so Hermitian) inside each C2 block
                    k1 = k0 + 1
                    while k1 < j - i and abs(ev[k1] - ev[k0]) < 1e-6:
                        k1 += 1
                    B = Qc[:, k0:k1]
                    pev = np.linalg.eigvalsh(0.5 * (B.conj().T @ (self.P @ B) + (self.P @ B).conj().T @ B))
                    c2[i + k0:i + k1] = ev[k0:k1]
                    p[i + k0:i + k1] = pev
                    k0 = k1
                i = j
            return E, c2, p


    def classify(E, c2, p, tol=0.3):
        """Dimensions with T = second (C2, P) = (10, +) state at 5 (Qian's YL calibration), and the free-theory variant
        T = first (10, +) state above Delta = 4.5 (it sits between d d phi and d d phi^2, see fuzzy-s4-i2-reproduced)."""
        x = (E - E[0]).real
        c2, p = np.real(c2), np.real(p)
        lab = [(round(c), int(np.sign(q))) for c, q in zip(c2, p)]
        ok = np.abs(c2 - np.round(c2)) < tol
        out = dict(E=x.tolist(), imag=(E.imag).tolist(), c2=np.real(c2).tolist(), p=np.real(p).tolist())
        t10 = [i for i in range(1, len(x)) if ok[i] and lab[i] == (10, 1)]
        out['T_index'] = t10[1] if len(t10) > 1 else None
        return out


    def dims(rec, Tidx):
        x = np.array(rec['E'])
        s = 5.0 / x[Tidx]
        return x * s


    def multiplets(E, c2, p, tol=1e-6):
        """collapse degenerate (E, C2, P) states into multiplets: list of dicts with x = E - E0 (real part), C2, P, deg."""
        x = (E - E[0]).real
        out = []
        for i in range(len(E)):
            key = (round(float(c2[i])), int(np.sign(p[i])))
            if out and abs(x[i] - out[-1]['x']) < tol * max(1.0, abs(x[i])) and (out[-1]['C2'], out[-1]['P']) == key:
                out[-1]['deg'] += 1
                continue
            out.append(dict(x=float(x[i]), im=float(E[i].imag), C2=key[0], P=key[1], deg=1))
        return out


    def tower(ms):
        """phi = first (0,+) multiplet above the vacuum; dphi = first (4,+); ddphi = first (10,+); box-phi candidate =
        second (0,+); T candidates = (10,+) multiplets after ddphi.  Returns raw energies (None when absent)."""
        pick = lambda c2, P, n: ([m['x'] for m in ms[1:] if m['C2'] == c2 and m['P'] == P] + [None] * 5)[n]
        return dict(phi=pick(0, 1, 0), s2=pick(0, 1, 1), s3=pick(0, 1, 2), dphi=pick(4, 1, 0), ddphi=pick(10, 1, 0),
                    T2=pick(10, 1, 1), dphi_odd=pick(4, -1, 0), phi_odd=pick(0, -1, 0))


    def tower2(ms):
        """scalar/vector multiplets, (C2, P) = (0, +) and (4, +): the first four of each (raw energies above E0)."""
        sc = [m['x'] for m in ms[1:] if m['C2'] == 0 and m['P'] == 1][:4]
        vc = [m['x'] for m in ms[1:] if m['C2'] == 4 and m['P'] == 1][:4]
        t10 = [m['x'] for m in ms[1:] if m['C2'] == 10 and m['P'] == 1][:3]
        return dict(scalar=sc, vector=vc, spin2=t10)

    def main():
        if sys.argv[1] == 'check':
            m = S4Model()
            t = time.time()
            E, c2, p = m.spectrum(8.913, 1.179)
            rec = classify(E, c2, p)
            print(f"spectrum in {time.time() - t:.0f}s; max |Im E| among the lowest 20: {np.abs(E.imag[:20]).max():.2e}")
            D = dims(rec, rec['T_index'])
            for i in range(min(45, len(D))):
                print(f"  {i:2d}  D {D[i]:7.3f}  C2 {rec['c2'][i]:6.2f}  P {rec['p'][i]:+.2f}  Im {rec['imag'][i]:+.1e}")

        if True and sys.argv[1] == 'scan':
            hx, hz1, hz2, n = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
            m = S4Model(verbose=False)
            out = []
            for hz in np.linspace(hz1, hz2, n):
                t = time.time()
                E, c2, p = m.spectrum(hx, hz, k=30)
                ms = multiplets(E, c2, p)
                tw = tower(ms)
                u = (tw['dphi'] - tw['phi']) if tw['dphi'] and tw['phi'] else np.nan
                r = {k: (v / u if v is not None else None) for k, v in tw.items()}
                out.append(dict(hx=hx, hz=hz, raw=tw, D=r, maxim=float(np.abs(E.imag[:12]).max()),
                                ms=[(mm['x'], mm['C2'], mm['P'], mm['deg']) for mm in ms[:25]]))
                print(f"hx {hx:.3f} hz {hz:.3f}: maxIm {out[-1]['maxim']:.1e}  in units of dphi-phi: phi {r['phi']:.3f} "
                      f"ddphi-phi {(tw['ddphi'] - tw['phi']) / u if tw['ddphi'] else float('nan'):.3f}  s2 {r['s2'] or float('nan'):.3f} "
                      f"s3 {r['s3'] or float('nan'):.3f}  T2 {r['T2'] or float('nan'):.3f}  [{time.time() - t:.0f}s]", flush=True)
            json.dump(out, open(os.path.join(HERE, f's4flow_scan_hx{hx:.3f}.json'), 'w'), indent=1)

        if True and sys.argv[1] == 'hxscan':
            hx1, hx2, n = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
            m = S4Model(verbose=False)
            out = []
            for hx in np.linspace(hx1, hx2, n):
                t = time.time()
                E, c2, p = m.spectrum(hx, 0.0, k=30)
                ms = multiplets(E, c2, p)
                tw = tower(ms)
                u = tw['dphi'] - tw['phi']
                out.append(dict(hx=hx, raw=tw, ms=[(mm['x'], mm['C2'], mm['P'], mm['deg']) for mm in ms[:25]]))
                f2 = lambda v: (v - tw['phi']) / u if v is not None else float('nan')
                print(f"hx {hx:.3f}: phi/u {tw['phi'] / u:.3f}  (ddphi-phi)/u {f2(tw['ddphi']):.3f}  s2/u {tw['s2'] / u if tw['s2'] else float('nan'):.3f}"
                      f"  s2/phi {tw['s2'] / tw['phi'] if tw['s2'] else float('nan'):.3f}  [{time.time() - t:.0f}s]", flush=True)
            json.dump(out, open(os.path.join(HERE, f's4flow_hxscan_{hx1:.2f}_{hx2:.2f}.json'), 'w'), indent=1)

        if True and sys.argv[1] == 'map':
            # (h_x, h_z) map at I = 2 up to the first merging of the two lowest levels; resumable
            hxs = np.round(np.arange(4.5, 12.01, 0.25), 3)
            path = os.path.join(HERE, 's4flow_map.json')
            res = json.load(open(path)) if os.path.exists(path) else {}
            m = S4Model(verbose=False)
            for hx in hxs:
                key = f"{hx:.3f}"
                if key in res and res[key].get('done'):
                    continue
                rows = []
                for hz in np.round(np.arange(0.0, 8.01, 0.1), 3):
                    E, c2, p = m.spectrum(hx, hz, k=40)
                    mi = float(np.abs(E.imag[:2]).max())
                    ms = multiplets(E, c2, p)
                    rows.append(dict(hz=float(hz), maxim2=mi, E0=float(E[0].real), **tower2(ms)))
                    if mi > 1e-6:                                              # past the merging point
                        break
                res[key] = dict(hx=float(hx), rows=rows, done=True)
                json.dump(res, open(path, 'w'))
                last = rows[-2] if len(rows) > 1 else rows[-1]
                print(f"hx {hx:.3f}: merging after hz {last['hz']:.2f}, {len(rows)} points", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def qian_sign_test():
    """Does a literal reading of Qian 2609.00148 Eq. (2.4) + (3.1) reproduce his free-scalar Table 3?

Eq. (3.1) writes the quartic as Psi^dag_N1 Psi_N4 Psi^dag_N2 Psi_N3 (alpha fermion N4 -> N1, beta fermion N3 -> N2),
while Eq. (2.4) builds V_{N1N2N3N4} from C_{N3 N4} C*_{N1 N2}, i.e. it projects the IN pair in the order (N3, N4) =
(beta, alpha).  Our code projects <n1 n2|P|n4 n3> (alpha, beta), as in the 3d Eq. (2.1).  Since C_{N4N3} =
(-1)^{r+s} C_{N3N4}, the literal reading equals our model with the ANTISYMMETRIC channels (2,0) = V_{0,1} and
(2,1) = V_{1,0} sign-flipped.  This script labels the I = 2 spectrum (C2, R, P) for given (v20, v21) and compares
every level of Table 3 sector by sector, in units of E_phi - E_0 (no calibration).
usage: V20=-1.6 V21=-0.011 TAG=_flip python -B qian_sign_test.py hx1,hx2,...  -> qian_sign_test<TAG>.json

[research file: s4/qian_sign_test.py]
    """
    import os, sys, json, time
    import numpy as np, scipy.sparse.linalg as sla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('s4/qian_sign_test.py'))); sys.path.insert(0, HERE)
    _s4flow = globals()['s4flow'](); S4Model = _s4flow.S4Model   # was: from s4flow import S4Model
    _run_i2 = globals()['run_i2'](); spinflip = _run_i2.spinflip   # was: from run_i2 import spinflip

    # Qian Table 3 (I = 2, V01 = 1.600, V10 = 0.011, hx = 5.366, T = first (10,+,+) = 5): (C2, Delta, R, P, op)
    T3 = [(0, 1.38237, -1, 1, "phi"), (4, 2.42872, -1, 1, "d phi"), (0, 2.92365, 1, 1, "phi2"), (10, 3.53339, -1, 1, "dd phi"),
          (12, 3.91583, -1, 1, ""), (4, 4.00122, 1, 1, "d phi2"), (16, 4.41252, -1, 1, ""), (6, 4.45266, -1, 1, ""),
          (0, 4.61928, -1, 1, "phi3"), (6, 4.75118, 1, 1, ""), (10, 5.0, 1, 1, "T"), (0, 5.15042, -1, 1, ""),
          (10, 5.28802, 1, 1, "dd phi2"), (12, 5.41977, 1, 1, ""), (12, 5.44212, 1, 1, ""), (4, 5.71641, 1, 1, ""),
          (0, 5.77053, 1, 1, ""), (16, 5.8828, 1, 1, ""), (4, 5.9578, -1, 1, "d phi3"),
          (12, 5.6033, 1, -1, ""), (4, 5.74748, -1, -1, ""), (4, 6.13324, 1, -1, ""), (16, 6.48896, 1, -1, ""),
          (12, 6.50194, 1, -1, ""), (10, 6.55054, 1, -1, ""), (18, 6.62846, 1, -1, ""), (4, 6.8461, -1, -1, ""),
          (20, 6.93953, 1, -1, ""), (10, 7.03412, -1, -1, ""), (12, 7.1013, -1, -1, ""), (12, 7.18269, -1, -1, "")]
    PHI_Q = 1.38237


    def labelled(m, R, hx, k=120):
        E, V = sla.eigsh((m.H0 + hx * m.X).tocsr(), k=k, which="SA", tol=1e-11)
        o = np.argsort(E); E, V = E[o] - E[o][0], V[:, o]
        lev, i = {}, 0
        while i < len(E):
            j = i + 1
            while j < len(E) and abs(E[j] - E[i]) < 1e-6 * max(1.0, abs(E[i])):
                j += 1
            Q, _ = np.linalg.qr(V[:, i:j])
            A = Q.T @ (m.C2 @ Q) * 1000 + Q.T @ (R @ Q) + 2 * Q.T @ (m.P @ Q)
            for e in np.linalg.eigvalsh(0.5 * (A + A.T)):
                c2 = int(round(e / 1000)); rp = {3: (1, 1), 1: (-1, 1), -1: (1, -1), -3: (-1, -1)}.get(int(round(e - 1000 * c2)))
                if rp is None:
                    continue
                L = lev.setdefault((c2, rp), [])
                if not L or abs(L[-1] - E[i]) > 1e-6 * max(1, E[i]):
                    L.append(float(E[i]))
            i = j
        return lev, float(E[-1])


    def compare(lev, emax):
        phi = lev[(0, (-1, 1))][0]; seen = {}; rows = []
        for c2, d, r, p, op in T3:
            kk = seen.get((c2, r, p), 0); seen[(c2, r, p)] = kk + 1
            L = lev.get((c2, (r, p)), [])
            ours = L[kk] / phi if kk < len(L) else np.nan
            rows.append(dict(C2=c2, R=r, P=p, op=op, qian=d / PHI_Q, ours=ours))
        ok = [x for x in rows if np.isfinite(x["ours"])]
        rms = float(np.sqrt(np.mean([(x["ours"] / x["qian"] - 1) ** 2 for x in ok])))
        return rows, rms, emax / phi


    def main():
        v20, v21 = float(os.environ.get("V20", "-1.6")), float(os.environ.get("V21", "-0.011")); tag = os.environ.get("TAG", "")
        m = S4Model(v20=v20, v21=v21); R = spinflip(m.fs, m.st, m.ix); out = dict(v20=v20, v21=v21, runs={})
        for hx in [float(x) for x in sys.argv[1].split(",")]:
            lev, emax = labelled(m, R, hx)
            rows, rms, top = compare(lev, emax)
            out["runs"][f"{hx:.4f}"] = dict(rms=rms, top_phi=top, rows=rows)
            print(f"v20 {v20} v21 {v21} hx {hx}: rms rel dev over {sum(np.isfinite(x['ours']) for x in rows)} levels = {rms:.3f}"
                  f"  (spectrum computed up to {top:.2f} phi)", flush=True)
            for x in rows:
                print(f"   ({x['C2']:2d},{x['R']:+d},{x['P']:+d}) {x['op']:8s} Qian {x['qian']:6.3f}  ours {x['ours']:6.3f}", flush=True)
        json.dump(out, open(os.path.join(HERE, f"qian_sign_test{tag}.json"), "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def qian_fit():
    """Is there ANY point (V_(2,0), V_(2,1), h_x) of our I = 2 fuzzy-S^4 model, V_(4,0) = 1, that reproduces Qian's whole
free-scalar Table 3 (2609.00148), not just phi, phi2, phi3, d phi?  Channel Hamiltonians are built once and combined.
Objective: rms relative deviation of the low P = +1 levels of Table 3 (units of E_phi - E_0, no calibration), matched
sector by sector in (C2, R, P) order.  Missing levels (beyond the computed window) count as deviation 1.
usage: python -B qian_fit.py grid | fit v20,v21,hx      -> qian_fit.json

[research file: s4/qian_fit.py]
    """
    import os, sys, json, time
    import numpy as np, scipy.sparse.linalg as sla
    from scipy.optimize import minimize
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('s4/qian_fit.py'))); sys.path.insert(0, HERE)
    _s4flow = globals()['s4flow'](); S4Model = _s4flow.S4Model   # was: from s4flow import S4Model
    _model = globals()['model'](); build_H = _model.build_H   # was: from model import build_H
    _run_i2 = globals()['run_i2'](); spinflip = _run_i2.spinflip   # was: from run_i2 import spinflip
    _qian_sign_test = globals()['qian_sign_test'](); T3, PHI_Q = _qian_sign_test.T3, _qian_sign_test.PHI_Q   # was: from qian_sign_test import T3, PHI_Q

    LOW = [r for r in T3 if r[3] == 1 and r[1] / PHI_Q < 3.95]      # 15 levels up to (12,+,+)


    def setup():
        m = S4Model(v20=0.0, v21=0.0, verbose=False)
        chs = {(round(c['c2']), c['parity']): c for c in m.fs.pair_channels()}
        Hc = {key: build_H(m.fs, m.fs.interaction_tensor([(chs[key], 1.0)]), 0.0, m.st, m.ix).tocsr() for key in ((6, -1), (12, -1))}
        return m, Hc, spinflip(m.fs, m.st, m.ix)


    def levels(m, Hc, R, v20, v21, hx, k=100):
        H = (m.H0 + v20 * Hc[(6, -1)] + v21 * Hc[(12, -1)] + hx * m.X).tocsr()
        E, V = sla.eigsh(H, k=k, which="SA", tol=1e-10)
        o = np.argsort(E); E, V = E[o] - E[o][0], V[:, o]
        lev, i = {}, 0
        while i < len(E):
            j = i + 1
            while j < len(E) and abs(E[j] - E[i]) < 1e-6 * max(1.0, abs(E[i])):
                j += 1
            Q, _ = np.linalg.qr(V[:, i:j])
            A = Q.T @ (m.C2 @ Q) * 1000 + Q.T @ (R @ Q) + 2 * Q.T @ (m.P @ Q)
            for e in np.linalg.eigvalsh(0.5 * (A + A.T)):
                c2 = int(round(e / 1000)); rp = {3: (1, 1), 1: (-1, 1), -1: (1, -1), -3: (-1, -1)}.get(int(round(e - 1000 * c2)))
                if rp is None:
                    continue
                L = lev.setdefault((c2, rp), [])
                if not L or abs(L[-1] - E[i]) > 1e-6 * max(1, E[i]):
                    L.append(float(E[i]))
            i = j
        lev[(0, (1, 1))] = lev.get((0, (1, 1)), [0.0])[1:]           # drop the vacuum
        return lev


    def match(lev, rows=LOW):
        L0 = lev.get((0, (-1, 1)), [])
        if not L0 or L0[0] <= 1e-9:
            return None
        phi = L0[0]; seen = {}; out = []
        for c2, d, r, p, op in rows:
            kk = seen.get((c2, r, p), 0); seen[(c2, r, p)] = kk + 1
            L = lev.get((c2, (r, p)), [])
            out.append((c2, r, p, op, d / PHI_Q, L[kk] / phi if kk < len(L) else np.nan))
        return out


    def cost(rows):
        if rows is None:
            return 10.0
        dev = [(o / q - 1) if np.isfinite(o) else 1.0 for *_, q, o in rows]
        return float(np.sqrt(np.mean(np.square(dev))))


    def main():
        t0 = time.time(); m, Hc, R = setup(); print(f"setup {time.time()-t0:.0f}s", flush=True)
        res = {}
        if sys.argv[1] == "grid":
            for v20 in (0.0, 0.5, 1.6, 4.0, 10.0):
                for v21 in (0.0, 0.5, 2.0, 6.0):
                    for hx in (2.0, 4.0, 6.0, 9.0, 14.0):
                        c = cost(match(levels(m, Hc, R, v20, v21, hx)))
                        res[f"{v20},{v21},{hx}"] = c
                        print(f"v20 {v20:5.2f} v21 {v21:5.2f} hx {hx:5.1f}: cost {c:.3f}  [{time.time()-t0:.0f}s]", flush=True)
            best = sorted(res.items(), key=lambda t: t[1])[:8]
            print("best:", best, flush=True)
            json.dump(dict(grid=res, best=best), open(os.path.join(HERE, "qian_fit_grid.json"), "w"), indent=1)
        else:
            x0 = [float(x) for x in sys.argv[2].split(",")]
            f = lambda x: cost(match(levels(m, Hc, R, x[0], x[1], x[2])))
            r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxfev=150))
            rows = match(levels(m, Hc, R, *r.x, k=160), T3)
            print(f"fit from {x0}: x = {np.round(r.x, 4).tolist()}, cost {r.fun:.4f}  [{time.time()-t0:.0f}s]")
            for c2, rr, p, op, q, o in rows:
                print(f"   ({c2:2d},{rr:+d},{p:+d}) {op:8s} Qian {q:6.3f}  ours {o:6.3f}")
            json.dump(dict(x0=x0, x=r.x.tolist(), cost=r.fun, rows=rows), open(os.path.join(HERE, "qian_fit.json"), "w"), indent=1)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def yl_norm():
    """Task 8: the factor of two between our Yang-Lee merging field and Qian's (arXiv:2609.00148), and a second cutoff.

At Qian's I = 2 point (h_x, h_z) = (8.913, 1.179) our spectrum is real and not at Yang-Lee; on our map gamma_2 = 2 is
reached near h_z ~ 2.65 at that h_x, and the two lowest levels merge near 3.4.  h_x agrees with Qian at the free point.
mode 'gate': h_z = 0 at h_x = 6.126 reproduces s4flow_ylline.json (Dphi 1.50008, gamma_2 1.6993) and the map row
    (9.0, 0) of s4flow_map.json (E0, first scalar and vector) to 1e-8.
mode 'conv': at h_x = 8.913, the conventions
      literal (1, 1); h_z x 2; h_z x 1/2; both fields x 2; both x 1/2      [(factor on h_x, factor on h_z)]
    and the two solved fields at h_x = 8.913: h_z where gamma_2 = 2, and the merging field h_ep (bisection, 1e-3).
    For each: Dphi = phi/u, gamma_2, third scalar / u, max |Im E| of the lowest levels, and Qian's calibration T = 5
    with T read two ways, the second (10, +) STATE (s4flow.classify, as so far) and the second (10, +) MULTIPLET,
    together with the weight-zero multiplicity of every (10, +) multiplet (if a (10, +) multiplet has two weight-zero
    states, "second state" and "second multiplet" differ).  Targets: Qian Dphi 1.33, Dphi3 5.88 (T = 5).
mode 'twolevel': at h_z = 0 for the map's h_x values, Z_{phi 0} = <phi|Z|0>, the gap, and chi_zz (CG solve), with the
    Hermitian predictors of the merging field h_2l = gap / (2 |Z_phi0|) and h_chi = sqrt(gap / chi) / 2, against the
    exact merging of the map.  A predictor that tracks h_ep at I = 2 can be evaluated at I = 3 by Hermitian DMRG.
mode 'i3gate': s4d's term-list version of Qian's interaction (s4d/qian_I2_cfg.json couplings, built by build_I.py
    as terms_qianYL2.pkl) diagonalized at I = 2, h_z = 0.  At h_x = 6.126, 8.913, 11 the s4d field with the same Dphi
    must be lambda h_x with one lambda (to 1e-4), and the lowest eight weight-zero levels in units of u must agree (1e-6).
    Only then is an I = 3 build of the same couplings Qian's model.  Writes yl_i3gate.json (lambda, mismatches, the
    I = 3 field list lambda x (5 ... 9)); exit status 1 on failure.
mode 'i3plan': writes s4d/qianYL2.json, s4d/qianYL3.json (copies of the couplings) and s4/run_yl_i3.sh (NOT started):
    build I = 2 terms, i3gate, then (AC only) build I = 3 bulk terms and the Hermitian I = 3 line h_z = 0 by DMRG
    (bulk_scan.py, chi = 800).  The imaginary-field I = 3 scan needs a non-Hermitian DMRG, which s4d does not have.
usage: python yl_norm.py gate | conv | twolevel [hx1,hx2,...] | i3gate | i3plan

[research file: s4/yl_norm.py]
    """
    import os
    import sys
    import json
    import time
    import numpy as np
    import scipy.sparse.linalg as sla

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('s4/yl_norm.py')))
    S4D = os.path.join(HERE, '..', 's4d')
    QIAN = dict(hx=8.913, hz=1.179, Dphi=1.33, Dphi3=5.88)
    VARIANTS = {'literal': (1.0, 1.0), 'hz x2': (1.0, 2.0), 'hz x1/2': (1.0, 0.5), 'fields x2': (2.0, 2.0),
                'fields x1/2': (0.5, 0.5)}


    def model():
        _s4flow = globals()['s4flow'](); S4Model = _s4flow.S4Model   # was: from s4flow import S4Model
        return S4Model(verbose=False)


    def point(m, hx, hz, k=40):
        _s4flow = globals()['s4flow'](); multiplets, classify, tower2 = _s4flow.multiplets, _s4flow.classify, _s4flow.tower2   # was: from s4flow import multiplets, classify, tower2
        E, c2, p = m.spectrum(hx, hz, k=k)
        ms = multiplets(E, c2, p)
        tw = tower2(ms)
        sc, vc, t10 = tw['scalar'], tw['vector'], tw['spin2']
        u = vc[0] - sc[0]
        rec = classify(E, c2, p)
        xT_state = rec['E'][rec['T_index']] if rec['T_index'] is not None else np.nan
        xT_mult = t10[1] if len(t10) > 1 else np.nan
        deg10 = [mm['deg'] for mm in ms[1:] if mm['C2'] == 10 and mm['P'] == 1][:3]
        out = dict(hx=hx, hz=hz, maxim=float(np.abs(E.imag[:6]).max()), Dphi=sc[0] / u,
                   gamma2=(sc[1] - sc[0]) / u if len(sc) > 1 else np.nan, s3=sc[2] / u if len(sc) > 2 else np.nan,
                   T_state=dict(Dphi=5 * sc[0] / xT_state, Dphi3=5 * sc[2] / xT_state if len(sc) > 2 else np.nan),
                   T_mult=dict(Dphi=5 * sc[0] / xT_mult, Dphi3=5 * sc[2] / xT_mult if len(sc) > 2 else np.nan),
                   deg10=deg10, E0=float(E[0].real), scalar=sc, vector=vc)
        return out


    def merged(m, hx, hz):
        E, _, _ = m.spectrum(hx, hz, k=12)
        return float(np.abs(E.imag[:2]).max()) > 1e-6


    def bisect(f, lo, hi, tol=1e-3):
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if not f(mid) else (lo, mid)
        return 0.5 * (lo + hi)


    def mode_gate():
        m = model()
        yl = json.load(open(os.path.join(HERE, 's4flow_ylline.json')))[0]
        r = point(m, yl['hx'], 0.0)
        mp = json.load(open(os.path.join(HERE, 's4flow_map.json')))['9.000']['rows'][0]
        r9 = point(m, 9.0, 0.0)
        g = dict(Dphi=r['Dphi'] - yl['Dphi'], gamma2=r['gamma2'] - yl['scal'][1], E0_9=r9['E0'] - mp['E0'],
                 scalar_9=r9['scalar'][0] - mp['scalar'][0], vector_9=r9['vector'][0] - mp['vector'][0])
        print('gate (all must be < 1e-8):', {k: f'{v:.1e}' for k, v in g.items()})
        return max(abs(v) for v in g.values()) < 1e-8


    def mode_conv():
        m = model()
        t0 = time.time()
        rows = {}
        for name, (fx, fz) in VARIANTS.items():
            rows[name] = point(m, fx * QIAN['hx'], fz * QIAN['hz'])
            print(f'  {name}: done [{time.time() - t0:.0f}s]', flush=True)
        hx = QIAN['hx']
        hep = bisect(lambda z: merged(m, hx, z), 0.0, 8.0)
        rows['merging'] = point(m, hx, hep * 0.999)
        g2 = lambda z: point(m, hx, z)['gamma2'] - 2
        lo, hi = 0.0, hep * 0.999
        s_lo = np.sign(g2(lo))
        if s_lo * g2(hi) < 0:
            z2 = bisect(lambda z: np.sign(g2(z)) != s_lo, lo, hi)
            rows['gamma2=2'] = point(m, hx, z2)
        out = dict(qian=QIAN, rows=rows, h_ep=hep, ratio_ep=hep / QIAN['hz'],
                   ratio_g2=rows['gamma2=2']['hz'] / QIAN['hz'] if 'gamma2=2' in rows else None)
        json.dump(out, open(os.path.join(HERE, 'yl_conv.json'), 'w'), indent=1, default=float)
        print(f"h_x = {hx}: merging at h_z = {hep:.3f} ({out['ratio_ep']:.3f} x Qian's 1.179); gamma_2 = 2 at "
              f"{rows['gamma2=2']['hz'] if 'gamma2=2' in rows else float('nan'):.3f} ({out['ratio_g2'] or float('nan'):.3f} x)")
        print(f"{'variant':14s} {'hx':>7s} {'hz':>6s}  Dphi/u  gamma2  s3/u  | T=2nd state: Dphi Dphi3 | T=2nd mult: Dphi Dphi3 | "
              f"deg(10,+)  max|Im|")
        for name, r in rows.items():
            print(f"{name:14s} {r['hx']:7.3f} {r['hz']:6.3f}  {r['Dphi']:.3f}  {r['gamma2']:.3f}  {r['s3']:.3f} | "
                  f"{r['T_state']['Dphi']:.3f} {r['T_state']['Dphi3']:.3f} | {r['T_mult']['Dphi']:.3f} {r['T_mult']['Dphi3']:.3f} | "
                  f"{r['deg10']}  {r['maxim']:.1e}")
        print(f"Qian: Dphi {QIAN['Dphi']}, Dphi3 {QIAN['Dphi3']} (T = 5)")


    def mode_twolevel(hxs=None):
        import scipy.sparse as sp
        m = model()
        mp = json.load(open(os.path.join(HERE, 's4flow_map.json')))
        hxs = hxs or [float(k) for k in sorted(mp, key=float)][::4]
        out = []
        for hx in hxs:
            H = (m.H0 + hx * m.X).tocsr()
            E, V = sla.eigsh(H, k=12, which='SA', tol=1e-11)
            o = np.argsort(E); E, V = E[o], V[:, o]
            z0 = m.Z @ V[:, 0]
            amp = np.abs(V.conj().T @ z0)
            i = int(np.argmax(amp[1:]) + 1)
            gap = E[i] - E[0]
            P = lambda x: x - V[:, 0] * np.vdot(V[:, 0], x)
            A = sla.LinearOperator(H.shape, matvec=lambda x: P(H @ P(x)) - E[0] * P(x) + 1e-12 * x, dtype=H.dtype)
            try:
                y, info = sla.cg(A, P(z0), rtol=1e-10, maxiter=5000)
            except TypeError:                                               # scipy < 1.12
                y, info = sla.cg(A, P(z0), tol=1e-10, maxiter=5000)
            chi = float(np.vdot(P(z0), y).real)
            key = f'{hx:.3f}'
            rows = mp.get(key, {}).get('rows', [])
            hep = rows[-2]['hz'] if len(rows) > 1 and rows[-1]['maxim2'] > 1e-6 else None
            rec = dict(hx=hx, gap=float(gap), Zphi0=float(amp[i]), Z_weight=float(amp[i] ** 2 / np.vdot(z0, z0).real), chi=chi,
                       h_2l=float(gap / (2 * amp[i])), h_chi=float(np.sqrt(gap / chi) / 2), h_ep_map=hep, cg_info=int(info))
            out.append(rec)
            print(f"hx {hx:.3f}: gap {gap:.4f} |Z_phi0| {amp[i]:.4f} (weight {rec['Z_weight']:.3f}) chi {chi:.4f} -> "
                  f"h_2l {rec['h_2l']:.3f}  h_chi {rec['h_chi']:.3f}  | map merging {hep}", flush=True)
        json.dump(out, open(os.path.join(HERE, 'yl_twolevel.json'), 'w'), indent=1)


    def mode_i3gate():
        import pickle
        from scipy.optimize import brentq
        sys.path.insert(0, S4D); sys.path.insert(0, os.path.join(HERE, '..', 's3'))
        import mfree2
        import s3model as M3
        d = pickle.load(open(os.path.join(S4D, 'terms_qianYL2.pkl'), 'rb'))
        orbs, terms = d['bulk_orbs'], d['bulk_terms']
        Ne = sum(1 for o in orbs if o['f'] == 0)

        def levels(h, k=6):
            """weight-(0,0) levels of both Z2 parities, and phi, dphi: (union spectrum, Dphi)."""
            mu = np.array([-h if o['f'] == 0 else h for o in orbs])
            E = {}
            for key, (P, T, z2) in dict(even=(0, 0.0, 1), odd=(0, 0.0, -1), dphi=(0, 1.0, -1)).items():
                B = M3.Basis(orbs, Ne, P, T, z2)
                E[key] = np.sort(sla.eigsh(mfree2.Operator(B, orbs, terms, mu), k=k if key != 'dphi' else 1,
                                           which='SA', tol=1e-11)[0])
            u = E['dphi'][0] - E['odd'][0]
            allE = np.sort(np.concatenate([E['even'], E['odd']]))
            return (allE - allE[0]) / u, (E['odd'][0] - E['even'][0]) / u

        m = model()
        out = dict(points={})
        lam, mism = [], []
        for hx in (6.126, QIAN['hx'], 11.0):
            E, _, _ = m.spectrum(hx, 0.0, k=30)
            x = np.sort(E.real)
            r = point(m, hx, 0.0)
            u = r['vector'][0] - r['scalar'][0]
            f = lambda h: levels(h, 2)[1] - r['Dphi']
            hs = np.linspace(0.3 * hx, 3 * hx, 28)
            vals = [f(h) for h in hs]
            br = [(hs[i], hs[i + 1]) for i in range(len(hs) - 1) if vals[i] * vals[i + 1] < 0]
            if not br:
                out['points'][hx] = dict(found=False)
                continue
            h = brentq(f, *br[0], xtol=1e-9)
            ls, _ = levels(h)
            ref = (x - x[0]) / u
            n = min(8, len(ls))
            lam.append(h / hx); mism.append(float(np.abs(ls[:n] - ref[:n]).max()))
            out['points'][hx] = dict(found=True, h_s4d=h, lam=h / hx, levels_s4d=ls[:n].tolist(), levels_S4=ref[:n].tolist(),
                                     mismatch=mism[-1])
            print(f'h_x {hx}: s4d field {h:.6f} (lambda {h / hx:.6f}), lowest-8 mismatch {mism[-1]:.1e}', flush=True)
        out['lambda'] = lam
        out['ok'] = len(lam) == 3 and np.ptp(lam) < 1e-4 * abs(lam[0]) and max(mism) < 1e-6
        out['fields_I3'] = [round(lam[0] * h, 4) for h in (5, 5.5, 6, 6.5, 7, 8, 9)] if lam else []
        json.dump(out, open(os.path.join(HERE, 'yl_i3gate.json'), 'w'), indent=1, default=float)
        print('i3gate ok' if out['ok'] else 'i3gate FAILED', '; lambda', np.round(lam, 6), '; mismatch', mism)
        sys.exit(0 if out['ok'] else 1)


    def mode_i3plan():
        cfg = json.load(open(os.path.join(S4D, 'qian_I2_cfg.json')))
        for I in (2, 3):
            json.dump(cfg, open(os.path.join(S4D, f'qianYL{I}.json'), 'w'), indent=1)
        lines = ['#!/bin/zsh', '# Task 8: second cutoff for the 5d map, Hermitian line h_z = 0 at I = 3. AC power only.',
                 'PY=~/anaconda3/envs/quantum/bin/python', 'onac() { pmset -g batt | grep -q "AC Power"; }',
                 'set -e', f'cd {S4D}',
                 '[ -f terms_qianYL2.pkl ] || $PY build_I.py 2 qianYL2.json bulk > logs/qianYL2_build.log 2>&1',
                 f'cd {HERE}', '$PY yl_norm.py i3gate || { echo "i3gate failed: s4d couplings are not the S4Model Hamiltonian"; exit 1; }',
                 f'cd {S4D}', 'until onac; do sleep 30; done',
                 '[ -f terms_qianYL3.pkl ] || $PY build_I.py 3 qianYL3.json bulk > logs/qianYL3_build.log 2>&1',
                 f"HS=$($PY -c \"import json; print(' '.join(map(str, json.load(open('{HERE}/yl_i3gate.json'))['fields_I3'])))\")",
                 'until onac; do sleep 30; done',
                 '$PY bulk_scan.py terms_qianYL3.pkl 800 14 ${=HS} > logs/qianYL3_bulkscan.log 2>&1',
                 'echo "$(date "+%F %T") yl i3 done" >> logs/qianYL3_bulkscan.log']
        p = os.path.join(HERE, 'run_yl_i3.sh')
        open(p, 'w').write('\n'.join(lines) + '\n')
        os.chmod(p, 0o755)
        print(f'wrote {p} (not started) and s4d/qianYL2.json, s4d/qianYL3.json')

    def main():
        m = sys.argv[1]
        if m == 'gate':
            sys.exit(0 if mode_gate() else 1)
        elif m == 'conv':
            mode_conv()
        elif m == 'twolevel':
            mode_twolevel([float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else None)
        elif m == 'i3gate':
            mode_i3gate()
        else:
            mode_i3plan()

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def geom():
    """Fuzzy S^4 (SO(5) Landau problem, Yang monopole of isospin I/2) with an optional Z2 monodromy defect along
a great S^2, solved on the total space S^7 -> S^4.

Conventions.  q1 = z1 + j z2, q2 = z3 + j z4 (complex structure = right multiplication by i).  Hopf map
x5 = |z1|^2+|z2|^2-|z3|^2-|z4|^2,  u := x1+i x2 = 2(z1 z3* + z2* z4),  w := x3+i x4 = 2(z2 z3* - z1* z4),
i.e. x_a = z^dag Gamma_a z.  Spin(5) = Sp(2) acts C-linearly on z by m_ab = [Gamma_a, Gamma_b]/4, inducing
x_a -> x_b, x_b -> -x_a.  On functions on S^7, X_ab f = d/de f((1 + e m_ab) psi) (a derivation); on scalar
functions of x it is x_b d_a - x_a d_b.  The Landau Hamiltonian is the Casimir C2 = sum_{a<b} ||X_ab f||^2
(spinor 5/2, vector 4), up to a constant; its lowest level is Sym^I(C^4) at C2 = I^2/2 + 2I.

Sections.  f = sum_a z^a g_a(x) with z^a the degree-I monomials (charge I under the fibre U(1), annihilated
by the fibre raising operator) and g_a scalar functions on S^4; every section is of this form.  Fibre over x:
psi0(x) lambda, lambda in SU(2); z(psi0 lambda) = A(x) (alpha, beta)^T, so z^a restricted to the fibre is
sum_mu R_{a mu}(x) alpha^{I-mu} beta^mu, with fibre norms D_mu = (I-mu)! mu!/(I+1)!.  Orthonormal fibre
components of f: s(x) = D^{1/2} R(x)^T G(x).

Defect: the great S^2 = {w = 0}.  Torus charges (parallel P rotates u, transverse T rotates w):
z_i -> P = (+1/2, -1/2, -1/2, +1/2), T = (-1/2, +1/2, -1/2, +1/2).  Twisted g's carry w^{1/2} or wbar^{1/2}.
Torus-invariant integrands (matrix elements within a (P,T) block, contracted four-orbital products) depend
only on (chi, theta), with x = (sqrt(1-y) sin th, -, sqrt(y), -, sqrt(1-y) cos th), y = sin^2 chi, at
phi_parallel = phi_transverse = 0; measure cos^2 chi sin chi sin th dchi dth.

[research file: s4d/geom.py]
    """
    import numpy as np
    from math import factorial
    from itertools import product
    from scipy.special import roots_legendre

    # ---------------------------------------------------------------- Clifford algebra
    G = np.zeros((5, 4, 4), complex)
    def _set(g, entries):
        for (i, j), v in entries.items():
            g[i - 1, j - 1] = v
    _set(G[0], {(3, 1): 1, (1, 3): 1, (2, 4): 1, (4, 2): 1})                 # x1
    _set(G[1], {(3, 1): -1j, (1, 3): 1j, (2, 4): -1j, (4, 2): 1j})           # x2
    _set(G[2], {(3, 2): 1, (2, 3): 1, (1, 4): -1, (4, 1): -1})               # x3
    _set(G[3], {(3, 2): -1j, (2, 3): 1j, (1, 4): 1j, (4, 1): -1j})           # x4
    G[4] = np.diag([1, 1, -1, -1])                                            # x5
    PAIRS = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    MGEN = [0.25 * (G[a] @ G[b] - G[b] @ G[a]) for (a, b) in PAIRS]
    QP = np.array([0.5, -0.5, -0.5, 0.5]); QT = np.array([-0.5, 0.5, -0.5, 0.5])


    def check_clifford():
        err = max(np.abs(G[a] @ G[b] + G[b] @ G[a] - 2 * (a == b) * np.eye(4)).max() for a in range(5) for b in range(5))
        herm = max(np.abs(g - g.conj().T).max() for g in G)
        cas = -sum(m @ m for m in MGEN)
        return err, herm, np.abs(cas - 2.5 * np.eye(4)).max()


    # ---------------------------------------------------------------- monomials and lifts
    def monomials(I):
        return [a for a in product(range(I + 1), repeat=4) if sum(a) == I]


    def lift(m, mons):
        """Matrix of the derivation sum_ij m_ij z_j d/dz_i on degree-I monomials: (X z^a) = sum_b M[b,a] z^b."""
        idx = {a: k for k, a in enumerate(mons)}
        n = len(mons); M = np.zeros((n, n), complex)
        for k, a in enumerate(mons):
            for i in range(4):
                if a[i] == 0: continue
                for j in range(4):
                    if m[i, j] == 0: continue
                    b = list(a); b[i] -= 1; b[j] += 1
                    M[idx[tuple(b)], k] += m[i, j] * a[i]
        return M


    def charges(a):
        a = np.array(a, float)
        return float(QP @ a), float(QT @ a)


    # ---------------------------------------------------------------- grid and fibre frames
    class Grid:
        def __init__(self, I, nchi=48, nth=48):
            self.I = I
            xc, wc = roots_legendre(nchi); chi = (xc + 1) * np.pi / 4; wchi = wc * np.pi / 4
            xt, wt = roots_legendre(nth); th = (xt + 1) * np.pi / 2; wth = wt * np.pi / 2
            CH, TH = np.meshgrid(chi, th, indexing='ij')
            self.W = (np.outer(wchi, wth) * np.cos(CH) ** 2 * np.sin(CH) * np.sin(TH)).ravel()
            y = np.sin(CH.ravel()) ** 2
            self.y = y
            self.u = np.sqrt(1 - y) * np.sin(TH.ravel())         # x1 + i x2 at phi_par = 0
            self.w = np.sqrt(y)                                   # x3 + i x4 at phi_tr = 0
            self.x5 = np.sqrt(1 - y) * np.cos(TH.ravel())
            self.X = np.stack([self.u, 0 * self.u, self.w, 0 * self.w, self.x5])   # real Cartesian x
            self.npt = len(self.W)
            # gauge psi0(x) = (u, w, (1-x5), 0)/sqrt(2(1-x5))
            s = np.sqrt(2 * (1 - self.x5))
            z = np.stack([self.u / s, self.w / s, (1 - self.x5) / s, 0 * s]).astype(complex)
            self.z0 = z
            # A(x): z(psi0 lambda) = A (alpha, beta)^T with A = [[z1,-z2*],[z2,z1*],[z3,-z4*],[z4,z3*]]
            A = np.zeros((self.npt, 4, 2), complex)
            A[:, 0, 0], A[:, 0, 1] = z[0], -z[1].conj()
            A[:, 1, 0], A[:, 1, 1] = z[1], z[0].conj()
            A[:, 2, 0], A[:, 2, 1] = z[2], -z[3].conj()
            A[:, 3, 0], A[:, 3, 1] = z[3], z[2].conj()
            self.A = A
            self.mons = monomials(I)
            self.nmon = len(self.mons)
            self.D = np.array([factorial(I - mu) * factorial(mu) / factorial(I + 1) for mu in range(I + 1)])
            # R[p, a, mu]: coefficient of alpha^{I-mu} beta^mu in z^a(A (alpha,beta))
            R = np.zeros((self.npt, self.nmon, I + 1), complex)
            for k, a in enumerate(self.mons):
                poly = np.ones((self.npt, 1), complex)
                for i in range(4):
                    for _ in range(a[i]):
                        new = np.zeros((self.npt, poly.shape[1] + 1), complex)
                        new[:, :-1] += poly * A[:, i, 0][:, None]
                        new[:, 1:] += poly * A[:, i, 1][:, None]
                        poly = new
                R[:, k, :] = poly
            self.R = R
            self.F = R * np.sqrt(self.D)[None, None, :]          # fibre values of monomials: F[p, a, mu]
            self.Mlift = [lift(m, self.mons) for m in MGEN]
            self.FM = [np.einsum('pbm,ba->pam', self.F, M) for M in self.Mlift]   # fibre values of X_A z^a


    # ---------------------------------------------------------------- scalar functions on S^4
    class Scalar:
        """phi = u^c1 ubar^c2 w^c3 wbar^c4 x5^c5 (c3, c4 may be half-integers)."""
        def __init__(self, c):
            self.c = tuple(float(v) for v in c)

        @property
        def charges(self):
            c1, c2, c3, c4, c5 = self.c
            return c1 - c2, c3 - c4

        def value(self, g):
            c1, c2, c3, c4, c5 = self.c
            return (g.u ** c1) * (g.u ** c2) * (g.w ** c3) * (g.w ** c4) * (g.x5 ** c5) + 0j   # at phi = 0: u, w real

        def grad(self, g):
            """Cartesian gradient (5 components) at the grid points."""
            c1, c2, c3, c4, c5 = self.c
            v = self.value(g)
            with np.errstate(divide='ignore', invalid='ignore'):
                du = np.where(c1 != 0, c1 * v / g.u, 0); dub = np.where(c2 != 0, c2 * v / g.u, 0)
                dw = np.where(c3 != 0, c3 * v / g.w, 0); dwb = np.where(c4 != 0, c4 * v / g.w, 0)
                d5 = np.where(c5 != 0, c5 * v / g.x5, 0)
            return np.stack([du + dub, 1j * (du - dub), dw + dwb, 1j * (dw - dwb), d5])

        def L(self, g):
            """X_ab phi = x_b d_a phi - x_a d_b phi for the 10 pairs."""
            gr = self.grad(g)
            return [g.X[b] * gr[a] - g.X[a] * gr[b] for (a, b) in PAIRS]


    def scalar_basis(p, t, K):
        """Scalar functions of charges (p, t): u~^|p| w~^|t| x5^k1 y^k2, k1 + k2 <= K (t may be half-integer)."""
        out = []
        c1, c2 = (p, 0) if p >= 0 else (0, -p)
        c3, c4 = (t, 0) if t >= 0 else (0, -t)
        for k1 in range(K + 1):
            for k2 in range(K + 1 - k1):
                out.append(Scalar((c1, c2, c3 + k2, c4 + k2, k1)))
        return out


    # ---------------------------------------------------------------- block solver
    def block_matrices(g, P, T, K, twist):
        """Gram and Casimir quadratic form on basis f = z^a phi, total charges (P, T).  twist: scalar charges
        t in Z + 1/2 (True) or Z (False)."""
        basis = []
        for k, a in enumerate(g.mons):
            Pa, Ta = charges(a)
            p, t = P - Pa, T - Ta
            if abs(p - round(p)) > 1e-9: continue
            if twist != (abs((t % 1) - 0.5) < 1e-9): continue
            for s in scalar_basis(int(round(p)), t, K):
                basis.append((k, s))
        n = len(basis)
        if n == 0:
            return None
        S = np.zeros((n, g.npt, g.I + 1), complex)
        XS = np.zeros((10, n, g.npt, g.I + 1), complex)
        for i, (k, s) in enumerate(basis):
            ph = s.value(g); Lph = s.L(g)
            S[i] = g.F[:, k, :] * ph[:, None]
            for A in range(10):
                XS[A, i] = g.FM[A][:, k, :] * ph[:, None] + g.F[:, k, :] * Lph[A][:, None]
        Wt = g.W[None, :, None]
        Gram = np.einsum('ipm,jpm->ij', S.conj() * Wt, S)
        Q = sum(np.einsum('ipm,jpm->ij', XS[A].conj() * Wt, XS[A]) for A in range(10))
        return basis, Gram, Q, S, XS


    def solve_block(g, P, T, K, twist, nlow=None, tol=1e-9):
        out = block_matrices(g, P, T, K, twist)
        if out is None:
            return None
        basis, Gram, Q, S, XS = out
        Gram = (Gram + Gram.conj().T) / 2; Q = (Q + Q.conj().T) / 2
        ev, U = np.linalg.eigh(Gram)
        keep = ev > tol * ev.max()
        B = U[:, keep] / np.sqrt(ev[keep])
        E, C = np.linalg.eigh(B.conj().T @ Q @ B)
        C = B @ C
        nlow = nlow or len(E)
        return E[:nlow], C[:, :nlow], basis, S, XS
    return namespace(locals(), globals())


@section
def s4dmrg():
    """DMRG (TeNPy, via fuzzy_sphere/twist/dmrg_twist.py) for fuzzy-S^4 Hamiltonians given as term lists.
Modes ordered by x5-latitude of the orbital (monomials: (a1+a2-a3-a4)/2; twisted: <x5> from fibre values),
flavours interleaved.  Conserved: N, 2P, 4T, parity of N_-.

[research file: s4d/s4dmrg.py]
    """
    import sys, time, numpy as np
    pass   # was: sys.path.insert(0, '<research tree>/twist')
    DT = dmrg.dmrg_twist()   # was: import dmrg_twist as DT

    def latitude(o, g=None):
        if 'lat' in o:                            # precomputed <x5> (term pickles from build_I3.py)
            return o['lat']
        if 'a' in o:
            a = o['a']; return (a[0] + a[1] - a[2] - a[3]) / 2.0
        # twisted: <x5> = int |s|^2 x5 / int |s|^2
        w = g.W[:, None] * np.abs(o['s']) ** 2
        return float(np.sum(w * g.x5[:, None]) / np.sum(w))

    ORDER = 'P-lat-T'                              # orbital ordering for the MPS chain (see order_keys); best of five at I=3

    def order_keys(orbs, g=None, scheme=None):
        """Sort keys for the MPS chain.  'lat-P-T': x5-latitude, then P, then T (flavours interleaved);
        'lat-T-P'; 'lat-snake' (P-T plane traversed boustrophedon within each latitude); 'P-lat-T'; 'random'."""
        scheme = scheme or ORDER
        lat = [round(latitude(o, g), 6) for o in orbs]
        if scheme == 'lat-P-T':
            return [(l, o['P'], o['T'], o['f']) for l, o in zip(lat, orbs)]
        if scheme == 'lat-T-P':
            return [(l, o['T'], o['P'], o['f']) for l, o in zip(lat, orbs)]
        if scheme == 'lat-snake':
            return [(l, o['P'], o['T'] * (1 if int(round(2 * o['P'])) % 4 < 2 else -1), o['f']) for l, o in zip(lat, orbs)]
        if scheme == 'P-lat-T':
            return [(o['P'], l, o['T'], o['f']) for l, o in zip(lat, orbs)]
        if scheme == 'random':
            r = np.random.default_rng(1).permutation(len(orbs))
            return [(int(r[k]),) for k in range(len(orbs))]
        raise ValueError(scheme)

    MPO_CACHE = fuzzy.work_file('s4d/mpo_cache')

    def build(orbs, terms, h, g=None, compress=True, scheme=None, cache=True):
        """MPO model for H = terms + onsite(h). With cache=True the compressed model is pickled under MPO_CACHE, keyed by
        a hash of the modes, the terms, h and the ordering, so repeated runs at the same field skip the (slow) build."""
        import hashlib, os, pickle
        if cache and compress:
            hsh = hashlib.sha1(repr(([(o['P'], o['T'], o['f'], o.get('lat')) for o in orbs], len(terms), terms[:50], terms[-50:],
                                     round(h, 8), scheme or ORDER)).encode()).hexdigest()[:16]
            os.makedirs(MPO_CACHE, exist_ok=True)
            fn = os.path.join(MPO_CACHE, f'{hsh}.pkl')
            if os.path.exists(fn):
                return pickle.load(open(fn, 'rb'))
            out = build(orbs, terms, h, g, compress, scheme, cache=False)
            pickle.dump(out, open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn)
            return out
        keys = order_keys(orbs, g, scheme)
        rank = {k: i for i, k in enumerate(sorted(set(keys)))}
        mode_m = [rank[k] for k in keys]
        charges = [[1, int(round(2 * o['P'])), int(round(4 * o['T'])), o['f']] for o in orbs]
        onsite = [-h if o['f'] == 0 else h for o in orbs]
        terms = [t for t in terms if t[0] != t[1] and t[2] != t[3]]
        model, order = DT.build_model(mode_m, charges, ['N', 'P2', 'T4', 'Zm'], terms, onsite, mods=[1, 1, 1, 2])
        if compress:                              # SVD compression (singular values < 1e-12 x max dropped; numerically lossless, not exact)
            model = DT.MPOModel(model.lat, DT.compress_mpo(model.H_MPO))
        return model, order

    def product_state_for(orbs, Ne, P, T, z2, seed=0):
        """A product state (set of occupied modes) with the requested charges, found by random search."""
        rng = np.random.default_rng(seed)
        n = len(orbs)
        Pk = np.array([o['P'] for o in orbs]); Tk = np.array([o['T'] for o in orbs]); Fk = np.array([o['f'] for o in orbs])
        for _ in range(200000):
            occ = rng.choice(n, Ne, replace=False)
            if abs(Pk[occ].sum() - P) < 1e-9 and abs(Tk[occ].sum() - T) < 1e-9 and (Fk[occ].sum() % 2 == (0 if z2 > 0 else 1)):
                return set(int(x) for x in occ)
        raise RuntimeError("no product state found")

    def best_product_state(orbs, terms, h, Ne, P, T, z2, maxflip=3):
        """Lowest-diagonal-energy occupation with the requested charges, among states reached from the
        f=0-filled reference by up to `maxflip` particle moves (exact diagonal energy of the term list)."""
        import itertools
        n = len(orbs)
        Pk = np.array([o['P'] for o in orbs]); Tk = np.array([o['T'] for o in orbs]); Fk = np.array([o['f'] for o in orbs])
        W = np.zeros((n, n))
        for (k1, k2, k3, k4, v) in terms:
            if k1 != k2 and {k1, k2} == {k3, k4}:
                sgn = 1.0 if (k1 == k4) else -1.0
                W[k1, k2] += np.real(v) * sgn
        W = W + W.T
        on = np.array([-h if f == 0 else h for f in Fk])
        def ediag(occ):
            occ = list(occ); return on[occ].sum() + 0.5 * W[np.ix_(occ, occ)].sum()
        ref = [k for k in range(n) if Fk[k] == 0][:Ne]
        if len(ref) < Ne:
            ref += [k for k in range(n) if Fk[k] == 1][:Ne - len(ref)]
        empty = [k for k in range(n) if k not in ref]
        best = None
        for m in range(maxflip + 1):
            for out in itertools.combinations(ref, m):
                for inn in itertools.combinations(empty, m):
                    occ = sorted(set(ref) - set(out) | set(inn))
                    if abs(Pk[occ].sum() - P) > 1e-9 or abs(Tk[occ].sum() - T) > 1e-9: continue
                    if Fk[occ].sum() % 2 != (0 if z2 > 0 else 1): continue
                    e = ediag(occ)
                    if best is None or e < best[0]: best = (e, occ)
            if best is not None:
                return set(best[1])
        return product_state_for(orbs, Ne, P, T, z2)

    def run(model, order, occ, chi, sweeps=14, orthogonal_to=None):
        """Two-site DMRG with a doubling chi ramp (64, 128, 256, 512, ... chi) and a fixed number of sweeps."""
        from tenpy.networks.mps import MPS
        from tenpy.algorithms import dmrg
        psi = MPS.from_product_state(model.lat.mps_sites(), DT.product_state(order, set(occ)), bc='finite')
        ramp = {0: 64, 2: 128, 4: 256}; k = 6
        while max(ramp.values()) < chi:
            ramp[k] = min(2 * max(ramp.values()), chi); k += 2
        ramp = {s: min(c, chi) for s, c in ramp.items()}
        params = {'mixer': True, 'max_E_err': 1e-12, 'max_S_err': 1e-9, 'min_sweeps': sweeps, 'max_sweeps': sweeps,
                  'trunc_params': {'chi_max': chi, 'svd_min': 1e-10}, 'chi_list': ramp, 'combine': True}
        eng = dmrg.TwoSiteDMRGEngine(psi, model, params, orthogonal_to=orthogonal_to or [])
        E, psi = eng.run()
        return E, psi

    def lowest(orbs, terms, h, Ne, P, T, z2, nstates=1, chi=400, sweeps=10, g=None, shift=2.0, verbose=0, init='best'):
        model, order = build(orbs, terms, h, g)
        occ = best_product_state(orbs, terms, h, Ne, P, T, z2) if init == 'best' else product_state_for(orbs, Ne, P, T, z2)
        Es, psis = [], []
        for k in range(nstates):
            E, psi = run(model, order, occ, chi, sweeps, orthogonal_to=psis or None)
            Es.append(E); psis.append(psi)
        return Es, psis
    return namespace(locals(), globals())


@section
def capgeom_d():
    """Cap geometry of the D_rec scheme on S^{d-1} (unit radius), any d.
V_d   = rotation average of the CHM weight 2pi (cos psi - cos th)/sin th, per unit D = int T_00
dA    = |S^{d-2}| sin^{d-2}          (area of the edge)
C     = int_edge K   = (d-2) cot th * dA          (first order, odd under th -> pi - th)
G     = int_edge K_ab K^ab = (d-2) cot^2 th * dA  (second order; R_intr = (d-2)(d-3)/sin^2 * dA is in span{dA, G})

[research file: eb_drec/higher_d/capgeom_d.py]
    """
    import numpy as np
    from math import comb, gamma, pi
    from scipy.integrate import quad
    from scipy.optimize import brentq

    def vol(n):  # |S^n|
        return 2 * pi ** ((n + 1) / 2) / gamma((n + 1) / 2)

    def geo(th, d):
        s, c = np.sin(th), np.cos(th)
        num = vol(d - 2) * quad(lambda p: (np.cos(p) - c) * np.sin(p) ** (d - 2), 0, th)[0]
        V = 2 * pi / s * num / vol(d - 1)
        dA = vol(d - 2) * s ** (d - 2)
        return dict(V=V, dA=dA, C=(d - 2) * c / s * dA if d > 2 else 0.0, G=(d - 2) * (c / s) ** 2 * dA if d > 2 else 0.0)

    def th_of_frac(f, d):  # polar cap with volume fraction f
        w = lambda t: quad(lambda p: np.sin(p) ** (d - 2), 0, t)[0] / quad(lambda p: np.sin(p) ** (d - 2), 0, pi)[0] - f
        return brentq(w, 1e-9, pi - 1e-9)

    def weights(ths, d, conds):
        M = np.array([[geo(t, d)[k] for t in ths] for k in conds]); r = np.zeros(len(conds)); r[0] = 1
        return np.linalg.solve(M, r)

    def main():
        # check d=3 against ope_gs.geo
        for l, n in ((5, 12), (6, 12)):
            c = 1 - 2 * l / n; s = np.sqrt(1 - c * c); g = geo(np.arccos(c), 3)
            ref = dict(V=(pi / 2) * (1 - c) ** 2 / s, dA=2 * pi * s, C=2 * pi * c, G=2 * pi * c * c / s)
            assert all(abs(g[k] - ref[k]) < 1e-10 for k in ref), (g, ref)
        print("d=3 geometry matches ope_gs.geo\n")

        print("d=3 fuzzy S^2, caps (h-2,h-1,h) orbitals:")
        for N in (8, 10, 12, 14, 16):
            h = N // 2; ths = [np.arccos(1 - 2 * l / N) for l in (h - 2, h - 1, h)]
            for nm, cd in (("C3", ("V", "dA", "C")), ("G3", ("V", "dA", "G"))):
                w = weights(ths, 3, cd); print(f"  N={N:2d} {nm} cos={np.round(np.cos(ths),3)} w={np.round(w,2)} sum|w|={np.sum(np.abs(w)):.1f}")

        print("\nd=5 fuzzy S^4, caps = top k X_5 levels, level k has (k+1)(I-k+1) orbitals:")
        for I in (2, 3, 4, 5, 6):
            dims = [(k + 1) * (I - k + 1) for k in range(I + 1)][::-1]; tot = comb(I + 3, 3); assert sum(dims) == tot
            fr = np.cumsum(dims)[:-1] / tot; ths = [th_of_frac(f, 5) for f in fr]
            print(f"  I={I} R={np.sqrt(I):.2f} orbitals {tot}, cap fractions {np.round(fr,3)}, cos {np.round(np.cos(ths),3)}")
            if len(ths) >= 2:
                # two caps closest to the hemisphere, area term only
                idx = sorted(range(len(ths)), key=lambda i: abs(np.cos(ths[i])))[:2]; idx.sort()
                w = weights([ths[i] for i in idx], 5, ("V", "dA")); print(f"     V,dA  caps {[i+1 for i in idx]} w={np.round(w,2)} sum|w|={np.sum(np.abs(w)):.1f}")
            if len(ths) >= 3:
                idx = sorted(range(len(ths)), key=lambda i: abs(np.cos(ths[i])))[:3]; idx.sort()
                for nm, cd in (("C3", ("V", "dA", "C")), ("G3", ("V", "dA", "G"))):
                    w = weights([ths[i] for i in idx], 5, cd); print(f"     {nm}   caps {[i+1 for i in idx]} w={np.round(w,2)} sum|w|={np.sum(np.abs(w)):.1f}")

        print("\nd=2 ring of L sites, interval of l sites = cap of half-angle pi l/L; edge = 2 points, only dA (constant):")
        for L in (24, 32, 64, 256):
            ths = [pi * l / L for l in (L // 4, L // 2 - 1)]
            M = np.array([[geo(t, 2)["V"] for t in ths], [2.0, 2.0]]); w = np.linalg.solve(M, [1, 0])
            print(f"  L={L:3d} intervals {(L//4, L//2-1)} w={np.round(w,3)} sum|w|={np.sum(np.abs(w)):.2f}")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def s4_drec():
    """Entanglement-reconstructed dilatation operator on the fuzzy S^4 (5d CFTs), exact diagonalization at I = 2.

Model: Qian's I = 2 model (arXiv:2609.00148 Eq. 3.5, conventions fixed in ../../s4/i2_final.txt):
V_(4,0) = 1, V_(2,1) = 0.011, V_(2,0) = 1.6, h_x = 5.454, two flavors, N_e = 10 in 10 orbitals.
h_x is fixed by the free-scalar condition (E_Phi - E_0)/(E_dPhi - E_Phi) = 3/2, as in App. D of the Letter
(Qian's own value is 5.366); the environment variable S4_HX overrides it.

Caps.  The stabilizer of the north pole is Spin(4) = Sp(2) x Sp(2), acting on the symplectic planes {z0, z2} and
{z1, z3} of C^4.  The LLL orbital z^a therefore lies on the X_5 level k = a0 + a2, and level k is the Spin(4) irrep
(k/2, (I-k)/2) with (k+1)(I-k+1) orbitals.  The only Spin(4)-invariant regions are unions of levels.  A cap larger
than half the orbitals has a rank-deficient density matrix, so at I = 2 the only usable cap is the top level
(3 orbitals, volume fraction 3/10).  D_rec is then Kbar / V_5(theta) with the edge term NOT cancelled.

Rotation average.  Kbar is Spin(5)-invariant, so in a basis of full multiplets {S_i} of irrep lam (one per copy i),
    <i|Kbar|j> = (1/d_lam) Tr(S_i^T K_A S_j),
provided the copies are aligned by the intertwiner Q_i solving S_i^T G_a S_i Q_i = Q_i S_1^T G_a S_1 for all ten
generators.  Multiplets are generated from the weight-(0,0) eigenstates of H with the generators (the H eigenstates
serve only as an irrep-resolved basis, as in the original 3d D_rec code).
usage: python3 -B s4_drec.py [nkeep]   -> s4_drec_I2.json

[research file: eb_drec/higher_d/s4_drec.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_drec.py')))
    S4 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "s4")
    sys.path.insert(0, S4); sys.path.insert(0, HERE)
    _model = globals()['model'](); FuzzyS4, build_H, UP, DN = _model.FuzzyS4, _model.build_H, _model.UP, _model.DN   # was: from model import FuzzyS4, build_H, UP, DN
    _run_i2 = globals()['run_i2'](); full_basis, spinflip = _run_i2.full_basis, _run_i2.spinflip   # was: from run_i2 import full_basis, spinflip
    _capgeom_d = globals()['capgeom_d'](); geo, th_of_frac = _capgeom_d.geo, _capgeom_d.th_of_frac   # was: from capgeom_d import geo, th_of_frac

    _P16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


    def popc(x):
        return _P16[x & 0xFFFF] + _P16[(x >> 16) & 0xFFFF] + _P16[(x >> 32) & 0xFFFF] + _P16[(x >> 48) & 0xFFFF]


    def one_body(M, states):
        """sum_{ij,t} M_ij c^dag_{i t} c_{j t} on the sorted fixed-N basis `states` (mode k = 2 i + t)."""
        n = len(states); idx = np.arange(n); R, C, Vv = [], [], []
        for i, j in np.argwhere(np.abs(M) > 1e-13):
            for t in (UP, DN):
                ka, kd = 2 * j + t, 2 * i + t
                has = ((states >> ka) & 1).astype(bool)
                if ka == kd:
                    R.append(idx[has]); C.append(idx[has]); Vv.append(np.full(int(has.sum()), M[i, j])); continue
                sel = has & (((states >> kd) & 1) == 0); st = states[sel]
                s1 = 1 - 2 * (popc(st & np.int64((1 << ka) - 1)) & 1)
                cur = st & ~np.int64(1 << ka)
                s2 = 1 - 2 * (popc(cur & np.int64((1 << kd) - 1)) & 1)
                new = cur | np.int64(1 << kd)
                R.append(np.searchsorted(states, new)); C.append(idx[sel]); Vv.append(M[i, j] * s1 * s2)
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(n, n))


    def invariant_span(W, G, tol=1e-6, dmax=400):
        S, _ = np.linalg.qr(W)
        while True:
            new = np.hstack([g @ S for g in G])
            for _ in range(2):
                new -= S @ (S.T @ new)
            U, sv, _ = np.linalg.svd(new, full_matrices=False)
            add = U[:, sv > tol]
            if add.shape[1] == 0:
                return S
            S, _ = np.linalg.qr(np.hstack([S, add]))
            assert S.shape[1] <= dmax


    def align(S, Sref, G):
        """Orthogonal Q with (S Q)^T G_a (S Q) = Sref^T G_a Sref for all a; returns S Q and the residual."""
        d = S.shape[1]; I_d = np.eye(d)
        if d == 1:                                             # singlets: nothing to align (overall sign is a convention)
            return S, dict(null_gap=1.0, null_sv=0.0, orth=0.0)
        gi = [S.T @ (g @ S) for g in G]; g1 = [Sref.T @ (g @ Sref) for g in G]
        A = np.vstack([np.kron(I_d, a) - np.kron(b.T, I_d) for a, b in zip(gi, g1)])   # vec(gi Q - Q g1), column-major
        lam, W = np.linalg.eigh(A.T @ A)                       # (LAPACK gesdd failed to converge on the 9000 x 900 case)
        sv = np.sqrt(np.clip(lam, 0, None))
        Q = W[:, 0].reshape(d, d, order="F"); Q *= np.sqrt(d / np.sum(Q * Q))
        orth = float(np.linalg.norm(Q.T @ Q - I_d))
        return S @ Q, dict(null_gap=float(sv[1] / max(sv[-1], 1e-300)), null_sv=float(sv[0] / sv[-1]), orth=orth)


    IRR = {0: ("(0,0)", 1), 4: ("(0,1)", 5), 10: ("(0,2)", 14), 18: ("(0,3)", 30)}   # S^4 harmonics by so(5) C2
    FLOORS = (1e-12, 1e-14, 1e-16)


    def main():
        I = 2; nkeep = int(sys.argv[1]) if len(sys.argv) > 1 else 400
        t0 = time.time()
        fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == I)); assert ncap == I + 1 and np.all(lev[:ncap] == I)
        # checks of the cap geometry: X_5 ~ diag(2k - I) lies in the vector (0,1) of End(LLL); the cap is Spin(4) invariant
        X5 = np.diag((2 * lev - I).astype(float))
        adc = np.zeros_like(X5)
        for A in range(10):
            for B in range(10):
                g = fs.Ginv[A, B]
                if g != 0.0:
                    inner = fs.reps[B] @ X5 - X5 @ fs.reps[B]
                    adc += g * (fs.reps[A] @ inner - inner @ fs.reps[A])
        adc *= fs.cas_scale
        Pc = np.diag((lev == I).astype(float))
        rk = np.linalg.matrix_rank(np.array([(R @ Pc - Pc @ R).ravel() for R in fs.reps]), tol=1e-9)
        chk = dict(X5_in_vector=float(np.linalg.norm(adc - 4 * X5) / np.linalg.norm(X5)), cap_commutant_dim=int(10 - rk))
        print(f"checks: |C_ad X5 - 4 X5|/|X5| = {chk['X5_in_vector']:.1e}, generators preserving the cap = {chk['cap_commutant_dim']} (expect 6)", flush=True)

        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)]); hx = float(os.environ.get("S4_HX", "5.454"))
        st0, ix0 = fs.basis()
        H0 = build_H(fs, V, hx, st0, ix0, inter_flavor=True)
        E, Vec = np.linalg.eigh(H0.toarray()); E, Vec = E[:nkeep], Vec[:, :nkeep]
        Rop = spinflip(fs, st0, ix0); rr = np.einsum("ij,ij->j", Vec, Rop @ Vec)
        print(f"H zero-weight sector dim {len(st0)}, kept {nkeep} states up to E-E0 = {E[-1]-E[0]:.3f} ({time.time()-t0:.0f}s)", flush=True)

        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        G = [one_body(R, stF) for R in fs.reps]
        print(f"full N_e basis {len(stF)}, generators built ({time.time()-t0:.0f}s)", flush=True)

        def embed(v):
            out = np.zeros(len(stF)); out[emb] = v; return out

        # clusters of degenerate zero-weight eigenstates -> Casimir, R, multiplet
        cl, k = [], 0
        while k < nkeep:
            k2 = k
            while k2 + 1 < nkeep and abs(E[k2 + 1] - E[k]) < 1e-7:
                k2 += 1
            cl.append(list(range(k, k2 + 1))); k = k2 + 1
        if len(cl[-1]) and cl[-1][-1] == nkeep - 1:
            cl = cl[:-1]                                       # last cluster may be truncated
        mult = []
        for c in cl:
            W = np.stack([embed(Vec[:, i]) for i in c], 1)
            c2 = fs.cas_scale * sum(fs.Ginv[A, B] * float(np.sum((G[A].T @ W[:, :1]) * (G[B] @ W[:, :1])))
                                    for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0)
            R = float(np.mean(rr[c])); key = int(round(c2))
            rec = dict(E=float(E[c[0]]), nzero=len(c), c2=float(c2), R=int(round(R)))
            if key in IRR:
                S = invariant_span(W, G); rec.update(irr=IRR[key][0], dim=S.shape[1]); rec["S"] = S
                assert S.shape[1] == IRR[key][1], (rec["E"], key, S.shape[1])
            else:
                rec.update(irr=f"C2={c2:.2f}", dim=None)
            mult.append(rec)
        E0 = mult[0]["E"]; assert mult[0]["irr"] == "(0,0)" and mult[0]["R"] == 1
        print(f"{len(mult)} multiplets; S^4-harmonic multiplets: " +
              ", ".join(f"{lab}: {sum(1 for m in mult if m['irr'] == lab)}" for lab, _ in IRR.values()) + f" ({time.time()-t0:.0f}s)", flush=True)

        # cap reduced density matrix of the ground state; cap modes are 0 .. 2*ncap-1 (lowest bits), so K_A x 1 has no sign
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        capF = (stF & mask).astype(int); restF = stF >> ncm
        _, ridx = np.unique(restF, return_inverse=True); nr = int(ridx.max()) + 1
        psi0 = embed(Vec[:, 0]); Psi = np.zeros((1 << ncm, nr)); Psi[capF, ridx] = psi0
        rho = Psi @ Psi.T; p, Ur = np.linalg.eigh(rho)
        print(f"cap: {ncap} orbitals, rho_A dim {1 << ncm}, Tr {np.trace(rho):.12f}, eigenvalues {p.min():.3e} .. {p.max():.3e}, "
              f"S_A = {-np.sum(p[p > 0] * np.log(p[p > 0])):.6f}", flush=True)
        # exact zero modes (a selection rule of this ground state) are clipped as in the 3d code (gs_scale.FLOOR);
        # the result is reported for several floors
        nker = int(np.sum(p < 1e-12))
        print(f"  {nker} eigenvalues below 1e-12 (exact zeros); clipped at the floor", flush=True)
        Kf = {fl: (Ur * (-np.log(np.clip(p, fl, None)))) @ Ur.T for fl in FLOORS}

        def applyK(K, v):
            Vm = np.zeros((1 << ncm, nr)); Vm[capF, ridx] = v; return (K @ Vm)[capF, ridx]

        th = th_of_frac(ncap / fs.d, 5); gcap = geo(th, 5)
        print(f"cap angle: volume fraction {ncap/fs.d:.3f}, cos theta {np.cos(th):.4f}, V_5 = {gcap['V']:.5f}", flush=True)

        # Rayleigh-Ritz of Kbar in each (irrep, R) sector
        pp = np.clip(p, 1e-300, None)
        out = dict(I=I, nkeep=nkeep, checks=chk, cos_theta=float(np.cos(th)), V5=gcap["V"], S_A=float(-np.sum(pp * np.log(pp))),
                   rho_min_nonzero=float(p[p >= 1e-12].min()), n_kernel=nker, floors={f"{fl:g}": {} for fl in FLOORS})
        for lab, d in IRR.values():
            for Rv in (1, -1):
                ms = [m for m in mult if m["irr"] == lab and m["R"] == Rv]
                if not ms:
                    continue
                Sref = ms[0]["S"]; al = []; diag = []
                for m in ms:
                    Sa, info = (Sref, dict(null_gap=1.0, null_sv=0.0, orth=0.0)) if m is ms[0] else align(m["S"], Sref, G)
                    al.append(Sa); diag.append(info)
                for fl in FLOORS:
                    KS = [np.stack([applyK(Kf[fl], S[:, mu]) for mu in range(d)], 1) for S in al]
                    Kb = np.array([[np.trace(al[i].T @ KS[j]) / d for j in range(len(ms))] for i in range(len(ms))])
                    asym = float(np.max(np.abs(Kb - Kb.T))); Kb = 0.5 * (Kb + Kb.T)
                    ev, U = np.linalg.eigh(Kb / gcap["V"])
                    out["floors"][f"{fl:g}"][f"{lab}{'+' if Rv > 0 else '-'}"] = dict(
                        E_H=[m["E"] - E0 for m in ms], D_rec_raw=ev.tolist(),
                        overlap2=(U ** 2).tolist(), Kbar_asym=asym, align=diag)
                print(f"  {lab} R={Rv:+d}: {len(ms)} copies, Kbar asym {asym:.1e}, worst align null_sv {max(x['null_sv'] for x in diag):.1e}", flush=True)
        for secs in out["floors"].values():
            vac = secs["(0,0)+"]["D_rec_raw"][0]
            for s in secs.values():
                s["D_rec"] = [x - vac for x in s["D_rec_raw"]]
        out["cp3"] = [dict(E=m["E"] - E0, c2=m["c2"], R=m["R"], nzero=m["nzero"]) for m in mult if m["dim"] is None][:40]
        json.dump(out, open(os.path.join(HERE, f"s4_drec_I{I}" + os.environ.get("S4_SUFFIX", "") + ".json"), "w"), indent=1)
        print(f"done ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s4_drec_report():
    """Table of the I = 2 fuzzy-S^4 D_rec spectrum against H and the 5d free scalar.
usage: python3 s4_drec_report.py [s4_drec_I2.json]

[research file: eb_drec/higher_d/s4_drec_report.py]
    """
    import json, sys, os
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_drec_report.py')))
    FREE = {"(0,0)+": [(0, "1"), (3, "phi^2"), (5, "box phi^2"), (6, "phi^4")],
            "(0,0)-": [(1.5, "phi"), (4.5, "phi^3"), (6.5, "box phi^3")],
            "(0,1)-": [(2.5, "d phi"), (5.5, "d phi^3")],
            "(0,1)+": [(4, "d phi^2"), (6, "d box phi^2")],
            "(0,2)-": [(3.5, "dd phi"), (6.5, "dd phi^3")],
            "(0,2)+": [(5, "T / dd phi^2"), (5, "dd phi^2 / T")],
            "(0,3)-": [(7.5, "3 quanta (no l=3 harmonic at I=2)")],
            "(0,3)+": [(6, "d phi dd phi, ddd phi^2")]}


    def main():
        f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "s4_drec_I2.json")
        d = json.load(open(f))
        fl = sys.argv[2] if len(sys.argv) > 2 else "1e-14"; S = d["floors"][fl]; print(f"floor {fl}")
        cal = lambda key, s: (S["(0,1)-"][key][0] - S["(0,0)-"][key][0])
        aH = 1.0 / cal("E_H", S); aR = 1.0 / cal("D_rec", S)
        print(f"I={d['I']}  cap cos theta {d['cos_theta']:.3f}, V_5 {d['V5']:.4f}, S_A {d['S_A']:.4f}, kernel {d['n_kernel']}, min nonzero rho {d['rho_min_nonzero']:.2e}")
        print(f"absolute D_rec gap d phi - phi (exact 1, no calibration): {cal('D_rec', S):.4f}")
        print("calibration: d phi - phi = 1 for both columns\n")
        print(f"{'sector':8s} {'free':>6s} {'H':>7s} {'D_rec':>7s} {'F':>6s}  label")
        for key in ("(0,0)-", "(0,0)+", "(0,1)-", "(0,1)+", "(0,2)-", "(0,2)+", "(0,3)-", "(0,3)+"):
            if key not in S:
                continue
            s = S[key]; ov = np.array(s["overlap2"])
            # anchor: phi sets the offset in both columns (vacuum = 0 by construction)
            rows = FREE.get(key, [])
            n = min(len(s["E_H"]), 4)
            for k in range(n):
                fr = rows[k] if k < len(rows) else (float("nan"), "")
                fid = float(np.max(ov[:, k])) if ov.size else float("nan")
                jH = int(np.argmax(ov[:, k])) if ov.size else -1
                print(f"{key:8s} {fr[0]:6.2f} {aH*s['E_H'][k]:7.3f} {aR*s['D_rec'][k]:7.3f} {fid:6.3f}  {fr[1]}"
                      + (f"  (closest H copy {jH})" if jH != k else ""))
        print("\nF = largest |<H copy|D_rec state>|^2.  'free' = exact 5d free-scalar dimension.")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s4_ope():
    """5d OPE coefficients from the entanglement-reconstructed states on the fuzzy S^4 (I = 2 model of Qian, h_x = 5.454 by the free-scalar
condition of App. D of the Letter; S4_HX overrides).

Same single cap as s4_drec.py (top X_5 level, 3 orbitals).  Only SO(5) scalars are needed, and for a singlet state
the rotation average is trivial: <i|Kbar|j> = <i|K_A|j>.  K_A (x) 1 conserves the total Cartan weight, so everything
lives in the weight-(0,0) sector.

Two low-energy bases, as in the 3d letter:
  "H"  : the lowest SO(5)-singlet eigenstates of H in each R sector (H used only as a basis; size scanned)
  "gs" : built from the ground state alone,
         |0>,  n^a_00 |0>,  n^a_00 n^b_00 |0>,  sum_mu N^a(X_mu^T) N^b(X_mu) |0>  for X_mu an orthonormal real basis of
         the S^4 harmonics (0,1) and (0,2) inside End(LLL), a, b in {0, x, iy, z}.
D_rec = K_A / V_5 restricted to the basis; |0_rec>, |phi>, |phi^2>, |phi^3> are its lowest states by R sector.

OPE ratios (Hu-He-Zhu form; n^z_00 = sum c^dag Z c couples to phi, n^x_00 = sum c^dag X c to 1, phi^2, ...):
  f_{phi phi phi^2}      = <phi|n^z|phi^2> / <0|n^z|phi>                        free sqrt(2) = 1.414
  f^(x)_{phi phi phi^2}  = (<phi|n^x|phi> - <0|n^x|0>) / <0|n^x|phi^2>           free 1.414
  f_{phi^2 phi^2 phi^2}  = (<phi^2|n^x|phi^2> - <0|n^x|0>) / <0|n^x|phi^2>       free 2 sqrt(2) = 2.828
  f_{phi phi^2 phi^3}    = <phi^3|n^z|phi^2> / <0|n^z|phi>  and  <phi|n^x|phi^3> / <0|n^x|phi^2>   free sqrt(3) = 1.732
usage: python3 -B s4_ope.py   -> s4_ope_I2.json

[research file: eb_drec/higher_d/s4_ope.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_ope.py'))); sys.path.insert(0, HERE)
    _s4_drec = globals()['s4_drec'](); FuzzyS4, build_H, full_basis, spinflip, popc, UP, DN, geo, th_of_frac = _s4_drec.FuzzyS4, _s4_drec.build_H, _s4_drec.full_basis, _s4_drec.spinflip, _s4_drec.popc, _s4_drec.UP, _s4_drec.DN, _s4_drec.geo, _s4_drec.th_of_frac   # was: from s4_drec import FuzzyS4, build_H, full_basis, spinflip, popc, UP, DN, geo, th_of_frac

    FL = {"0": np.eye(2), "x": np.array([[0., 1.], [1., 0.]]), "y": np.array([[0., 1.], [-1., 0.]]), "z": np.diag([1., -1.])}
    FREE = {"f_ppp2": np.sqrt(2), "f_ppp2[x]": np.sqrt(2), "f_p2p2p2": 2 * np.sqrt(2), "f_pp2p3[z]": np.sqrt(3), "f_pp2p3[x]": np.sqrt(3)}


    def one_body(M, F, states):
        """sum_{ij,st} M_ij F_st c^dag_{i s} c_{j t} on the sorted fixed-N basis (mode k = 2 i + t)."""
        n = len(states); idx = np.arange(n); R, C, Vv = [], [], []
        for i, j in np.argwhere(np.abs(M) > 1e-13):
            for s_, t in np.argwhere(np.abs(F) > 1e-13):
                ka, kd = 2 * j + t, 2 * i + s_; amp = M[i, j] * F[s_, t]
                has = ((states >> ka) & 1).astype(bool)
                if ka == kd:
                    R.append(idx[has]); C.append(idx[has]); Vv.append(np.full(int(has.sum()), amp)); continue
                sel = has & (((states >> kd) & 1) == 0); st = states[sel]
                s1 = 1 - 2 * (popc(st & np.int64((1 << ka) - 1)) & 1)
                cur = st & ~np.int64(1 << ka)
                s2 = 1 - 2 * (popc(cur & np.int64((1 << kd) - 1)) & 1)
                R.append(np.searchsorted(states, cur | np.int64(1 << kd))); C.append(idx[sel]); Vv.append(amp * s1 * s2)
        if not R:
            return sp.csr_matrix((n, n))
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(n, n))


    def harmonics(fs):
        """Orthonormal real bases (Tr X^T Y = delta) of the (0,0), (0,1), (0,2) irreps of End(LLL) under the adjoint action."""
        d = fs.d; basis = [np.eye(d)[:, [i]] @ np.eye(d)[[j], :] for i in range(d) for j in range(d)]
        Cad = np.zeros((d * d, d * d))
        for k, E in enumerate(basis):
            out = np.zeros((d, d))
            for A in range(10):
                for B in range(10):
                    g = fs.Ginv[A, B]
                    if g != 0.0:
                        inner = fs.reps[B] @ E - E @ fs.reps[B]; out += g * (fs.reps[A] @ inner - inner @ fs.reps[A])
            Cad[:, k] = fs.cas_scale * out.ravel()
        from scipy.linalg import null_space
        res = {}
        for lab, c2, dim in (("(0,0)", 0, 1), ("(0,1)", 4, 5), ("(0,2)", 10, 14)):
            Q = null_space(Cad - c2 * np.eye(d * d), rcond=1e-9); assert Q.shape[1] == dim, (lab, Q.shape)
            res[lab] = [Q[:, m].reshape(d, d) for m in range(dim)]
        return res


    def main():
        t0 = time.time(); I = 2
        fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == I))
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)])
        st0, ix0 = fs.basis(); st0 = np.asarray(st0, dtype=np.int64)
        H0 = build_H(fs, V, float(os.environ.get("S4_HX", "5.454")), st0, ix0, inter_flavor=True)
        E, Vec = np.linalg.eigh(H0.toarray())
        print(f"H: {len(st0)} states, all eigenpairs ({time.time()-t0:.0f}s)", flush=True)
        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        Emb = sp.csr_matrix((np.ones(len(st0)), (emb, np.arange(len(st0)))), shape=(len(stF), len(st0)))
        G = [one_body(R, FL["0"], stF) for R in fs.reps]
        # SO(5) Casimir on the weight-(0,0) sector
        GE = [g @ Emb for g in G]
        C0 = sum(fs.Ginv[A, B] * (Emb.T @ (G[A] @ GE[B])) for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0) * fs.cas_scale
        c2 = np.einsum("ij,ij->j", Vec, C0 @ Vec)
        Rop = spinflip(fs, st0, ix0); rr = np.einsum("ij,ij->j", Vec, Rop @ Vec)
        sing = np.abs(c2) < 1e-6
        print(f"singlets: {int(np.sum(sing & (rr > 0)))} R+ and {int(np.sum(sing & (rr < 0)))} R- of {len(E)} ({time.time()-t0:.0f}s)", flush=True)

        # cap modular Hamiltonian on the weight-(0,0) sector
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        cap0 = (st0 & mask).astype(int); rest0 = st0 >> ncm; _, ridx = np.unique(rest0, return_inverse=True); nr = int(ridx.max()) + 1
        Psi = np.zeros((1 << ncm, nr)); Psi[cap0, ridx] = Vec[:, 0]
        p, Ur = np.linalg.eigh(Psi @ Psi.T); K = (Ur * (-np.log(np.clip(p, 1e-14, None)))) @ Ur.T

        def applyK(v):
            Vm = np.zeros((1 << ncm, nr)); Vm[cap0, ridx] = v; return (K @ Vm)[cap0, ridx]

        Vcap = geo(th_of_frac(ncap / fs.d, 5), 5)["V"]
        ops = {a: one_body(np.eye(fs.d), FL[a], st0) for a in ("x", "z")}

        # ground-state basis
        psi0 = Vec[:, 0]; psiF = Emb @ psi0; gsv = [psi0]; tags = ["1"]
        n00 = {a: one_body(np.eye(fs.d) / np.sqrt(fs.d), FL[a], stF) for a in FL}
        for a in ("x", "y", "z"):
            gsv.append(Emb.T @ (n00[a] @ psiF)); tags.append(f"n{a}")
        for a in FL:
            for b in FL:
                if a == "0" and b == "0":
                    continue
                gsv.append(Emb.T @ (n00[a] @ (n00[b] @ psiF))); tags.append(f"n{a}00 n{b}00")
        Hm = harmonics(fs); leak = 0.0
        for lab in ("(0,1)", "(0,2)"):
            acc = {(a, b): np.zeros(len(stF)) for a in FL for b in FL}
            for X in Hm[lab]:
                Nb = {b: one_body(X, FL[b], stF) @ psiF for b in FL}
                for a in FL:
                    Na = one_body(X.T, FL[a], stF)
                    for b in FL:
                        acc[(a, b)] += Na @ Nb[b]
            for (a, b), v in acc.items():
                leak = max(leak, float(np.linalg.norm(v) ** 2 - np.linalg.norm(Emb.T @ v) ** 2))
                gsv.append(Emb.T @ v); tags.append(f"{lab} n{a} n{b}")
        gsv = np.array(gsv).T
        nrm = np.einsum("ij,ij->j", gsv, gsv)
        cgs = np.einsum("ij,ij->j", gsv, C0 @ gsv) / np.maximum(nrm, 1e-300)
        for k in np.nonzero(np.abs(cgs) > 1e-6)[0]:
            print(f"   non-singlet basis vector {tags[k]}: |v|^2 = {nrm[k]:.3e}, <C2> = {cgs[k]:.3e}", flush=True)
        gsv = gsv[:, (np.abs(cgs) < 1e-6) & (nrm > 1e-20)]
        print(f"ground-state basis: {gsv.shape[1]} vectors, weight outside the (0,0) sector {leak:.1e}, max Casimir {np.max(np.abs(cgs)):.1e} "
              f"({time.time()-t0:.0f}s)", flush=True)

        def sector_basis(vecs, Rv):
            P = 0.5 * (vecs + Rv * (Rop @ vecs)); U, s, _ = np.linalg.svd(P, full_matrices=False)
            return U[:, s > 1e-8 * s.max()]

        def drec_states(Bp, Bm, vac_input=False):
            """vac_input: the input |0> is the vacuum, and the R+ states are reconstructed orthogonal to it."""
            out = {}
            if vac_input:
                P = Bp - np.outer(psi0, psi0 @ Bp); U, s, _ = np.linalg.svd(P, full_matrices=False)
                Bp = np.hstack([psi0[:, None], U[:, s > 1e-8 * s.max()]])
                KB = np.stack([applyK(Bp[:, k]) for k in range(1, Bp.shape[1])], 1)
                Kb = Bp[:, 1:].T @ KB; ev, W = np.linalg.eigh(0.5 * (Kb + Kb.T) / Vcap)
                e0 = float(psi0 @ applyK(psi0)) / Vcap
                out["+"] = (np.concatenate([[e0], ev]), np.hstack([psi0[:, None], Bp[:, 1:] @ W]))
                Bp = None
            for tag, B in (("+", Bp), ("-", Bm)):
                if B is None:
                    continue
                KB = np.stack([applyK(B[:, k]) for k in range(B.shape[1])], 1)
                Kb = B.T @ KB; Kb = 0.5 * (Kb + Kb.T); ev, W = np.linalg.eigh(Kb / Vcap)
                out[tag] = (ev, B @ W)
            return out

        def ratios(v0, vp, vp2, vp3):
            me = lambda a, op, b: float(a @ (ops[op] @ b))
            if me(v0, "z", vp) < 0: vp = -vp
            if me(v0, "x", vp2) < 0: vp2 = -vp2
            if me(vp, "x", vp3) < 0: vp3 = -vp3
            return {"f_ppp2": me(vp, "z", vp2) / me(v0, "z", vp),
                    "f_ppp2[x]": (me(vp, "x", vp) - me(v0, "x", v0)) / me(v0, "x", vp2),
                    "f_p2p2p2": (me(vp2, "x", vp2) - me(v0, "x", v0)) / me(v0, "x", vp2),
                    "f_pp2p3[z]": abs(me(vp3, "z", vp2)) / me(v0, "z", vp),
                    "f_pp2p3[x]": me(vp, "x", vp3) / me(v0, "x", vp2)}

        iH = {r: np.nonzero(sing & (np.sign(rr) == r))[0] for r in (1, -1)}
        Hst = dict(v0=Vec[:, iH[1][0]], vp=Vec[:, iH[-1][0]], vp2=Vec[:, iH[1][1]], vp3=Vec[:, iH[-1][1]])
        res = {"free": FREE, "H": ratios(**Hst)}

        def summarize(name, st):
            evp, Wp = st["+"]; evm, Wm = st["-"]
            v = dict(v0=Wp[:, 0], vp=Wm[:, 0], vp2=Wp[:, 1], vp3=Wm[:, 1])
            r = ratios(**v)
            r["F"] = {k: float((v[k] @ Hst[k]) ** 2) for k in v}
            r["phi2/phi"] = float((evp[1] - evp[0]) / (evm[0] - evp[0])); r["phi3/phi"] = float((evm[1] - evp[0]) / (evm[0] - evp[0]))
            res[name] = r
        for nH in (2, 4, 8, 16, 32, 64):
            if len(iH[1]) < nH or len(iH[-1]) < nH:
                continue
            summarize(f"D_rec[H basis {nH}]", drec_states(Vec[:, iH[1][:nH]], Vec[:, iH[-1][:nH]]))
            summarize(f"  vac=|0> [H {nH}]", drec_states(Vec[:, iH[1][:nH]], Vec[:, iH[-1][:nH]], vac_input=True))
        summarize("D_rec[gs basis]", drec_states(sector_basis(gsv, 1), sector_basis(gsv, -1)))
        summarize("  vac=|0> [gs basis]", drec_states(sector_basis(gsv, 1), sector_basis(gsv, -1), vac_input=True))
        res["gs_basis_dims"] = {"+": int(sector_basis(gsv, 1).shape[1]), "-": int(sector_basis(gsv, -1).shape[1])}
        res["capture_H_in_gs"] = {k: float(np.sum((np.linalg.qr(sector_basis(gsv, 1 if k in ("v0", "vp2") else -1))[0].T @ Hst[k]) ** 2))
                                  for k in Hst}
        json.dump(res, open(os.path.join(HERE, "s4_ope_I2" + os.environ.get("S4_SUFFIX", "") + ".json"), "w"), indent=1, default=float)
        keys = list(FREE)
        print(f"\n{'':24s}" + "".join(f"{k:>12s}" for k in keys) + "   F(0, phi, phi2, phi3)        phi2/phi phi3/phi")
        for name, r in res.items():
            if not isinstance(r, dict) or "f_ppp2" not in r:
                continue
            extra = ("   " + " ".join(f"{r['F'][k]:.3f}" for k in ("v0", "vp", "vp2", "vp3")) + f"   {r['phi2/phi']:8.3f} {r['phi3/phi']:8.3f}") if "F" in r else ""
            print(f"{name:24s}" + "".join(f"{r[k]:12.4f}" for k in keys) + extra)
        print(f"ground-state basis dims {res['gs_basis_dims']}, capture of H states {res['capture_H_in_gs']}")
        print(f"done ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s4_ope_full():
    """[s4_ope.py with the full matrix algebra: env S4_HARM=all adds the fibre irreps (2,0), (2,1), (4,0) of End(LLL)
 to the density pairs; S4_THREE=1 adds n^c_00 times every two-density vector.  Output s4_ope_I2_{tag}.json]
5d OPE coefficients from the entanglement-reconstructed states on the fuzzy S^4 (I = 2, Qian's free-scalar point).

Same single cap as s4_drec.py (top X_5 level, 3 orbitals).  Only SO(5) scalars are needed, and for a singlet state
the rotation average is trivial: <i|Kbar|j> = <i|K_A|j>.  K_A (x) 1 conserves the total Cartan weight, so everything
lives in the weight-(0,0) sector.

Two low-energy bases, as in the 3d letter:
  "H"  : the lowest SO(5)-singlet eigenstates of H in each R sector (H used only as a basis; size scanned)
  "gs" : built from the ground state alone,
         |0>,  n^a_00 |0>,  n^a_00 n^b_00 |0>,  sum_mu N^a(X_mu^T) N^b(X_mu) |0>  for X_mu an orthonormal real basis of
         the S^4 harmonics (0,1) and (0,2) inside End(LLL), a, b in {0, x, iy, z}.
D_rec = K_A / V_5 restricted to the basis; |0_rec>, |phi>, |phi^2>, |phi^3> are its lowest states by R sector.

OPE ratios (Hu-He-Zhu form; n^z_00 = sum c^dag Z c couples to phi, n^x_00 = sum c^dag X c to 1, phi^2, ...):
  f_{phi phi phi^2}      = <phi|n^z|phi^2> / <0|n^z|phi>                        free sqrt(2) = 1.414
  f^(x)_{phi phi phi^2}  = (<phi|n^x|phi> - <0|n^x|0>) / <0|n^x|phi^2>           free 1.414
  f_{phi^2 phi^2 phi^2}  = (<phi^2|n^x|phi^2> - <0|n^x|0>) / <0|n^x|phi^2>       free 2 sqrt(2) = 2.828
  f_{phi phi^2 phi^3}    = <phi^3|n^z|phi^2> / <0|n^z|phi>  and  <phi|n^x|phi^3> / <0|n^x|phi^2>   free sqrt(3) = 1.732
usage: python3 -B s4_ope.py   -> s4_ope_I2.json

[research file: eb_drec/higher_d/s4_ope_full.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_ope_full.py'))); sys.path.insert(0, HERE)
    _s4_drec = globals()['s4_drec'](); FuzzyS4, build_H, full_basis, spinflip, popc, UP, DN, geo, th_of_frac = _s4_drec.FuzzyS4, _s4_drec.build_H, _s4_drec.full_basis, _s4_drec.spinflip, _s4_drec.popc, _s4_drec.UP, _s4_drec.DN, _s4_drec.geo, _s4_drec.th_of_frac   # was: from s4_drec import FuzzyS4, build_H, full_basis, spinflip, popc, UP, DN, geo, th_of_frac

    FL = {"0": np.eye(2), "x": np.array([[0., 1.], [1., 0.]]), "y": np.array([[0., 1.], [-1., 0.]]), "z": np.diag([1., -1.])}
    FREE = {"f_ppp2": np.sqrt(2), "f_ppp2[x]": np.sqrt(2), "f_p2p2p2": 2 * np.sqrt(2), "f_pp2p3[z]": np.sqrt(3), "f_pp2p3[x]": np.sqrt(3)}


    def one_body(M, F, states):
        """sum_{ij,st} M_ij F_st c^dag_{i s} c_{j t} on the sorted fixed-N basis (mode k = 2 i + t)."""
        n = len(states); idx = np.arange(n); R, C, Vv = [], [], []
        for i, j in np.argwhere(np.abs(M) > 1e-13):
            for s_, t in np.argwhere(np.abs(F) > 1e-13):
                ka, kd = 2 * j + t, 2 * i + s_; amp = M[i, j] * F[s_, t]
                has = ((states >> ka) & 1).astype(bool)
                if ka == kd:
                    R.append(idx[has]); C.append(idx[has]); Vv.append(np.full(int(has.sum()), amp)); continue
                sel = has & (((states >> kd) & 1) == 0); st = states[sel]
                s1 = 1 - 2 * (popc(st & np.int64((1 << ka) - 1)) & 1)
                cur = st & ~np.int64(1 << ka)
                s2 = 1 - 2 * (popc(cur & np.int64((1 << kd) - 1)) & 1)
                R.append(np.searchsorted(states, cur | np.int64(1 << kd))); C.append(idx[sel]); Vv.append(amp * s1 * s2)
        if not R:
            return sp.csr_matrix((n, n))
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(n, n))


    def harmonics(fs):
        """Orthonormal real bases (Tr X^T Y = delta) of the (0,0), (0,1), (0,2) irreps of End(LLL) under the adjoint action."""
        d = fs.d; basis = [np.eye(d)[:, [i]] @ np.eye(d)[[j], :] for i in range(d) for j in range(d)]
        Cad = np.zeros((d * d, d * d))
        for k, E in enumerate(basis):
            out = np.zeros((d, d))
            for A in range(10):
                for B in range(10):
                    g = fs.Ginv[A, B]
                    if g != 0.0:
                        inner = fs.reps[B] @ E - E @ fs.reps[B]; out += g * (fs.reps[A] @ inner - inner @ fs.reps[A])
            Cad[:, k] = fs.cas_scale * out.ravel()
        from scipy.linalg import null_space
        res = {}
        for lab, c2, dim in (("(0,0)", 0, 1), ("(0,1)", 4, 5), ("(0,2)", 10, 14), ("(2,0)", 6, 10), ("(2,1)", 12, 35), ("(4,0)", 16, 35)):
            Q = null_space(Cad - c2 * np.eye(d * d), rcond=1e-9); assert Q.shape[1] == dim, (lab, Q.shape)
            res[lab] = [Q[:, m].reshape(d, d) for m in range(dim)]
        return res


    def main():
        t0 = time.time(); I = 2
        fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == I))
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)])
        st0, ix0 = fs.basis(); st0 = np.asarray(st0, dtype=np.int64)
        H0 = build_H(fs, V, float(os.environ.get("S4_HX", "5.454")), st0, ix0, inter_flavor=True)
        E, Vec = np.linalg.eigh(H0.toarray())
        print(f"H: {len(st0)} states, all eigenpairs ({time.time()-t0:.0f}s)", flush=True)
        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        Emb = sp.csr_matrix((np.ones(len(st0)), (emb, np.arange(len(st0)))), shape=(len(stF), len(st0)))
        G = [one_body(R, FL["0"], stF) for R in fs.reps]
        # SO(5) Casimir on the weight-(0,0) sector
        GE = [g @ Emb for g in G]
        C0 = sum(fs.Ginv[A, B] * (Emb.T @ (G[A] @ GE[B])) for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0) * fs.cas_scale
        c2 = np.einsum("ij,ij->j", Vec, C0 @ Vec)
        Rop = spinflip(fs, st0, ix0); rr = np.einsum("ij,ij->j", Vec, Rop @ Vec)
        sing = np.abs(c2) < 1e-6
        print(f"singlets: {int(np.sum(sing & (rr > 0)))} R+ and {int(np.sum(sing & (rr < 0)))} R- of {len(E)} ({time.time()-t0:.0f}s)", flush=True)

        # cap modular Hamiltonian on the weight-(0,0) sector
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        cap0 = (st0 & mask).astype(int); rest0 = st0 >> ncm; _, ridx = np.unique(rest0, return_inverse=True); nr = int(ridx.max()) + 1
        Psi = np.zeros((1 << ncm, nr)); Psi[cap0, ridx] = Vec[:, 0]
        p, Ur = np.linalg.eigh(Psi @ Psi.T); K = (Ur * (-np.log(np.clip(p, 1e-14, None)))) @ Ur.T

        def applyK(v):
            Vm = np.zeros((1 << ncm, nr)); Vm[cap0, ridx] = v; return (K @ Vm)[cap0, ridx]

        Vcap = geo(th_of_frac(ncap / fs.d, 5), 5)["V"]
        ops = {a: one_body(np.eye(fs.d), FL[a], st0) for a in ("x", "z")}

        # ground-state basis
        psi0 = Vec[:, 0]; psiF = Emb @ psi0; gsv = [psi0]; tags = ["1"]
        n00 = {a: one_body(np.eye(fs.d) / np.sqrt(fs.d), FL[a], stF) for a in FL}
        for a in ("x", "y", "z"):
            gsv.append(Emb.T @ (n00[a] @ psiF)); tags.append(f"n{a}")
        for a in FL:
            for b in FL:
                if a == "0" and b == "0":
                    continue
                gsv.append(Emb.T @ (n00[a] @ (n00[b] @ psiF))); tags.append(f"n{a}00 n{b}00")
        Hm = harmonics(fs); leak = 0.0
        assert sum(len(v) for v in Hm.values()) == fs.d ** 2
        HARM = ("(0,1)", "(0,2)") + (("(2,0)", "(2,1)", "(4,0)") if os.environ.get("S4_HARM", "base") == "all" else ())
        two_start = len(gsv)
        for lab in HARM:
            acc = {(a, b): np.zeros(len(stF)) for a in FL for b in FL}
            for X in Hm[lab]:
                Nb = {b: one_body(X, FL[b], stF) @ psiF for b in FL}
                for a in FL:
                    Na = one_body(X.T, FL[a], stF)
                    for b in FL:
                        acc[(a, b)] += Na @ Nb[b]
            for (a, b), v in acc.items():
                leak = max(leak, float(np.linalg.norm(v) ** 2 - np.linalg.norm(Emb.T @ v) ** 2))
                gsv.append(Emb.T @ v); tags.append(f"{lab} n{a} n{b}")
        if os.environ.get("S4_THREE", "0") == "1":
            two = [Emb @ v for v in gsv[1:]]
            for c in FL:
                for k, v in enumerate(two):
                    gsv.append(Emb.T @ (n00[c] @ v)); tags.append(f"n{c}00 * [{tags[k + 1]}]")
        gsv = np.array(gsv).T
        nrm = np.einsum("ij,ij->j", gsv, gsv)
        cgs = np.einsum("ij,ij->j", gsv, C0 @ gsv) / np.maximum(nrm, 1e-300)
        for k in np.nonzero(np.abs(cgs) > 1e-6)[0]:
            print(f"   non-singlet basis vector {tags[k]}: |v|^2 = {nrm[k]:.3e}, <C2> = {cgs[k]:.3e}", flush=True)
        gsv = gsv[:, (np.abs(cgs) < 1e-6) & (nrm > 1e-20)]
        print(f"ground-state basis: {gsv.shape[1]} vectors, weight outside the (0,0) sector {leak:.1e}, max Casimir {np.max(np.abs(cgs)):.1e} "
              f"({time.time()-t0:.0f}s)", flush=True)

        def sector_basis(vecs, Rv):
            P = 0.5 * (vecs + Rv * (Rop @ vecs)); U, s, _ = np.linalg.svd(P, full_matrices=False)
            return U[:, s > 1e-8 * s.max()]

        def drec_states(Bp, Bm, vac_input=False):
            """vac_input: the input |0> is the vacuum, and the R+ states are reconstructed orthogonal to it."""
            out = {}
            if vac_input:
                P = Bp - np.outer(psi0, psi0 @ Bp); U, s, _ = np.linalg.svd(P, full_matrices=False)
                Bp = np.hstack([psi0[:, None], U[:, s > 1e-8 * s.max()]])
                KB = np.stack([applyK(Bp[:, k]) for k in range(1, Bp.shape[1])], 1)
                Kb = Bp[:, 1:].T @ KB; ev, W = np.linalg.eigh(0.5 * (Kb + Kb.T) / Vcap)
                e0 = float(psi0 @ applyK(psi0)) / Vcap
                out["+"] = (np.concatenate([[e0], ev]), np.hstack([psi0[:, None], Bp[:, 1:] @ W]))
                Bp = None
            for tag, B in (("+", Bp), ("-", Bm)):
                if B is None:
                    continue
                KB = np.stack([applyK(B[:, k]) for k in range(B.shape[1])], 1)
                Kb = B.T @ KB; Kb = 0.5 * (Kb + Kb.T); ev, W = np.linalg.eigh(Kb / Vcap)
                out[tag] = (ev, B @ W)
            return out

        def ratios(v0, vp, vp2, vp3):
            me = lambda a, op, b: float(a @ (ops[op] @ b))
            if me(v0, "z", vp) < 0: vp = -vp
            if me(v0, "x", vp2) < 0: vp2 = -vp2
            if me(vp, "x", vp3) < 0: vp3 = -vp3
            return {"f_ppp2": me(vp, "z", vp2) / me(v0, "z", vp),
                    "f_ppp2[x]": (me(vp, "x", vp) - me(v0, "x", v0)) / me(v0, "x", vp2),
                    "f_p2p2p2": (me(vp2, "x", vp2) - me(v0, "x", v0)) / me(v0, "x", vp2),
                    "f_pp2p3[z]": abs(me(vp3, "z", vp2)) / me(v0, "z", vp),
                    "f_pp2p3[x]": me(vp, "x", vp3) / me(v0, "x", vp2)}

        iH = {r: np.nonzero(sing & (np.sign(rr) == r))[0] for r in (1, -1)}
        Hst = dict(v0=Vec[:, iH[1][0]], vp=Vec[:, iH[-1][0]], vp2=Vec[:, iH[1][1]], vp3=Vec[:, iH[-1][1]])
        res = {"free": FREE, "H": ratios(**Hst)}

        def summarize(name, st):
            evp, Wp = st["+"]; evm, Wm = st["-"]
            v = dict(v0=Wp[:, 0], vp=Wm[:, 0], vp2=Wp[:, 1], vp3=Wm[:, 1])
            r = ratios(**v)
            r["F"] = {k: float((v[k] @ Hst[k]) ** 2) for k in v}
            r["phi2/phi"] = float((evp[1] - evp[0]) / (evm[0] - evp[0])); r["phi3/phi"] = float((evm[1] - evp[0]) / (evm[0] - evp[0]))
            res[name] = r
        for nH in (2, 4, 8, 16, 32, 64):
            if len(iH[1]) < nH or len(iH[-1]) < nH:
                continue
            summarize(f"D_rec[H basis {nH}]", drec_states(Vec[:, iH[1][:nH]], Vec[:, iH[-1][:nH]]))
            summarize(f"  vac=|0> [H {nH}]", drec_states(Vec[:, iH[1][:nH]], Vec[:, iH[-1][:nH]], vac_input=True))
        summarize("D_rec[all singlets]", drec_states(Vec[:, iH[1]], Vec[:, iH[-1]]))
        summarize("  vac=|0> [all singlets]", drec_states(Vec[:, iH[1]], Vec[:, iH[-1]], vac_input=True))
        summarize("D_rec[gs basis]", drec_states(sector_basis(gsv, 1), sector_basis(gsv, -1)))
        summarize("  vac=|0> [gs basis]", drec_states(sector_basis(gsv, 1), sector_basis(gsv, -1), vac_input=True))
        res["gs_basis_dims"] = {"+": int(sector_basis(gsv, 1).shape[1]), "-": int(sector_basis(gsv, -1).shape[1])}
        res["capture_H_in_gs"] = {k: float(np.sum((np.linalg.qr(sector_basis(gsv, 1 if k in ("v0", "vp2") else -1))[0].T @ Hst[k]) ** 2))
                                  for k in Hst}
        TAG = os.environ.get("S4_HARM", "base") + ("_three" if os.environ.get("S4_THREE", "0") == "1" else "")
        json.dump(res, open(os.path.join(HERE, f"s4_ope_I2_{TAG}" + os.environ.get("S4_SUFFIX", "") + ".json"), "w"), indent=1, default=float)
        keys = list(FREE)
        print(f"\n{'':24s}" + "".join(f"{k:>12s}" for k in keys) + "   F(0, phi, phi2, phi3)        phi2/phi phi3/phi")
        for name, r in res.items():
            if not isinstance(r, dict) or "f_ppp2" not in r:
                continue
            extra = ("   " + " ".join(f"{r['F'][k]:.3f}" for k in ("v0", "vp", "vp2", "vp3")) + f"   {r['phi2/phi']:8.3f} {r['phi3/phi']:8.3f}") if "F" in r else ""
            print(f"{name:24s}" + "".join(f"{r[k]:12.4f}" for k in keys) + extra)
        print(f"ground-state basis dims {res['gs_basis_dims']}, capture of H states {res['capture_H_in_gs']}")
        print(f"done ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s4_desc():
    """[s4_drec.py + the descendant projection of the Letter (Sec. V) on S^4: the (0,1) part of the top-level cap K_A,
 acting on the reconstructed d Phi^2, gives the d^2 Phi^2 direction, projected out of (0,2)+.  -> s4_desc_I2.json]
Entanglement-reconstructed dilatation operator on the fuzzy S^4 (5d CFTs), exact diagonalization at I = 2.

Model: Qian's I = 2 model (arXiv:2609.00148 Eq. 3.5, conventions fixed in ../../s4/i2_final.txt):
V_(4,0) = 1, V_(2,1) = 0.011, V_(2,0) = 1.6, h_x = 5.454, two flavors, N_e = 10 in 10 orbitals.
h_x is fixed by the free-scalar condition (E_Phi - E_0)/(E_dPhi - E_Phi) = 3/2, as in App. D of the Letter
(Qian's own value is 5.366); the environment variable S4_HX overrides it.

Caps.  The stabilizer of the north pole is Spin(4) = Sp(2) x Sp(2), acting on the symplectic planes {z0, z2} and
{z1, z3} of C^4.  The LLL orbital z^a therefore lies on the X_5 level k = a0 + a2, and level k is the Spin(4) irrep
(k/2, (I-k)/2) with (k+1)(I-k+1) orbitals.  The only Spin(4)-invariant regions are unions of levels.  A cap larger
than half the orbitals has a rank-deficient density matrix, so at I = 2 the only usable cap is the top level
(3 orbitals, volume fraction 3/10).  D_rec is then Kbar / V_5(theta) with the edge term NOT cancelled.

Rotation average.  Kbar is Spin(5)-invariant, so in a basis of full multiplets {S_i} of irrep lam (one per copy i),
    <i|Kbar|j> = (1/d_lam) Tr(S_i^T K_A S_j),
provided the copies are aligned by the intertwiner Q_i solving S_i^T G_a S_i Q_i = Q_i S_1^T G_a S_1 for all ten
generators.  Multiplets are generated from the weight-(0,0) eigenstates of H with the generators (the H eigenstates
serve only as an irrep-resolved basis, as in the original 3d D_rec code).
usage: python3 -B s4_drec.py [nkeep]   -> s4_drec_I2.json

[research file: eb_drec/higher_d/s4_desc.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_desc.py')))
    S4 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "s4")
    sys.path.insert(0, S4); sys.path.insert(0, HERE)
    _model = globals()['model'](); FuzzyS4, build_H, UP, DN = _model.FuzzyS4, _model.build_H, _model.UP, _model.DN   # was: from model import FuzzyS4, build_H, UP, DN
    _run_i2 = globals()['run_i2'](); full_basis, spinflip = _run_i2.full_basis, _run_i2.spinflip   # was: from run_i2 import full_basis, spinflip
    _capgeom_d = globals()['capgeom_d'](); geo, th_of_frac = _capgeom_d.geo, _capgeom_d.th_of_frac   # was: from capgeom_d import geo, th_of_frac

    _P16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


    def popc(x):
        return _P16[x & 0xFFFF] + _P16[(x >> 16) & 0xFFFF] + _P16[(x >> 32) & 0xFFFF] + _P16[(x >> 48) & 0xFFFF]


    def one_body(M, states):
        """sum_{ij,t} M_ij c^dag_{i t} c_{j t} on the sorted fixed-N basis `states` (mode k = 2 i + t)."""
        n = len(states); idx = np.arange(n); R, C, Vv = [], [], []
        for i, j in np.argwhere(np.abs(M) > 1e-13):
            for t in (UP, DN):
                ka, kd = 2 * j + t, 2 * i + t
                has = ((states >> ka) & 1).astype(bool)
                if ka == kd:
                    R.append(idx[has]); C.append(idx[has]); Vv.append(np.full(int(has.sum()), M[i, j])); continue
                sel = has & (((states >> kd) & 1) == 0); st = states[sel]
                s1 = 1 - 2 * (popc(st & np.int64((1 << ka) - 1)) & 1)
                cur = st & ~np.int64(1 << ka)
                s2 = 1 - 2 * (popc(cur & np.int64((1 << kd) - 1)) & 1)
                new = cur | np.int64(1 << kd)
                R.append(np.searchsorted(states, new)); C.append(idx[sel]); Vv.append(M[i, j] * s1 * s2)
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(n, n))


    def invariant_span(W, G, tol=1e-6, dmax=400):
        S, _ = np.linalg.qr(W)
        while True:
            new = np.hstack([g @ S for g in G])
            for _ in range(2):
                new -= S @ (S.T @ new)
            U, sv, _ = np.linalg.svd(new, full_matrices=False)
            add = U[:, sv > tol]
            if add.shape[1] == 0:
                return S
            S, _ = np.linalg.qr(np.hstack([S, add]))
            assert S.shape[1] <= dmax


    def align(S, Sref, G):
        """Orthogonal Q with (S Q)^T G_a (S Q) = Sref^T G_a Sref for all a; returns S Q and the residual."""
        d = S.shape[1]; I_d = np.eye(d)
        if d == 1:                                             # singlets: nothing to align (overall sign is a convention)
            return S, dict(null_gap=1.0, null_sv=0.0, orth=0.0)
        gi = [S.T @ (g @ S) for g in G]; g1 = [Sref.T @ (g @ Sref) for g in G]
        A = np.vstack([np.kron(I_d, a) - np.kron(b.T, I_d) for a, b in zip(gi, g1)])   # vec(gi Q - Q g1), column-major
        lam, W = np.linalg.eigh(A.T @ A)                       # (LAPACK gesdd failed to converge on the 9000 x 900 case)
        sv = np.sqrt(np.clip(lam, 0, None))
        Q = W[:, 0].reshape(d, d, order="F"); Q *= np.sqrt(d / np.sum(Q * Q))
        orth = float(np.linalg.norm(Q.T @ Q - I_d))
        return S @ Q, dict(null_gap=float(sv[1] / max(sv[-1], 1e-300)), null_sv=float(sv[0] / sv[-1]), orth=orth)


    IRR = {0: ("(0,0)", 1), 4: ("(0,1)", 5), 10: ("(0,2)", 14)}   # S^4 harmonics by so(5) C2
    FLOORS = (1e-12, 1e-14, 1e-16)


    def main():
        I = 2; nkeep = int(sys.argv[1]) if len(sys.argv) > 1 else 400
        t0 = time.time()
        fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == I)); assert ncap == I + 1 and np.all(lev[:ncap] == I)
        # checks of the cap geometry: X_5 ~ diag(2k - I) lies in the vector (0,1) of End(LLL); the cap is Spin(4) invariant
        X5 = np.diag((2 * lev - I).astype(float))
        adc = np.zeros_like(X5)
        for A in range(10):
            for B in range(10):
                g = fs.Ginv[A, B]
                if g != 0.0:
                    inner = fs.reps[B] @ X5 - X5 @ fs.reps[B]
                    adc += g * (fs.reps[A] @ inner - inner @ fs.reps[A])
        adc *= fs.cas_scale
        Pc = np.diag((lev == I).astype(float))
        rk = np.linalg.matrix_rank(np.array([(R @ Pc - Pc @ R).ravel() for R in fs.reps]), tol=1e-9)
        chk = dict(X5_in_vector=float(np.linalg.norm(adc - 4 * X5) / np.linalg.norm(X5)), cap_commutant_dim=int(10 - rk))
        print(f"checks: |C_ad X5 - 4 X5|/|X5| = {chk['X5_in_vector']:.1e}, generators preserving the cap = {chk['cap_commutant_dim']} (expect 6)", flush=True)

        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)]); hx = float(os.environ.get("S4_HX", "5.454"))
        st0, ix0 = fs.basis()
        H0 = build_H(fs, V, hx, st0, ix0, inter_flavor=True)
        E, Vec = np.linalg.eigh(H0.toarray()); E, Vec = E[:nkeep], Vec[:, :nkeep]
        Rop = spinflip(fs, st0, ix0); rr = np.einsum("ij,ij->j", Vec, Rop @ Vec)
        print(f"H zero-weight sector dim {len(st0)}, kept {nkeep} states up to E-E0 = {E[-1]-E[0]:.3f} ({time.time()-t0:.0f}s)", flush=True)

        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        G = [one_body(R, stF) for R in fs.reps]
        print(f"full N_e basis {len(stF)}, generators built ({time.time()-t0:.0f}s)", flush=True)

        def embed(v):
            out = np.zeros(len(stF)); out[emb] = v; return out

        # clusters of degenerate zero-weight eigenstates -> Casimir, R, multiplet
        cl, k = [], 0
        while k < nkeep:
            k2 = k
            while k2 + 1 < nkeep and abs(E[k2 + 1] - E[k]) < 1e-7:
                k2 += 1
            cl.append(list(range(k, k2 + 1))); k = k2 + 1
        if len(cl[-1]) and cl[-1][-1] == nkeep - 1:
            cl = cl[:-1]                                       # last cluster may be truncated
        mult = []
        for c in cl:
            W = np.stack([embed(Vec[:, i]) for i in c], 1)
            c2 = fs.cas_scale * sum(fs.Ginv[A, B] * float(np.sum((G[A].T @ W[:, :1]) * (G[B] @ W[:, :1])))
                                    for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0)
            R = float(np.mean(rr[c])); key = int(round(c2))
            rec = dict(E=float(E[c[0]]), nzero=len(c), c2=float(c2), R=int(round(R)))
            if key in IRR:
                S = invariant_span(W, G); rec.update(irr=IRR[key][0], dim=S.shape[1]); rec["S"] = S
                assert S.shape[1] == IRR[key][1], (rec["E"], key, S.shape[1])
            else:
                rec.update(irr=f"C2={c2:.2f}", dim=None)
            mult.append(rec)
        E0 = mult[0]["E"]; assert mult[0]["irr"] == "(0,0)" and mult[0]["R"] == 1
        print(f"{len(mult)} multiplets; S^4-harmonic multiplets: " +
              ", ".join(f"{lab}: {sum(1 for m in mult if m['irr'] == lab)}" for lab, _ in IRR.values()) + f" ({time.time()-t0:.0f}s)", flush=True)

        # cap reduced density matrix of the ground state; cap modes are 0 .. 2*ncap-1 (lowest bits), so K_A x 1 has no sign
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        capF = (stF & mask).astype(int); restF = stF >> ncm
        _, ridx = np.unique(restF, return_inverse=True); nr = int(ridx.max()) + 1
        psi0 = embed(Vec[:, 0]); Psi = np.zeros((1 << ncm, nr)); Psi[capF, ridx] = psi0
        rho = Psi @ Psi.T; p, Ur = np.linalg.eigh(rho)
        print(f"cap: {ncap} orbitals, rho_A dim {1 << ncm}, Tr {np.trace(rho):.12f}, eigenvalues {p.min():.3e} .. {p.max():.3e}, "
              f"S_A = {-np.sum(p[p > 0] * np.log(p[p > 0])):.6f}", flush=True)
        # exact zero modes (a selection rule of this ground state) are clipped as in the 3d code (gs_scale.FLOOR);
        # the result is reported for several floors
        nker = int(np.sum(p < 1e-12))
        print(f"  {nker} eigenvalues below 1e-12 (exact zeros); clipped at the floor", flush=True)
        Kf = {fl: (Ur * (-np.log(np.clip(p, fl, None)))) @ Ur.T for fl in FLOORS}

        def applyK(K, v):
            Vm = np.zeros((1 << ncm, nr)); Vm[capF, ridx] = v; return (K @ Vm)[capF, ridx]

        th = th_of_frac(ncap / fs.d, 5); gcap = geo(th, 5)
        print(f"cap angle: volume fraction {ncap/fs.d:.3f}, cos theta {np.cos(th):.4f}, V_5 = {gcap['V']:.5f}", flush=True)

        # ---- descendant projection (Sec. 3 of the letter, carried to S^4) ----------------------------------------------
        K = Kf[1e-14]; V5 = gcap["V"]
        secs = {}
        for lab, d in IRR.values():
            for Rv in (1, -1):
                ms = [m for m in mult if m["irr"] == lab and m["R"] == Rv]
                if not ms:
                    continue
                Sref = ms[0]["S"]; al = [Sref] + [align(m["S"], Sref, G)[0] for m in ms[1:]]
                KS = [np.stack([applyK(K, S[:, mu]) for mu in range(d)], 1) for S in al]
                Kb = np.array([[np.trace(al[i].T @ KS[j]) / d for j in range(len(ms))] for i in range(len(ms))]); Kb = 0.5 * (Kb + Kb.T)
                ev, U = np.linalg.eigh(Kb / V5)
                secs[(lab, Rv)] = dict(S=al, KS=KS, ev=ev, U=U, EH=np.array([m["E"] - E0 for m in ms]), d=d)
        vac = secs[("(0,0)", 1)]["ev"][0]; gR = secs[("(0,1)", -1)]["ev"][0] - secs[("(0,0)", -1)]["ev"][0]
        gH = secs[("(0,1)", -1)]["EH"][0] - secs[("(0,0)", -1)]["EH"][0]
        gens = lambda S: [S.T @ (g @ S) for g in G]

        def lam_matrix(hi, lo, Rv):
            """reduced (0,1)-component of <hi copy i| K_A |lo copy j>: Lambda_ij, in the aligned bases."""
            A, B = secs[(hi, Rv)], secs[(lo, Rv)]; dh, dl = A["d"], B["d"]
            gh, gl = gens(A["S"][0]), gens(B["S"][0])
            # Casimir superoperator on Hom(lo, hi): X -> sum Ginv_ab ad_a ad_b X, ad_a X = gh_a X - X gl_a
            n2 = dh * dl; Cs = np.zeros((n2, n2))
            for k in range(n2):
                X = np.zeros(n2); X[k] = 1; X = X.reshape(dh, dl); acc = np.zeros((dh, dl))
                for a in range(10):
                    for b in range(10):
                        g_ = fs.Ginv[a, b]
                        if g_ != 0.0:
                            Y = gh[b] @ X - X @ gl[b]; acc += g_ * (gh[a] @ Y - Y @ gl[a])
                Cs[:, k] = fs.cas_scale * acc.ravel()
            w, Q = np.linalg.eigh(0.5 * (Cs + Cs.T)); sel = np.abs(np.abs(w) - 4) < 1e-6
            assert sel.sum() == 5, (hi, lo, np.round(w, 3))
            P4 = Q[:, sel] @ Q[:, sel].T
            Bm = [[(A["S"][i].T @ B["KS"][j]).ravel() for j in range(len(B["S"]))] for i in range(len(A["S"]))]
            pr = [[P4 @ x for x in row] for row in Bm]
            i0, j0 = max(((i, j) for i in range(len(pr)) for j in range(len(pr[0]))), key=lambda t: np.linalg.norm(pr[t[0]][t[1]]))
            Cref = pr[i0][j0]; Cref = Cref / np.linalg.norm(Cref)
            L = np.array([[x @ Cref for x in row] for row in pr])
            resid = max(np.linalg.norm(x - (x @ Cref) * Cref) for row in pr for x in row)
            frac = max(np.linalg.norm(p) / max(np.linalg.norm(b), 1e-300) for rb, rp in zip(Bm, pr) for b, p in zip(rb, rp))
            return L, dict(resid=float(resid), max_vector_fraction=float(frac))

        def fidelity(v, u):
            return float((v @ u) ** 2 / ((v @ v) * (u @ u)))
        out = dict(I=I, nkeep=nkeep, cos_theta=float(np.cos(th)), V5=gcap["V"], desc={})
        for (hi, lo, Rv, name) in (("(0,1)", "(0,0)", -1, "phi->dphi"), ("(0,1)", "(0,0)", 1, "phi2->dphi2"),
                                   ("(0,2)", "(0,1)", -1, "dphi->ddphi"), ("(0,2)", "(0,1)", 1, "dphi2->(0,2)+")):
            Lm, info = lam_matrix(hi, lo, Rv); A, B = secs[(hi, Rv)], secs[(lo, Rv)]
            klo = 1 if (lo == "(0,0)" and Rv == 1) else 0                  # Phi^2 is the second (0,0)+ state
            src = B["U"][:, klo]; dv = Lm @ src
            rec = dict(info, F_to_lowest_rec=fidelity(dv, A["U"][:, 0]),
                       weights_on_H=(dv ** 2 / (dv @ dv)).tolist())
            srcH = np.eye(len(B["S"]))[:, klo]; dH = Lm @ srcH
            rec["H_weights_of_Lambda_H"] = (dH ** 2 / (dH @ dH)).tolist()
            if name == "dphi2->(0,2)+":
                dn = dv / np.linalg.norm(dv); Kb = A["U"] @ np.diag(A["ev"]) @ A["U"].T
                Qp = np.eye(len(dn)) - np.outer(dn, dn); Uq, sq, _ = np.linalg.svd(Qp); Cq = Uq[:, sq > 0.5]
                e2, W2 = np.linalg.eigh(Cq.T @ Kb @ Cq); t = Cq @ W2[:, 0]
                rec["T_proj"] = dict(D=float((e2[0] - vac) / gR), overlap2_H=(t ** 2).tolist())
                rec["T_unproj"] = dict(D=float((A["ev"][0] - vac) / gR), overlap2_H=(A["U"][:, 0] ** 2).tolist())
                # Hamiltonian side: the combination of the two lowest H (0,2)+ states orthogonal to Lambda |d Phi^2_H>
                dh2 = dH[:2] / np.linalg.norm(dH[:2]); tH = np.array([-dh2[1], dh2[0]])
                rec["T_H_primary"] = dict(mix=tH.tolist(), D=float((tH ** 2) @ A["EH"][:2] / gH), d_in_low2=float(dH[:2] @ dH[:2] / (dH @ dH)))
                rec["T_proj"]["vec"] = t.tolist(); rec["T_unproj"]["vec"] = A["U"][:, 0].tolist(); rec["d_rec"] = dn.tolist(); rec["d_H"] = (dH / np.linalg.norm(dH)).tolist()
                for k in (3, len(dH)):                      # H state of lowest energy orthogonal to d_H within the k lowest H states
                    dk = dH[:k] / np.linalg.norm(dH[:k]); Qk = np.eye(k) - np.outer(dk, dk); Uk, sk, _ = np.linalg.svd(Qk); Ck = Uk[:, sk > 0.5]
                    ek, Wk = np.linalg.eigh(Ck.T @ np.diag(A["EH"][:k]) @ Ck); tk = np.zeros(len(dH)); tk[:k] = Ck @ Wk[:, 0]
                    rec[f"T_H_primary_{k}"] = dict(D=float(ek[0] / gH), vec=tk.tolist(), F_with_T_rec=float((tk @ t) ** 2), d_in_lowk=float(dH[:k] @ dH[:k] / (dH @ dH)))
                    print(f"     T_H (lowest H energy orthogonal to Lambda|d Phi^2_H>, {k} lowest): D = {ek[0]/gH:.3f}, |<T_H|T_rec>|^2 = {(tk @ t) ** 2:.3f}, "
                          f"weights {np.round(tk[:5] ** 2, 3)}", flush=True)
                rec["H_levels"] = (A["EH"][:6] / gH).tolist(); rec["rec_levels"] = ((A["ev"][:6] - vac) / gR).tolist()
            out["desc"][name] = rec
            print(f"  {name}: Lambda residual {info['resid']:.1e}, max vector fraction {info['max_vector_fraction']:.3f}, "
                  f"F(Lambda rec -> lowest rec) = {rec['F_to_lowest_rec']:.4f}, H weights {np.round(rec['H_weights_of_Lambda_H'][:4], 3)}", flush=True)
            if "T_proj" in rec:
                print(f"     T_rec unprojected D = {rec['T_unproj']['D']:.3f}  overlaps {np.round(rec['T_unproj']['overlap2_H'][:5], 3)}", flush=True)
                print(f"     T_rec projected   D = {rec['T_proj']['D']:.3f}  overlaps {np.round(rec['T_proj']['overlap2_H'][:5], 3)}", flush=True)
                print(f"     H levels {np.round(rec['H_levels'], 3)}; T_H by primary condition D = {rec['T_H_primary']['D']:.3f}, mix {np.round(rec['T_H_primary']['mix'], 3)}", flush=True)
        json.dump(out, open(os.path.join(HERE, f"s4_desc_I{I}" + os.environ.get("S4_SUFFIX", "") + ".json"), "w"), indent=1)
        print(f"done ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s4_drec_fibre():
    """[s4_drec.py + the fibre irreps (2,0), (2,1), (4,0) of the one-body excitations; output s4_drec_I2_fibre.json]
Entanglement-reconstructed dilatation operator on the fuzzy S^4 (5d CFTs), exact diagonalization at I = 2.

Model: Qian's I = 2 model (arXiv:2609.00148 Eq. 3.5, conventions fixed in ../../s4/i2_final.txt):
V_(4,0) = 1, V_(2,1) = 0.011, V_(2,0) = 1.6, h_x = 5.454, two flavors, N_e = 10 in 10 orbitals.
h_x is fixed by the free-scalar condition (E_Phi - E_0)/(E_dPhi - E_Phi) = 3/2, as in App. D of the Letter
(Qian's own value is 5.366); the environment variable S4_HX overrides it.

Caps.  The stabilizer of the north pole is Spin(4) = Sp(2) x Sp(2), acting on the symplectic planes {z0, z2} and
{z1, z3} of C^4.  The LLL orbital z^a therefore lies on the X_5 level k = a0 + a2, and level k is the Spin(4) irrep
(k/2, (I-k)/2) with (k+1)(I-k+1) orbitals.  The only Spin(4)-invariant regions are unions of levels.  A cap larger
than half the orbitals has a rank-deficient density matrix, so at I = 2 the only usable cap is the top level
(3 orbitals, volume fraction 3/10).  D_rec is then Kbar / V_5(theta) with the edge term NOT cancelled.

Rotation average.  Kbar is Spin(5)-invariant, so in a basis of full multiplets {S_i} of irrep lam (one per copy i),
    <i|Kbar|j> = (1/d_lam) Tr(S_i^T K_A S_j),
provided the copies are aligned by the intertwiner Q_i solving S_i^T G_a S_i Q_i = Q_i S_1^T G_a S_1 for all ten
generators.  Multiplets are generated from the weight-(0,0) eigenstates of H with the generators (the H eigenstates
serve only as an irrep-resolved basis, as in the original 3d D_rec code).
usage: python3 -B s4_drec.py [nkeep]   -> s4_drec_I2.json

[research file: eb_drec/higher_d/s4_drec_fibre.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_drec_fibre.py')))
    S4 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "s4")
    sys.path.insert(0, S4); sys.path.insert(0, HERE)
    _model = globals()['model'](); FuzzyS4, build_H, UP, DN = _model.FuzzyS4, _model.build_H, _model.UP, _model.DN   # was: from model import FuzzyS4, build_H, UP, DN
    _run_i2 = globals()['run_i2'](); full_basis, spinflip = _run_i2.full_basis, _run_i2.spinflip   # was: from run_i2 import full_basis, spinflip
    _capgeom_d = globals()['capgeom_d'](); geo, th_of_frac = _capgeom_d.geo, _capgeom_d.th_of_frac   # was: from capgeom_d import geo, th_of_frac

    _P16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


    def popc(x):
        return _P16[x & 0xFFFF] + _P16[(x >> 16) & 0xFFFF] + _P16[(x >> 32) & 0xFFFF] + _P16[(x >> 48) & 0xFFFF]


    def one_body(M, states):
        """sum_{ij,t} M_ij c^dag_{i t} c_{j t} on the sorted fixed-N basis `states` (mode k = 2 i + t)."""
        n = len(states); idx = np.arange(n); R, C, Vv = [], [], []
        for i, j in np.argwhere(np.abs(M) > 1e-13):
            for t in (UP, DN):
                ka, kd = 2 * j + t, 2 * i + t
                has = ((states >> ka) & 1).astype(bool)
                if ka == kd:
                    R.append(idx[has]); C.append(idx[has]); Vv.append(np.full(int(has.sum()), M[i, j])); continue
                sel = has & (((states >> kd) & 1) == 0); st = states[sel]
                s1 = 1 - 2 * (popc(st & np.int64((1 << ka) - 1)) & 1)
                cur = st & ~np.int64(1 << ka)
                s2 = 1 - 2 * (popc(cur & np.int64((1 << kd) - 1)) & 1)
                new = cur | np.int64(1 << kd)
                R.append(np.searchsorted(states, new)); C.append(idx[sel]); Vv.append(M[i, j] * s1 * s2)
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(n, n))


    def invariant_span(W, G, tol=1e-6, dmax=400):
        S, _ = np.linalg.qr(W)
        while True:
            new = np.hstack([g @ S for g in G])
            for _ in range(2):
                new -= S @ (S.T @ new)
            U, sv, _ = np.linalg.svd(new, full_matrices=False)
            add = U[:, sv > tol]
            if add.shape[1] == 0:
                return S
            S, _ = np.linalg.qr(np.hstack([S, add]))
            assert S.shape[1] <= dmax


    def align(S, Sref, G):
        """Orthogonal Q with (S Q)^T G_a (S Q) = Sref^T G_a Sref for all a; returns S Q and the residual."""
        d = S.shape[1]; I_d = np.eye(d)
        if d == 1:                                             # singlets: nothing to align (overall sign is a convention)
            return S, dict(null_gap=1.0, null_sv=0.0, orth=0.0)
        gi = [S.T @ (g @ S) for g in G]; g1 = [Sref.T @ (g @ Sref) for g in G]
        A = np.vstack([np.kron(I_d, a) - np.kron(b.T, I_d) for a, b in zip(gi, g1)])   # vec(gi Q - Q g1), column-major
        lam, W = np.linalg.eigh(A.T @ A)                       # (LAPACK gesdd failed to converge on the 9000 x 900 case)
        sv = np.sqrt(np.clip(lam, 0, None))
        Q = W[:, 0].reshape(d, d, order="F"); Q *= np.sqrt(d / np.sum(Q * Q))
        orth = float(np.linalg.norm(Q.T @ Q - I_d))
        return S @ Q, dict(null_gap=float(sv[1] / max(sv[-1], 1e-300)), null_sv=float(sv[0] / sv[-1]), orth=orth)


    IRR = {0: ("(0,0)", 1), 4: ("(0,1)", 5), 10: ("(0,2)", 14), 18: ("(0,3)", 30),     # S^4 harmonics by so(5) C2
           6: ("(2,0)", 10), 12: ("(2,1)", 35), 16: ("(4,0)", 35)}                     # fibre (CP^1) harmonics
    FLOORS = (1e-14,)


    def main():
        I = 2; nkeep = int(sys.argv[1]) if len(sys.argv) > 1 else 400
        t0 = time.time()
        fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == I)); assert ncap == I + 1 and np.all(lev[:ncap] == I)
        # checks of the cap geometry: X_5 ~ diag(2k - I) lies in the vector (0,1) of End(LLL); the cap is Spin(4) invariant
        X5 = np.diag((2 * lev - I).astype(float))
        adc = np.zeros_like(X5)
        for A in range(10):
            for B in range(10):
                g = fs.Ginv[A, B]
                if g != 0.0:
                    inner = fs.reps[B] @ X5 - X5 @ fs.reps[B]
                    adc += g * (fs.reps[A] @ inner - inner @ fs.reps[A])
        adc *= fs.cas_scale
        Pc = np.diag((lev == I).astype(float))
        rk = np.linalg.matrix_rank(np.array([(R @ Pc - Pc @ R).ravel() for R in fs.reps]), tol=1e-9)
        chk = dict(X5_in_vector=float(np.linalg.norm(adc - 4 * X5) / np.linalg.norm(X5)), cap_commutant_dim=int(10 - rk))
        print(f"checks: |C_ad X5 - 4 X5|/|X5| = {chk['X5_in_vector']:.1e}, generators preserving the cap = {chk['cap_commutant_dim']} (expect 6)", flush=True)

        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)]); hx = float(os.environ.get("S4_HX", "5.454"))
        st0, ix0 = fs.basis()
        H0 = build_H(fs, V, hx, st0, ix0, inter_flavor=True)
        E, Vec = np.linalg.eigh(H0.toarray()); E, Vec = E[:nkeep], Vec[:, :nkeep]
        Rop = spinflip(fs, st0, ix0); rr = np.einsum("ij,ij->j", Vec, Rop @ Vec)
        print(f"H zero-weight sector dim {len(st0)}, kept {nkeep} states up to E-E0 = {E[-1]-E[0]:.3f} ({time.time()-t0:.0f}s)", flush=True)

        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        G = [one_body(R, stF) for R in fs.reps]
        print(f"full N_e basis {len(stF)}, generators built ({time.time()-t0:.0f}s)", flush=True)

        def embed(v):
            out = np.zeros(len(stF)); out[emb] = v; return out

        # clusters of degenerate zero-weight eigenstates -> Casimir, R, multiplet
        cl, k = [], 0
        while k < nkeep:
            k2 = k
            while k2 + 1 < nkeep and abs(E[k2 + 1] - E[k]) < 1e-7:
                k2 += 1
            cl.append(list(range(k, k2 + 1))); k = k2 + 1
        if len(cl[-1]) and cl[-1][-1] == nkeep - 1:
            cl = cl[:-1]                                       # last cluster may be truncated
        mult = []
        for c in cl:
            W = np.stack([embed(Vec[:, i]) for i in c], 1)
            c2 = fs.cas_scale * sum(fs.Ginv[A, B] * float(np.sum((G[A].T @ W[:, :1]) * (G[B] @ W[:, :1])))
                                    for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0)
            R = float(np.mean(rr[c])); key = int(round(c2))
            rec = dict(E=float(E[c[0]]), nzero=len(c), c2=float(c2), R=int(round(R)))
            if key in IRR:
                S = invariant_span(W, G); rec.update(irr=IRR[key][0], dim=S.shape[1]); rec["S"] = S
                assert S.shape[1] == IRR[key][1], (rec["E"], key, S.shape[1])
            else:
                rec.update(irr=f"C2={c2:.2f}", dim=None)
            mult.append(rec)
        E0 = mult[0]["E"]; assert mult[0]["irr"] == "(0,0)" and mult[0]["R"] == 1
        print(f"{len(mult)} multiplets; S^4-harmonic multiplets: " +
              ", ".join(f"{lab}: {sum(1 for m in mult if m['irr'] == lab)}" for lab, _ in IRR.values()) + f" ({time.time()-t0:.0f}s)", flush=True)

        # cap reduced density matrix of the ground state; cap modes are 0 .. 2*ncap-1 (lowest bits), so K_A x 1 has no sign
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        capF = (stF & mask).astype(int); restF = stF >> ncm
        _, ridx = np.unique(restF, return_inverse=True); nr = int(ridx.max()) + 1
        psi0 = embed(Vec[:, 0]); Psi = np.zeros((1 << ncm, nr)); Psi[capF, ridx] = psi0
        rho = Psi @ Psi.T; p, Ur = np.linalg.eigh(rho)
        print(f"cap: {ncap} orbitals, rho_A dim {1 << ncm}, Tr {np.trace(rho):.12f}, eigenvalues {p.min():.3e} .. {p.max():.3e}, "
              f"S_A = {-np.sum(p[p > 0] * np.log(p[p > 0])):.6f}", flush=True)
        # exact zero modes (a selection rule of this ground state) are clipped as in the 3d code (gs_scale.FLOOR);
        # the result is reported for several floors
        nker = int(np.sum(p < 1e-12))
        print(f"  {nker} eigenvalues below 1e-12 (exact zeros); clipped at the floor", flush=True)
        Kf = {fl: (Ur * (-np.log(np.clip(p, fl, None)))) @ Ur.T for fl in FLOORS}

        def applyK(K, v):
            Vm = np.zeros((1 << ncm, nr)); Vm[capF, ridx] = v; return (K @ Vm)[capF, ridx]

        th = th_of_frac(ncap / fs.d, 5); gcap = geo(th, 5)
        print(f"cap angle: volume fraction {ncap/fs.d:.3f}, cos theta {np.cos(th):.4f}, V_5 = {gcap['V']:.5f}", flush=True)

        # Rayleigh-Ritz of Kbar in each (irrep, R) sector
        pp = np.clip(p, 1e-300, None)
        out = dict(I=I, nkeep=nkeep, checks=chk, cos_theta=float(np.cos(th)), V5=gcap["V"], S_A=float(-np.sum(pp * np.log(pp))),
                   rho_min_nonzero=float(p[p >= 1e-12].min()), n_kernel=nker, floors={f"{fl:g}": {} for fl in FLOORS})
        for lab, d in IRR.values():
            for Rv in (1, -1):
                ms = [m for m in mult if m["irr"] == lab and m["R"] == Rv]
                if not ms:
                    continue
                Sref = ms[0]["S"]; al = []; diag = []
                for m in ms:
                    Sa, info = (Sref, dict(null_gap=1.0, null_sv=0.0, orth=0.0)) if m is ms[0] else align(m["S"], Sref, G)
                    al.append(Sa); diag.append(info)
                for fl in FLOORS:
                    KS = [np.stack([applyK(Kf[fl], S[:, mu]) for mu in range(d)], 1) for S in al]
                    Kb = np.array([[np.trace(al[i].T @ KS[j]) / d for j in range(len(ms))] for i in range(len(ms))])
                    asym = float(np.max(np.abs(Kb - Kb.T))); Kb = 0.5 * (Kb + Kb.T)
                    ev, U = np.linalg.eigh(Kb / gcap["V"])
                    out["floors"][f"{fl:g}"][f"{lab}{'+' if Rv > 0 else '-'}"] = dict(
                        E_H=[m["E"] - E0 for m in ms], D_rec_raw=ev.tolist(),
                        overlap2=(U ** 2).tolist(), Kbar_asym=asym, align=diag)
                print(f"  {lab} R={Rv:+d}: {len(ms)} copies, Kbar asym {asym:.1e}, worst align null_sv {max(x['null_sv'] for x in diag):.1e}", flush=True)
        for secs in out["floors"].values():
            vac = secs["(0,0)+"]["D_rec_raw"][0]
            for s in secs.values():
                s["D_rec"] = [x - vac for x in s["D_rec_raw"]]
        out["cp3"] = [dict(E=m["E"] - E0, c2=m["c2"], R=m["R"], nzero=m["nzero"]) for m in mult if m["dim"] is None][:40]
        json.dump(out, open(os.path.join(HERE, f"s4_drec_I{I}_fibre" + os.environ.get("S4_SUFFIX", "") + ".json"), "w"), indent=1)
        print(f"done ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s4_kernel_diag():
    """Where are the zero eigenvalues of the I = 2 top-level cap density matrix?  Labels each rho_A eigenvector by the cap
particle number n, the cap so(5) Cartan weight, the cap flavour-X parity and the cap SU(2)_L spin, and prints the
weight that the low-lying H eigenstates (weight-(0,0) sector) put on the kernel.

[research file: eb_drec/higher_d/s4_kernel_diag.py]
    """
    import os, sys, numpy as np, scipy.sparse.linalg as spla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_kernel_diag.py'))); sys.path.insert(0, HERE)
    _s4_drec = globals()['s4_drec'](); FuzzyS4, build_H, full_basis, one_body, popc, UP, DN = _s4_drec.FuzzyS4, _s4_drec.build_H, _s4_drec.full_basis, _s4_drec.one_body, _s4_drec.popc, _s4_drec.UP, _s4_drec.DN   # was: from s4_drec import FuzzyS4, build_H, full_basis, one_body, popc, UP, DN

    def main():
        I = 2; fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        ncap = I + 1; ncm = 2 * ncap
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)])
        st0, ix0 = fs.basis(); H0 = build_H(fs, V, 5.366, st0, ix0)
        E, Vec = spla.eigsh(H0, k=60, which="SA", tol=1e-13); o = np.argsort(E); E, Vec = E[o], Vec[:, o]
        mask = (1 << ncm) - 1
        cap0 = (st0 & mask).astype(int); rest0 = st0 >> ncm; _, ridx = np.unique(rest0, return_inverse=True)
        Psi = np.zeros((1 << ncm, ridx.max() + 1)); Psi[cap0, ridx] = Vec[:, 0]
        rho = Psi @ Psi.T; p, U = np.linalg.eigh(rho)
        cs = np.arange(1 << ncm)
        n_c = popc(cs.astype(np.int64))
        wl = np.repeat(fs.w[:ncap], 2, axis=0)
        w_c = np.array([wl[[k for k in range(ncm) if (c >> k) & 1]].sum(0) if c else np.zeros(2, int) for c in cs])
        ker = p < 1e-12
        print(f"rho_A: {len(p)} eigenvalues, {ker.sum()} below 1e-12; smallest nonzero {p[~ker].min():.3e}")
        for k in np.nonzero(ker)[0]:
            v = U[:, k]; sup = np.nonzero(np.abs(v) > 1e-8)[0]
            print(f"  kernel vec: cap n = {sorted(set(n_c[sup].tolist()))}, cap weight = {sorted(set(map(tuple, w_c[sup].tolist())))}")
        # weight of low-lying states on the kernel (as K_A (x) 1 sees them)
        Pk = U[:, ker] @ U[:, ker].T
        for j in range(12):
            Pj = np.zeros_like(Psi); Pj[cap0, ridx] = Vec[:, j]
            print(f"  state {j}: E-E0 {E[j]-E[0]:8.4f}  weight on kernel {np.sum((Pk @ Pj) * Pj):.3e}")
        print("orbital weights of the cap:", fs.w[:ncap].tolist())

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def s4_charge_test():
    """Is the I=2 ground state an SU(d) orbital singlet (charge sector frozen)?  Tests N^0(E_ij)|0> for all i != j,
the ground-state charge-density structure factor, and the same for the lowest excited states.

[research file: eb_drec/higher_d/s4_charge_test.py]
    """
    import os, sys, numpy as np, scipy.sparse.linalg as spla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_charge_test.py'))); sys.path.insert(0, HERE)
    _s4_ope = globals()['s4_ope'](); FuzzyS4, build_H, full_basis, one_body, FL = _s4_ope.FuzzyS4, _s4_ope.build_H, _s4_ope.full_basis, _s4_ope.one_body, _s4_ope.FL   # was: from s4_ope import FuzzyS4, build_H, full_basis, one_body, FL

    def main():
        I = 2; fs = FuzzyS4(I)
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)])
        st0, ix0 = fs.basis(); st0 = np.asarray(st0, dtype=np.int64)
        H0 = build_H(fs, V, 5.366, st0, ix0, inter_flavor=True)
        E, Vec = spla.eigsh(H0, k=12, which="SA", tol=1e-13); o = np.argsort(E); E, Vec = E[o], Vec[:, o]
        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        d = fs.d
        for k in range(6):
            v = np.zeros(len(stF)); v[emb] = Vec[:, k]
            tot = 0.0; mx = 0.0
            for i in range(d):
                for j in range(d):
                    if i == j: continue
                    M = np.zeros((d, d)); M[i, j] = 1.0
                    n2 = float(np.linalg.norm(one_body(M, FL["0"], stF) @ v) ** 2); tot += n2; mx = max(mx, n2)
            # double occupancy per orbital
            dbl = np.mean([np.sum(Vec[:, k] ** 2 * (((st0 >> (2 * a)) & 3) == 3)) for a in range(d)])
            print(f"state {k}: E-E0 {E[k]-E[0]:8.4f}  sum_ij |N0(E_ij) v|^2 = {tot:.3e} (max {mx:.3e}),  <double occupancy per orbital> = {dbl:.4f}")
        # a generic check that the operator is not identically zero on a random state
        r = np.random.default_rng(0).standard_normal(len(stF)); r /= np.linalg.norm(r)
        M = np.zeros((d, d)); M[0, 1] = 1.0
        print("random state: |N0(E_01) r|^2 =", float(np.linalg.norm(one_body(M, FL["0"], stF) @ r) ** 2))
        # per irrep of End(LLL): sum_mu |N^a(X_mu)|0>|^2 for the total density a = 0 and the flavour densities
        from scipy.linalg import null_space
        basis = [np.eye(d)[:, [i]] @ np.eye(d)[[j], :] for i in range(d) for j in range(d)]
        Cad = np.zeros((d * d, d * d))
        for k, Em in enumerate(basis):
            out = np.zeros((d, d))
            for A in range(10):
                for B in range(10):
                    g = fs.Ginv[A, B]
                    if g != 0.0:
                        inner = fs.reps[B] @ Em - Em @ fs.reps[B]; out += g * (fs.reps[A] @ inner - inner @ fs.reps[A])
            Cad[:, k] = fs.cas_scale * out.ravel()
        v0 = np.zeros(len(stF)); v0[emb] = Vec[:, 0]
        for c2, lab in ((0, "(0,0)"), (4, "(0,1)"), (6, "(2,0) adjoint"), (10, "(0,2)"), (12, "(2,1)"), (16, "(4,0)")):
            Q = null_space(Cad - c2 * np.eye(d * d), rcond=1e-9)
            row = []
            for a in ("0", "x", "z"):
                row.append(sum(float(np.linalg.norm(one_body(Q[:, m].reshape(d, d), FL[a], stF) @ v0) ** 2) for m in range(Q.shape[1])))
            print(f"{lab:14s} dim {Q.shape[1]:3d}:  sum_mu |N^0 X|0>|^2 = {row[0]:.3e}   N^x: {row[1]:.3e}   N^z: {row[2]:.3e}")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def s4_yl():
    """5d Yang-Lee on the fuzzy S^4 (I = 2): entanglement-reconstructed states from the ground state alone, against H.

Model: the S4Model Yang-Lee line (s4/s4flow.py; V_(4,0) = 1, V_(2,1) = 0.061, V_(2,0) = 1.862), h_x = 8.913, plus
i h_z sum Psi^+ sigma^z Psi.  H is complex symmetric: right ground state R with R^T R = 1, bilinear form u^T v.
Cap: the top X_5 level (3 orbitals), the only usable cap at I = 2 (as s4_drec.py), so the edge term is NOT cancelled.
  rho_A = Tr_B R R^T (transition matrix); K_A = Q L(Lambda) Q^-1 with the letter's PT-consistent L (eq. ptlog,
  nu_min = 1e-10; yl_drec._pt_f).  For SO(5) singlets the rotation average is trivial: <i|Kbar|j> = <i|K_A|j>.
Trial space: the ground-state basis of s4_ope.py built on R (|0>, n^a_00|0>, n^a_00 n^b_00|0>, harmonic pairs),
  singlets only, c-orthonormalised (Takagi; yl_drec.c_orthonormal).  No H excited state enters.
D_rec = K_A / V_5; states are eigenvectors of the bilinear Rayleigh-Ritz problem, ordered by Re.
OPE (2505.06369 eq. 5.24 form): C_phiphiphi = (<phi|M|phi> - <0|M|0>)/<0|M|phi>, M = n^z_00 or n^x_00, c-normalised.
usage: python -B s4_yl.py hz1,hz2,...   -> s4_yl_I2.json

[research file: eb_drec/higher_d/s4_yl.py]
    """
    import os, sys, json, time
    os.environ.setdefault("YL_TAIL", "1e-10")
    import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/s4_yl.py'))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    _s4_ope = globals()['s4_ope'](); one_body, harmonics, FL = _s4_ope.one_body, _s4_ope.harmonics, _s4_ope.FL   # was: from s4_ope import one_body, harmonics, FL
    _s4_drec = globals()['s4_drec'](); FuzzyS4, build_H, full_basis, geo, th_of_frac = _s4_drec.FuzzyS4, _s4_drec.build_H, _s4_drec.full_basis, _s4_drec.geo, _s4_drec.th_of_frac   # was: from s4_drec import FuzzyS4, build_H, full_basis, geo, th_of_frac
    Y = fuzzy.model('yang_lee').yl_drec()   # was: import yl_drec as Y

    HX, V21, V20 = 8.913, 0.061, 1.862
    GATE = (1.179, -67.96206458257355)        # S4Model E0 at (h_x, h_z) = (8.913, 1.179), s4/yl_conv.json 'literal'
    if os.environ.get("S4YL_GATE"):                 # 'hz:E0' for another model (e.g. intra_model.py)
        GATE = tuple(map(float, os.environ["S4YL_GATE"].split(":")))


    def cnorm(v):
        return v / np.sqrt(v @ v)


    def fid(a, b):
        return float(abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))


    def main():
        hzs = [float(x) for x in sys.argv[1].split(",")]; t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:5.0f}s] {m}", flush=True)
        fs = FuzzyS4(2)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == 2))
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], V21), (chs[(6, -1)], V20)])
        st0, ix0 = fs.basis(); st0 = np.asarray(st0, dtype=np.int64)
        Hr = build_H(fs, V, HX, st0, ix0, inter_flavor=True).astype(complex)
        ops = {a: one_body(np.eye(fs.d), FL[a], st0) for a in ("x", "z")}
        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        Emb = sp.csr_matrix((np.ones(len(st0)), (emb, np.arange(len(st0)))), shape=(len(stF), len(st0)))
        G = [one_body(R, FL["0"], stF) for R in fs.reps]; GE = [g @ Emb for g in G]
        C0 = sum(fs.Ginv[A, B] * (Emb.T @ (G[A] @ GE[B])) for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0) * fs.cas_scale
        n00 = {a: one_body(np.eye(fs.d) / np.sqrt(fs.d), FL[a], stF) for a in FL}
        Hm = harmonics(fs)
        HP = {lab: [(one_body(X.T, FL["0"], stF), X) for X in Hm[lab]] for lab in ("(0,1)", "(0,2)")}
        Vcap = geo(th_of_frac(ncap / fs.d, 5), 5)["V"]
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        cap0 = (st0 & mask).astype(int); _, ridx = np.unique(st0 >> ncm, return_inverse=True); nr = int(ridx.max()) + 1
        log(f"weight-(0,0) sector {len(st0)}, full basis {len(stF)}, cap {ncap} orbitals, V_5 = {Vcap:.5f}")
        path = os.path.join(HERE, "s4_yl_I2" + os.environ.get("S4_SUFFIX", "") + ".json"); res = json.load(open(path)) if os.path.exists(path) else {}

        for hz in hzs:
            H = (Hr + 1j * hz * ops["z"]).tocsr()
            E, Vv = sla.eigs(H, k=60, which="SR", tol=1e-12, ncv=200); o = np.argsort(E.real); E, Vv = E[o], Vv[:, o]
            c2 = np.real(np.einsum("ij,ij->j", Vv.conj(), C0 @ Vv)) / np.real(np.einsum("ij,ij->j", Vv.conj(), Vv))
            hs = [i for i in range(len(E)) if abs(c2[i]) < 1e-6][:5]
            if abs(hz - GATE[0]) < 1e-9:
                log(f"gate: E0 = {E[0].real:.10f} vs S4Model {GATE[1]:.10f} (diff {abs(E[0].real-GATE[1]):.1e})")
            R = cnorm(Vv[:, hs[0]]); Hst = [cnorm(Vv[:, i]) for i in hs]; gH = [(E[i] - E[hs[0]]) for i in hs[1:]]
            log(f"hz={hz}: E0 = {E[hs[0]]:.6f}, |R|^2 = {np.vdot(R, R).real:.2f}, singlet gaps " +
                ", ".join(f"{g.real:.4f}{g.imag:+.1e}i" for g in gH))
            # transition matrix of the cap and its modular operator
            Psi = np.zeros((1 << ncm, nr), complex); Psi[cap0, ridx] = R; rho = Psi @ Psi.T
            w, Q = np.linalg.eig(rho); Qi = np.linalg.inv(Q)
            stats = dict(tr=[float(np.trace(rho).real), float(np.trace(rho).imag)], n_complex=int(np.sum(np.abs(w.imag) >= 1e-6 * np.abs(w))),
                         n_negative=int(np.sum((np.abs(w.imag) < 1e-6 * np.abs(w)) & (w.real < 0))),
                         n_tail=int(np.sum(np.abs(w) < 1e-10)), top=[[float(x.real), float(x.imag)] for x in w[np.argsort(-np.abs(w))][:4]],
                         cond_Q=float(np.linalg.cond(Q)))
            log(f"  rho_A: tr {stats['tr'][0]:.6f}{stats['tr'][1]:+.1e}i, {stats['n_complex']} complex, {stats['n_negative']} negative real, "
                f"{stats['n_tail']} below 1e-10, cond(Q) {stats['cond_Q']:.1e}, top {stats['top'][:2]}")
            # ground-state trial space on R
            psiF = Emb @ R; gsv = [R]
            for a in ("x", "y", "z"):
                gsv.append(Emb.T @ (n00[a] @ psiF))
            for a in FL:
                for b in FL:
                    if not (a == "0" and b == "0"):
                        gsv.append(Emb.T @ (n00[a] @ (n00[b] @ psiF)))
            for lab, lst in HP.items():
                acc = {(a, b): np.zeros(len(stF), complex) for a in FL for b in FL}
                for _, X in lst:
                    Nb = {b: one_body(X, FL[b], stF) @ psiF for b in FL}
                    for a in FL:
                        Na = one_body(X.T, FL[a], stF)
                        for b in FL:
                            acc[(a, b)] += Na @ Nb[b]
                gsv += [Emb.T @ v for v in acc.values()]
            gsv = np.array(gsv).T
            nrm = np.real(np.einsum("ij,ij->j", gsv.conj(), gsv))
            cg = np.real(np.einsum("ij,ij->j", gsv.conj(), C0 @ gsv)) / np.maximum(nrm, 1e-300)
            gsv = gsv[:, (np.abs(cg) < 1e-6) & (nrm > 1e-18)]
            Qh, _ = np.linalg.qr(gsv)
            cap = [float(np.vdot(Qh.conj().T @ v, Qh.conj().T @ v).real / np.vdot(v, v).real) for v in Hst]   # Hermitian weight
            row = dict(hz=hz, E_H=[[float(e.real), float(e.imag)] for e in E[hs]], R_norm2=float(np.vdot(R, R).real), rho=stats,
                       basis_raw=int(gsv.shape[1]), capture=cap, variants={})
            H_ope = {a: complex((Hst[1] @ (M @ Hst[1]) - Hst[0] @ (M @ Hst[0])) / (Hst[0] @ (M @ Hst[1]))) for a, M in ops.items()}
            row["H"] = dict(gap_ratios=[float((gH[k] / gH[0]).real) for k in range(1, len(gH))],
                            C={a: [abs(c), float(np.angle(c, deg=True))] for a, c in H_ope.items()})
            for tail in (1e-8, 1e-10, 1e-12):
                Y.TAIL = tail; K = (Q * Y._pt_f(w, "pt")) @ Qi; K = 0.5 * (K + K.T)

                def applyK(v):
                    Vm = np.zeros((1 << ncm, nr), complex); Vm[cap0, ridx] = v; return (K @ Vm)[cap0, ridx]
                for cut in (1e-6, 1e-4):
                    for vac in ("rec", "in"):
                        B = gsv if vac == "rec" else gsv - np.outer(R, R @ gsv)
                        B = B[:, np.linalg.norm(B, axis=0) > 1e-9 * np.linalg.norm(gsv, axis=0)]
                        W, ndrop = Y.c_orthonormal(B, cut)
                        KW = np.stack([applyK(W[:, k]) for k in range(W.shape[1])], 1)
                        Dm = W.T @ KW / Vcap; Gc = W.T @ W
                        ev, X = np.linalg.eig(np.linalg.solve(Gc, Dm)); oo = np.argsort(ev.real); ev, X = ev[oo], X[:, oo]
                        allx = [W @ X[:, k] for k in range(len(ev))]
                        diag = [dict(ev=[float(ev[k].real), float(ev[k].imag)],
                                     q=float(abs(allx[k] @ allx[k]) / np.vdot(allx[k], allx[k]).real),   # 1 = c-normalisable, 0 = isotropic
                                     F_R=fid(R, allx[k]), F_H=[fid(h, allx[k]) for h in Hst]) for k in range(len(ev))]
                        if os.environ.get("S4YL_DIAG") and tail == 1e-10 and vac == "rec":
                            log(f"    cut {cut:g}: " + " | ".join(f"{d['ev'][0]:.3f}{d['ev'][1]:+.1e}i q={d['q']:.3f} F_R={d['F_R']:.3f} "
                                                            f"F_H={max(d['F_H']):.3f}@{int(np.argmax(d['F_H']))}" for d in diag[:7]))
                        sts = [cnorm(x) for x in allx[:5]]
                        if vac == "in":
                            e0 = complex(R @ applyK(R)) / Vcap; ev = np.concatenate([[e0], ev]); sts = [R] + sts[:4]
                        v0, vp = sts[0], sts[1]
                        C = {a: complex((vp @ (M @ vp) - v0 @ (M @ v0)) / (v0 @ (M @ vp))) for a, M in ops.items()}
                        g = ev[1:5] - ev[0]
                        row["variants"][f"tail{tail:g}_cut{cut:g}_vac{vac}"] = dict(
                            basis=int(W.shape[1]), dropped=ndrop, Dphi_raw=[float(g[0].real), float(g[0].imag)],
                            gap_ratios=[float((g[k] / g[0]).real) for k in range(1, len(g))], max_im=float(np.max(np.abs(g.imag))),
                            F=[fid(Hst[k], sts[k]) for k in range(min(len(Hst), len(sts)))],
                            Fc=[float(abs(Hst[k] @ sts[k]) ** 2) for k in range(min(len(Hst), len(sts)))],   # bilinear, c-normalised
                            diag=diag[:6],
                            C={a: [abs(c), float(np.angle(c, deg=True))] for a, c in C.items()})
            res[f"{hz:.4f}"] = row
            json.dump(res, open(path, "w"), indent=1)
            r = row["variants"]["tail1e-10_cut0.0001_vacrec"]; ri = row["variants"]["tail1e-10_cut0.0001_vacin"]
            log(f"  basis {r['basis']} (raw {row['basis_raw']}), capture {[round(c, 4) for c in cap[:4]]}")
            log(f"  H:     gap ratios {np.round(row['H']['gap_ratios'], 4)}, |C| z {row['H']['C']['z'][0]:.4f} x {row['H']['C']['x'][0]:.4f}")
            log(f"  D_rec: Dphi_raw {r['Dphi_raw'][0]:.4f}, gap ratios {np.round(r['gap_ratios'], 4)}, max Im {r['max_im']:.1e}, "
                f"F {np.round(r['F'], 4)}, |C| z {r['C']['z'][0]:.4f} x {r['C']['x'][0]:.4f}; input vac |C| z {ri['C']['z'][0]:.4f} x {ri['C']['x'][0]:.4f}")
        log("done")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def intra_model():
    """Switch the I = 2 fuzzy-S^4 pipeline (s4_drec.py, s4_ope_full.py, s4_desc.py, s4_drec_fibre.py) to the Hamiltonian
Qian actually ran (s4/QIAN_RECONSTRUCTED_2026-12-08.md): an INTRA-flavor quartic, with the antisymmetric channels'
sign flipped relative to our projector convention (his literal Eq. (2.4) pair order).  Symmetric channels drop out
(same-flavor pairs cannot be orbital-symmetric).  Nothing in the scripts is edited: model.build_H and
FuzzyS4.interaction_tensor are patched before the script is run.
usage: S4_HX=<h> S4_SUFFIX=_intra... python -B intra_model.py <script.py> [args]       (or: scan h1,h2,...)

Package change: the target script runs as a section of this file instead of through runpy.

[research file: eb_drec/higher_d/intra_model.py]
    """
    import os, sys, runpy
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/intra_model.py')))
    S4 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "s4")
    sys.path.insert(0, S4); sys.path.insert(0, HERE)
    model = globals()['model']()   # was: import model

    _build, _itensor = model.build_H, model.FuzzyS4.interaction_tensor


    def build_H(fs, V, hx, states, index, inter_flavor=True):
        return _build(fs, V, hx, states, index, inter_flavor=False)


    def interaction_tensor(self, couplings):
        return _itensor(self, [(ch, -v if ch["parity"] < 0 else v) for ch, v in couplings])


    model.build_H, model.FuzzyS4.interaction_tensor = build_H, interaction_tensor


    def scan(hs):
        """Free-scalar criterion (E_phi - E0)/(E_dphi - E_phi) and Phi^2/Phi, Phi^3/Phi, T/Phi along h."""
        sys.path.insert(0, S4)
        _s4flow = globals()['s4flow'](); S4Model = _s4flow.S4Model   # was: from s4flow import S4Model
        _run_i2 = globals()['run_i2'](); spinflip = _run_i2.spinflip   # was: from run_i2 import spinflip
        F = globals()['qian_fit']()   # was: import qian_fit as F
        m = S4Model(v20=1.6, v21=0.011, verbose=False)                 # built through the patched functions
        R = spinflip(m.fs, m.st, m.ix); Hc = {(6, -1): 0 * m.H0, (12, -1): 0 * m.H0}
        for h in hs:
            lev = F.levels(m, Hc, R, 0.0, 0.0, h, k=60); phi = lev[(0, (-1, 1))][0]; dphi = lev[(4, (-1, 1))][0]
            print(f"h {h:7.4f}: criterion {phi / (dphi - phi):.4f}  phi2/phi {lev[(0, (1, 1))][0] / phi:.4f}  "
                  f"phi3/phi {lev[(0, (-1, 1))][1] / phi:.4f}  ddphi/phi {lev[(10, (-1, 1))][0] / phi:.4f}  "
                  f"first (10,+,+)/phi {lev[(10, (1, 1))][0] / phi:.4f}", flush=True)

    def main():
        if sys.argv[1] == "scan":
            scan([float(x) for x in sys.argv[2].split(",")])
        else:
            target = os.path.join(HERE, sys.argv[1]); sys.argv = [target] + sys.argv[2:]
            globals()[os.path.basename(target)[:-3]]().cli(sys.argv)   # was: runpy.run_path(target, run_name="__main__")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def compare_intra():
    """Side-by-side: the letter's I = 2 model (inter-flavor, h* = 5.454) against the Hamiltonian Qian actually ran
(intra-flavor, h* = 5.654), both at the free-scalar point (E_Phi - E0)/(E_dPhi - E_Phi) = 3/2, same pipeline.
usage: python3 compare_intra.py   -> prints tables, writes compare_intra.json

[research file: eb_drec/higher_d/compare_intra.py]
    """
    import json, os
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/compare_intra.py')))
    MODELS = [("inter (letter)", "_hx5.454"), ("Qian intra", "_intra_hx5.654")]
    FL = "1e-14"
    ld = lambda f: json.load(open(os.path.join(HERE, f))) if os.path.exists(os.path.join(HERE, f)) else None

    def main():
        out = {}

        print("1. Letter Table II quantities (free | H | D_rec | D_rec with input |0>)")
        for name, suf in MODELS:
            o, s = ld(f"s4_ope_I2_base_three{suf}.json"), ld(f"s4_drec_I2{suf}.json")
            if o is None or s is None:
                print(f"   {name}: missing"); continue
            S = s["floors"][FL]; EH = lambda k, i: S[k]["E_H"][i]
            Hr = {"phi2/phi": EH("(0,0)+", 1) / EH("(0,0)-", 0), "phi3/phi": EH("(0,0)-", 1) / EH("(0,0)-", 0)}
            rec, vac = o["D_rec[gs basis]"], o["  vac=|0> [gs basis]"]
            rows = [("|f_PPP2|", "f_ppp2", 1.414), ("|f_P P2 P3|", "f_pp2p3[z]", 1.732), ("D_P2/D_P", "phi2/phi", 2.0), ("D_P3/D_P", "phi3/phi", 3.0)]
            out[name] = {"table2": {}}
            print(f"   {name}")
            for lab, key, fr in rows:
                h = abs(o["H"][key]) if key in o["H"] else Hr[key]
                r, v = abs(rec[key]), abs(vac[key])
                out[name]["table2"][lab] = dict(free=fr, H=h, rec=r, vac=v)
                print(f"      {lab:12s} {fr:6.3f} | {h:6.3f} | {r:6.3f} | {v:6.3f}")
            print(f"      fidelities (0, Phi, Phi2, Phi3) rec: " + " ".join(f"{rec['F'][k]:.3f}" for k in ("v0", "vp", "vp2", "vp3")))

        print("\n2. Spectrum in units of E_dPhi - E_Phi (H | D_rec | F), free in brackets")
        FREE = [("(0,0)-", 0, "Phi", 1.5), ("(0,0)-", 1, "Phi^3", 4.5), ("(0,0)+", 1, "Phi^2", 3.0), ("(0,1)+", 0, "d Phi^2", 4.0),
                ("(0,2)-", 0, "dd Phi", 3.5), ("(0,2)+", 0, "T / dd Phi^2", 5.0), ("(0,2)+", 1, "dd Phi^2 / T", 5.0),
                ("(2,0)-", 0, "fibre (2,0)", float("nan")), ("(2,1)-", 0, "fibre (2,1)", float("nan")), ("(4,0)-", 0, "fibre (4,0)", float("nan"))]
        for name, suf in MODELS:
            s = ld(f"s4_drec_I2_fibre{suf}.json") or ld(f"s4_drec_I2{suf}.json")
            if s is None:
                print(f"   {name}: missing"); continue
            S = s["floors"][FL]
            aH = 1 / (S["(0,1)-"]["E_H"][0] - S["(0,0)-"]["E_H"][0]); aR = 1 / (S["(0,1)-"]["D_rec"][0] - S["(0,0)-"]["D_rec"][0])
            print(f"   {name}  (absolute D_rec gap dPhi - Phi = {1 / aR:.3f})")
            out[name]["spectrum"] = {}
            for sec, k, lab, fr in FREE:
                if sec not in S or k >= len(S[sec]["E_H"]):
                    continue
                ov = np.array(S[sec]["overlap2"]); F = float(np.max(ov[:, k])) if ov.size else float("nan")
                h, r = aH * S[sec]["E_H"][k], aR * S[sec]["D_rec"][k]
                out[name]["spectrum"][lab] = dict(free=fr, H=h, rec=r, F=F)
                print(f"      {lab:14s} [{fr:4.1f}]  {h:6.3f} | {r:6.3f} | {F:5.3f}")

        print("\n3. Descendant generator (cap vector part): fidelity with the lowest reconstructed descendant")
        for name, suf in MODELS:
            d = ld(f"s4_desc_I2{suf}.json")
            if d is None:
                print(f"   {name}: missing"); continue
            out[name]["desc"] = {k: v["F_to_lowest_rec"] for k, v in d["desc"].items() if "F_to_lowest_rec" in v}
            print(f"   {name}: " + "  ".join(f"{k} {v:.4f}" for k, v in out[name]["desc"].items()))
        json.dump(out, open(os.path.join(HERE, "compare_intra.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def compare_yl_intra():
    """Side-by-side: s4_yl.py on our inter-flavor Yang-Lee model (s4_yl_I2.json) and on Qian's intra-flavor model
(s4_yl_I2_intra.json, run through intra_model.py).  Default variant: tail 1e-10, cutoff 1e-4, reconstructed vacuum;
cutoff 1e-6 and input vacuum shown as systematics.  usage: python -B compare_yl_intra.py

[research file: eb_drec/higher_d/compare_yl_intra.py]
    """
    import os, json
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/compare_yl_intra.py')))
    V0, V6, VIN = "tail1e-10_cut0.0001_vacrec", "tail1e-10_cut1e-06_vacrec", "tail1e-10_cut0.0001_vacin"

    def main():
        out = {}
        for name, f in (("ours (inter)", "s4_yl_I2.json"), ("Qian (intra)", "s4_yl_I2_intra.json")):
            p = os.path.join(HERE, f)
            if not os.path.exists(p):
                continue
            res = json.load(open(p)); out[name] = {}
            print(f"\n== {name}: {f}")
            print(f"{'h_z':>7s} {'|R|^2':>6s} {'dim':>4s} {'capture 0,phi,box':>22s} | {'gap ratio H / D_rec (cut 1e-6)':>32s} | "
                  f"{'|C| z: H / D_rec / in-vac':>26s} | {'|C| x: H / D_rec / in-vac':>26s} | F(0,phi,box)")
            for k in sorted(res, key=float):
                r = res[k]; a, b, c = r["variants"][V0], r["variants"][V6], r["variants"][VIN]
                gH = r["H"]["gap_ratios"][0]; gD = a["gap_ratios"][0]; gD6 = b["gap_ratios"][0]
                row = dict(R2=r["R_norm2"], dim=a["basis"], capture=r["capture"][:3], gap_H=gH, gap_D=gD, gap_D_cut6=gD6,
                           Cz=[r["H"]["C"]["z"][0], a["C"]["z"][0], c["C"]["z"][0]], Cx=[r["H"]["C"]["x"][0], a["C"]["x"][0], c["C"]["x"][0]],
                           F=a["F"][:3])
                out[name][k] = row
                print(f"{float(k):7.4f} {row['R2']:6.2f} {row['dim']:4d} {', '.join(f'{x:.4f}' for x in row['capture']):>22s} | "
                      f"{gH:8.3f} / {gD:6.3f} ({gD / gH - 1:+.1%}) [{gD6:6.3f}] | "
                      f"{row['Cz'][0]:6.3f} / {row['Cz'][1]:6.3f} ({row['Cz'][1] / row['Cz'][0] - 1:+.0%}) / {row['Cz'][2]:5.3f} | "
                      f"{row['Cx'][0]:6.3f} / {row['Cx'][1]:6.3f} ({row['Cx'][1] / row['Cx'][0] - 1:+.0%}) / {row['Cx'][2]:5.3f} | "
                      f"{', '.join(f'{x:.3f}' for x in row['F'])}")
        json.dump(out, open(os.path.join(HERE, "compare_yl_intra.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def verify_intra():
    """Is the 12-08 rerun really Qian's model?  Checks of intra_model.py, the wrapper the rerun used, plus the Yang-Lee
map of Qian's model in our own criteria (needed for s4_yl.py on his model).

A  Two-body channel content.  Two same-flavor fermions (intra) and one up + one down (inter, the letter's model) at
   h = 0: the eigenvalues of H on two particles are the pseudopotentials, each with the dimension of its channel.
B  Many-body (4,0) inertness: the intra-flavor H built from the (4,0) channel alone must vanish identically.
C  Table 3 through the rerun's own code path: S4Model built AFTER the patch, with the couplings the scripts pass
   (1, 0.011, 1.6), at Qian's h_x = 5.366, against every level of his Table 3 (units of Delta_phi = 1.38237).
D  The stored output of the rerun: s4_drec_I2_intra_hx5.654.json E_H against the same model at h_x = 5.654, and the
   letter's free-scalar criterion (E_phi - E_0)/(E_dphi - E_phi) = 3/2 there.
E  Table 4 through the same path: S4Model() (Yang-Lee couplings 1, 0.061, 1.862), (h_x, h_z) = (8.913, 1.179).
F  Yang-Lee map of Qian's model at h_x = 8.913 (yl_norm.point: Dphi = phi/u, gamma_2 = (box phi - phi)/u with
   u = dphi - phi): his point, the merging field h_ep, and gamma_2 = 2.
usage: python -B verify_intra.py   -> verify_intra.json

[research file: eb_drec/higher_d/verify_intra.py]
    """
    import os, sys, json, time
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/verify_intra.py')))
    IM = globals()['intra_model']()   # was: import intra_model as IM
    model = globals()['model']()   # was: import model
    _model = globals()['model'](); FuzzyS4, UP, DN = _model.FuzzyS4, _model.UP, _model.DN   # was: from model import FuzzyS4, UP, DN

    def main():
        t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:5.0f}s] {m}", flush=True)
        out = {}


        def clusters(ev, tol=1e-8):
            ev = np.sort(ev); res = []
            for e in ev:
                if res and abs(e - res[-1][0]) < tol:
                    res[-1][1] += 1
                else:
                    res.append([float(e), 1])
            return res


        # ---- A: two-body channel content ------------------------------------------------------------------------
        fs = FuzzyS4(2); chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        Vq = IM._itensor(fs, [(chs[(16, 1)], 1.0), (chs[(6, -1)], -1.6), (chs[(12, -1)], -0.011)])     # Qian, our projector sign
        Vl = IM._itensor(fs, [(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)])       # letter
        d = fs.d
        two = {}
        for name, V, inter, pairs in (
                ("intra up-up", Vq, False, [(2 * a + UP, 2 * b + UP) for a in range(d) for b in range(a + 1, d)]),
                ("intra dn-dn", Vq, False, [(2 * a + DN, 2 * b + DN) for a in range(d) for b in range(a + 1, d)]),
                ("inter up-dn (letter V)", Vl, True, [(2 * a + UP, 2 * b + DN) for a in range(d) for b in range(d)]),
                ("intra up-up (letter V, wrapper flips)", fs.interaction_tensor(
                    [(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)]), False,
                 [(2 * a + UP, 2 * b + UP) for a in range(d) for b in range(a + 1, d)])):
            st = np.array(sorted((1 << k1) | (1 << k2) for k1, k2 in pairs), dtype=np.int64); ix = {int(s): i for i, s in enumerate(st)}
            H = IM._build(fs, V, 0.0, st, ix, inter_flavor=inter).toarray()
            two[name] = clusters(np.linalg.eigvalsh(H)); log(f"A {name}: dim {len(st)}, eigenvalue (multiplicity) " +
                                                             ", ".join(f"{e:+.4f} ({n})" for e, n in two[name]))
        out["A_two_body"] = two

        # ---- B: (4,0) alone in the intra-flavor model -------------------------------------------------------------
        st0, ix0 = fs.basis(); st0 = np.asarray(st0, dtype=np.int64)
        H16 = IM._build(fs, IM._itensor(fs, [(chs[(16, 1)], 1.0)]), 0.0, st0, ix0, inter_flavor=False)
        H16i = IM._build(fs, IM._itensor(fs, [(chs[(16, 1)], 1.0)]), 0.0, st0, ix0, inter_flavor=True)
        out["B"] = dict(intra_max=float(abs(H16).max()) if H16.nnz else 0.0, inter_max=float(abs(H16i).max()))
        log(f"B (4,0)-only H on the {len(st0)}-dim sector: intra max |H| = {out['B']['intra_max']:.1e}, inter {out['B']['inter_max']:.3f}")

        # ---- C, D: free-scalar couplings through the patched S4Model ----------------------------------------------
        _s4flow = globals()['s4flow'](); S4Model = _s4flow.S4Model   # was: from s4flow import S4Model
        _run_i2 = globals()['run_i2'](); spinflip = _run_i2.spinflip   # was: from run_i2 import spinflip
        _qian_sign_test = globals()['qian_sign_test'](); T3 = _qian_sign_test.T3   # was: from qian_sign_test import T3
        F = globals()['qian_fit']()   # was: import qian_fit as F
        m = S4Model(v20=1.6, v21=0.011, verbose=False); R = spinflip(m.fs, m.st, m.ix)
        Hd = IM._build(m.fs, Vq, 0.0, m.st, m.ix, inter_flavor=False)  # qian_intra_test.py's recipe
        out["C_H0_vs_direct"] = float(abs(m.H0 - Hd).max())
        log(f"C patched S4Model built; max |H0 - direct intra H0| = {out['C_H0_vs_direct']:.1e}; |[C2,H0]| = {abs(m.C2 @ m.H0 - m.H0 @ m.C2).max():.1e}")
        Hc = {(6, -1): 0 * m.H0, (12, -1): 0 * m.H0}
        lev = F.levels(m, Hc, R, 0.0, 0.0, 5.366, k=140); rows = F.match(lev, T3)
        dev = [(c, r, p, op, q, o, o / q - 1) for c, r, p, op, q, o in rows]
        fin = [x for x in dev if np.isfinite(x[5])]
        out["C_table3"] = dict(rows=[list(map(lambda v: v if isinstance(v, str) else float(v), x)) for x in dev],
                               max_rel_P1=float(max(abs(x[6]) for x in fin if x[2] == 1)), n_P1=sum(1 for x in fin if x[2] == 1),
                               max_rel_all=float(max(abs(x[6]) for x in fin)), n_all=len(fin))
        for c, r, p, op, q, o, e in dev:
            log(f"   ({c:2d},{r:+d},{p:+d}) {op:>12s}  Qian {q * 1.38237:8.5f}  ours {o * 1.38237:8.5f}  rel {e:+.1e}")
        log(f"C Table 3: {out['C_table3']['n_P1']} P=+1 levels, max rel dev {out['C_table3']['max_rel_P1']:.1e}; "
            f"all {out['C_table3']['n_all']}: {out['C_table3']['max_rel_all']:.1e}")
        lev = F.levels(m, Hc, R, 0.0, 0.0, 5.654, k=60)
        phi, dphi = lev[(0, (-1, 1))][0], lev[(4, (-1, 1))][0]
        st = json.load(open(os.path.join(HERE, "s4_drec_I2_intra_hx5.654.json")))["floors"]["1e-12"]
        cmp = {}
        for key, sec in (("(0,0)-", (0, (-1, 1))), ("(0,0)+", (0, (1, 1))), ("(0,1)-", (4, (-1, 1))), ("(0,2)+", (10, (1, 1)))):
            stored = st[key]["E_H"]; ours = lev.get(sec, [])
            if key == "(0,0)+":
                ours = [0.0] + list(ours)
            n = min(len(stored), len(ours), 4); cmp[key] = float(np.max(np.abs(np.array(stored[:n]) - np.array(ours[:n]))))
        out["D"] = dict(criterion=float(phi / (dphi - phi)), stored_vs_direct=cmp)
        log(f"D at h_x = 5.654: criterion {out['D']['criterion']:.5f} (target 1.5); stored E_H vs this model, max diff per sector {cmp}")

        # ---- E, F: Yang-Lee couplings -----------------------------------------------------------------------------
        del m, Hd, H16, H16i
        m = S4Model(verbose=False)                                       # (1, 0.061, 1.862), patched -> Qian's YL model
        Vy = IM._itensor(m.fs, [(chs[(6, -1)], -1.862), (chs[(12, -1)], -0.061)])
        out["E_H0_vs_direct"] = float(abs(m.H0 - IM._build(m.fs, Vy, 0.0, m.st, m.ix, inter_flavor=False)).max())
        Q4 = [(0, 1.33359, 1), (4, 2.43188, 1), (0, 3.16456, 1), (10, 3.23705, 1), (12, 3.49828, 1), (16, 3.93324, 1), (6, 4.10512, 1),
              (4, 4.26763, 1), (6, 4.8687, 1), (10, 5.0, 1), (12, 5.27738, -1), (10, 5.36974, 1), (0, 5.42345, 1), (12, 5.46286, -1),
              (16, 5.56652, 1), (12, 5.60029, 1), (4, 5.6999, 1), (0, 5.88527, 1)]
        E, c2, p = m.spectrum(8.913, 1.179, k=80); E0 = complex(E[0]); E = E - E[0]
        lv = {}
        for e, c, pp in zip(E, c2, p):
            L = lv.setdefault((int(round(c.real)), int(round(np.sign(pp.real)))), [])
            if not L or abs(L[-1] - e) > 1e-6:
                L.append(e)
        ph = lv[(0, 1)][1].real; seen = {(0, 1): 1}; rows4 = []
        for c, dq, pp in Q4:
            k = seen.get((c, pp), 0); seen[(c, pp)] = k + 1; L = lv.get((c, pp), [])
            o = (L[k].real / ph * 1.33359) if k < len(L) else np.nan
            rows4.append([c, pp, dq, float(o), float(o / dq - 1)])
        out["E_table4"] = dict(rows=rows4, max_rel=float(np.nanmax([abs(r[4]) for r in rows4])), E0=[E0.real, E0.imag],
                               T_check=float(lv[(10, 1)][1].real / ph * 1.33359))
        log(f"E YL model: max |H0 - direct| = {out['E_H0_vs_direct']:.1e}; E0(8.913, 1.179) = {E0.real:.10f}{E0.imag:+.1e}i")
        for c, pp, dq, o, e in rows4:
            log(f"   ({c:2d},{pp:+d})  Qian {dq:7.4f}  ours {o:7.4f}  rel {e:+.1e}")
        log(f"E Table 4: {len(rows4)} levels, max rel dev {out['E_table4']['max_rel']:.1e}; second (10,+) = {out['E_table4']['T_check']:.4f} (5)")

        _yl_norm = globals()['yl_norm'](); point, merged, bisect = _yl_norm.point, _yl_norm.merged, _yl_norm.bisect   # was: from yl_norm import point, merged, bisect
        jf = lambda r: {k: (v if not isinstance(v, (list, tuple)) else [float(np.real(x)) for x in v]) if not isinstance(v, dict) else v
                        for k, v in r.items()}
        hx = 8.913; F_ = {}
        for z in (0.0, 1.179):
            F_[f"{z:.4f}"] = jf(point(m, hx, z)); r = F_[f"{z:.4f}"]
            log(f"F h_z = {z}: Dphi {r['Dphi']:.4f}, gamma_2 {r['gamma2']:.4f}, s3/u {r['s3']:.4f}, max|Im| {r['maxim']:.1e}, "
                f"T=5 (2nd (10,+) state): Dphi {r['T_state']['Dphi']:.4f}")
        hep = bisect(lambda z: merged(m, hx, z), 0.0, 8.0); log(f"F merging field h_ep = {hep:.4f}")
        g2 = lambda z: point(m, hx, z)["gamma2"] - 2
        s_lo = np.sign(g2(0.0)); z2 = None
        if s_lo * g2(0.999 * hep) < 0:
            z2 = bisect(lambda z: np.sign(g2(z)) != s_lo, 0.0, 0.999 * hep)
            F_["gamma2=2"] = jf(point(m, hx, z2)); r = F_["gamma2=2"]
            log(f"F gamma_2 = 2 at h_z = {z2:.4f}: Dphi {r['Dphi']:.4f}, s3/u {r['s3']:.4f}, max|Im| {r['maxim']:.1e}")
        F_["near_ep"] = jf(point(m, hx, 0.92 * hep)); r = F_["near_ep"]
        log(f"F 0.92 h_ep = {0.92 * hep:.4f}: Dphi {r['Dphi']:.4f}, gamma_2 {r['gamma2']:.4f}, max|Im| {r['maxim']:.1e}")
        out["F_yl_map"] = dict(hx=hx, h_ep=hep, hz_gamma2=z2, rows=F_)
        json.dump(out, open(os.path.join(HERE, "verify_intra.json"), "w"), indent=1, default=float)
        log("done")

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def control_3d_singlecap():
    """3d control for the I = 2 fuzzy-S^4 run: D_rec from a SINGLE cap (edge term not cancelled) on the fuzzy S^2.
Compares single-cap Kbar_l / V(theta_l) with the two-cap (V, dA) and three-cap G3 schemes, against H at the same N.
Calibration d sigma - sigma = 1 in every column; the absolute gap is printed too.
usage: python3 -B control_3d_singlecap.py N [N ...]  -> control_3d_singlecap.json

[research file: eb_drec/higher_d/control_3d_singlecap.py]
    """
    import os, sys, json, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/control_3d_singlecap.py'))); ROOT = os.path.dirname(HERE)
    sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(ROOT))
    O = bootstrap.ope_gs()   # was: import ope_gs as O
    _capgeom_d = globals()['capgeom_d'](); geo = _capgeom_d.geo   # was: from capgeom_d import geo


    def levels(L, z2, P, ev, pvac):
        def low(l, z, k=0):
            ii = [i for i in np.argsort(ev) if L[i] == l and z2[i] == z]
            return ev[ii[k]] if len(ii) > k else np.nan
        e0 = low(0, 1, 0)
        raw = {"sigma": low(0, -1), "d sigma": low(1, -1), "eps": low(0, 1, 1), "d eps": low(1, 1),
               "T": low(2, 1), "dd sigma": low(2, -1), "sigma'": low(0, -1, 1)}
        raw = {k: v - e0 for k, v in raw.items()}
        g = raw["d sigma"] - raw["sigma"]
        return {k: v / g for k, v in raw.items()}, g


    def main():
        out = {}
        for N in map(int, sys.argv[1:]):
            B = O.build(N, "xz", 30, lambda m: None); B["N"] = N; h = N // 2
            sp = B["sp"]; LH, ZH, PH, EH = sp.ell, sp.z2, sp.parity * B["pvac"], sp.energies
            res = {"H": levels(LH, ZH, PH, EH, B["pvac"])[0]}
            for l in range(1, h + 1):
                th = np.arccos(1 - 2 * l / N); D = B["kb"][l] / geo(th, 3)["V"]
                ev = np.zeros(B["n"])
                for key in set(zip(B["L"].tolist(), B["z2"].tolist(), B["P"].tolist())):
                    ii = np.nonzero((B["L"] == key[0]) & (B["z2"] == key[1]) & (B["P"] == key[2]))[0]
                    ev[ii] = np.linalg.eigvalsh(D[np.ix_(ii, ii)])
                lv, g = levels(B["L"], B["z2"], B["P"], ev, B["pvac"]); lv["abs_gap"] = g; res[f"cap{l} (frac {l/N:.2f})"] = lv
            for nm, cc, cd in (("2cap V,dA (h-1,h)", (h - 1, h), ("V", "dA")), ("G3", (h - 2, h - 1, h), ("V", "dA", "G"))):
                ev, _ = O.rec_states(B, cc, cd); lv, g = levels(B["L"], B["z2"], B["P"], ev, B["pvac"]); lv["abs_gap"] = g; res[nm] = lv
            out[N] = res
            keys = ["sigma", "eps", "T", "d eps", "dd sigma", "sigma'", "abs_gap"]
            print(f"\nN={N} (calibration d sigma - sigma = 1)\n{'':22s}" + "".join(f"{k:>9s}" for k in keys))
            for nm, lv in res.items():
                print(f"{nm:22s}" + "".join(f"{lv.get(k, np.nan):9.3f}" for k in keys), flush=True)
        json.dump(out, open(os.path.join(HERE, "control_3d_singlecap.json"), "w"), indent=1, default=float)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def rs_cap():
    """Real-space caps in the lowest Landau level (fuzzy S^2 and fuzzy S^4), exact diagonalization.

A polar cap A = {x : angle to the pole < theta} is invariant under the stabilizer of the pole, so the restrictions
of the LLL orbitals to A stay orthogonal, with weights w_k = int_A |phi_k|^2 (Lee-Naskar 2611.10815, app:s4locality:
an S^4 orbital on latitude level k has the density Beta(k+2, I-k+2) in t = (1 + x_5)/2; on S^2 orbital m has
Beta(s+m+1, s-m+1) in u = (1 + cos theta)/2).  Each fermion mode splits,
    c_k^dag = sqrt(w_k) a_k^dag + sqrt(1 - w_k) b_k^dag,
which is an isometry V from the LLL Fock space into F(a) (x) F(b).  rho_A = Tr_b V|0><0|V^dag, K_A = -log rho_A
(eigenvalues below FLOOR clipped, as gs_scale.cap_K_blocks), and the matrix elements <i|V^dag (K_A (x) 1) V|j>.
With w_k in {0, 1} this is the orbital cut, which gives the check against gs_scale.gram_K.

Signs.  c^dag_S = prod_{i ascending} c^dag_{occ_i}; choosing a on the positions r of S and reordering to
a^dag_T b^dag_U costs (-1)^(sum_{i in r} i - |r|(|r|-1)/2), which depends only on the position pattern r.
Blocks.  K_A conserves the A particle number and the A charges (S^2: sum of orbital indices; S^4: the two Spin(4)
Cartan weights), so rho_A is block diagonal in groups of masks with equal (n, q); a pair (T, U) of a state with total
charge Q lies in block (group(T), group(U)) with group(U) = (ne - n_T, Q - q_T).

[research file: eb_drec/higher_d/rs_cap.py]
    """
    import numpy as np

    FLOOR = 1e-14
    KFL = -np.log(FLOOR)


    def _popcount(x):
        x = x.astype(np.int64)
        c = np.zeros(x.shape, dtype=np.int64)
        for b in range(0, 64, 16):
            c += _P16[(x >> b) & 0xFFFF]
        return c


    _P16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


    class RSCap:
        """Group tables for all 2^nmode masks: gid (group id), rank (index in its group), gsize; group keys (n, q...)."""

        def __init__(self, charges):
            q = np.asarray(charges, dtype=np.int64)
            if q.ndim == 1:
                q = q[:, None]
            self.nmode, self.nq = q.shape
            masks = np.arange(1 << self.nmode, dtype=np.int64)
            cols = [_popcount(masks)]
            for c in range(self.nq):
                s = np.zeros(len(masks), dtype=np.int64)
                for k in range(self.nmode):
                    if q[k, c]:
                        s += q[k, c] * ((masks >> k) & 1)
                cols.append(s)
            self.off = [int(-cc.min()) for cc in cols]; self.base = [int(cc.max() - cc.min() + 1) for cc in cols]
            key = np.zeros(len(masks), dtype=np.int64)
            for cc, o, b in zip(cols, self.off, self.base):
                key = key * b + (cc + o)
            uk, gid, cnt = np.unique(key, return_inverse=True, return_counts=True)
            order = np.argsort(gid, kind="stable"); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            rank = np.empty(len(masks), dtype=np.int64); rank[order] = np.arange(len(masks)) - start[gid[order]]
            self.gid, self.rank, self.gsize, self.ukey = gid.astype(np.int64), rank, cnt, uk
            self.q = q
            self.charge_of = {int(k): i for i, k in enumerate(uk)}

        def key(self, vals):
            k = 0
            for v, o, b in zip(vals, self.off, self.base):
                if not (0 <= v + o < b):
                    return None
                k = k * b + (v + o)
            return k

        def group(self, vals):
            k = self.key(vals)
            return None if k is None else self.charge_of.get(k)

        def gvals(self, g):
            """(n, q...) of group g."""
            k = int(self.ukey[g]); out = []
            for o, b in zip(self.off[::-1], self.base[::-1]):
                out.append(k % b - o); k //= b
            return tuple(out[::-1])

        def pairs(self, states, ne, w):
            """All (T, U) pieces of the basis states: arrays gT, rowT, colU, j, coef (coef != 0 only)."""
            states = np.asarray(states, dtype=np.int64); dim = len(states)
            sw, sw1 = np.sqrt(np.clip(w, 0, 1)), np.sqrt(np.clip(1 - np.asarray(w), 0, 1))
            occ = np.zeros((dim, ne), dtype=np.int64); cnt = np.zeros(dim, dtype=np.int64)
            for k in range(self.nmode):
                b = ((states >> k) & 1).astype(bool)
                occ[b, cnt[b]] = k; cnt += b
            assert np.all(cnt == ne)
            bit = np.int64(1) << occ
            A1, A0 = sw[occ], sw1[occ]
            out = {k: [] for k in ("g", "row", "col", "j", "coef")}
            jj = np.arange(dim, dtype=np.int64)
            for r in range(1 << ne):
                sel = np.array([(r >> i) & 1 for i in range(ne)], dtype=bool)
                sgn = -1.0 if (int(np.sum(np.nonzero(sel)[0])) - int(sel.sum()) * (int(sel.sum()) - 1) // 2) & 1 else 1.0
                coef = sgn * np.prod(np.where(sel[None, :], A1, A0), axis=1)
                nz = coef != 0.0
                if not np.any(nz):
                    continue
                T = bit[nz][:, sel].sum(1) if sel.any() else np.zeros(int(nz.sum()), dtype=np.int64)
                U = states[nz] ^ T
                out["g"].append(self.gid[T]); out["row"].append(self.rank[T]); out["col"].append(self.rank[U])
                out["j"].append(jj[nz]); out["coef"].append(coef[nz])
            res = {k: np.concatenate(v) for k, v in out.items()}
            o = np.argsort(res["g"], kind="stable")
            return {k: v[o] for k, v in res.items()}

        def _blocks(self, P):
            g = P["g"]; ug, st = np.unique(g, return_index=True); en = np.append(st[1:], len(g))
            return [(int(a), int(b), int(c)) for a, b, c in zip(ug, st, en)]

        def gs_K(self, P, psi, Qtot, ne):
            """K_A blocks from the ground state psi (pairs P of its sector, total charge Qtot): {g: (U, kappa - KFL)}."""
            Kd = {}; wall = []
            for g, a, b in self._blocks(P):
                vals = self.gvals(g); gB = self.group((ne - vals[0],) + tuple(Q - v for Q, v in zip(Qtot, vals[1:])))
                dA, dB = int(self.gsize[g]), int(self.gsize[gB])
                M = np.zeros((dA, dB)); M[P["row"][a:b], P["col"][a:b]] = P["coef"][a:b] * psi[P["j"][a:b]]
                if dA <= dB:
                    ev, U = np.linalg.eigh(M @ M.T)
                else:
                    ev, Vr = np.linalg.eigh(M.T @ M); keep = ev > 1e-300
                    ev, U = ev[keep], (M @ Vr[:, keep]) / np.sqrt(ev[keep])[None, :]
                wall.append(ev)
                keep = ev > FLOOR
                if np.any(keep):
                    Kd[g] = (U[:, keep], -np.log(ev[keep]) - KFL)
            allw = np.concatenate(wall); tr = allw.sum()
            assert abs(tr - 1) < 1e-8, tr
            pw = allw[allw > 1e-300]
            return Kd, float(-(pw * np.log(pw)).sum())

        def gram(self, P, V, Kd, Qtot, ne):
            """<V_a|K_A|V_b> for the columns of V (basis of the sector of P, total charge Qtot)."""
            n = V.shape[1]; G = KFL * (V.T @ V)
            for g, a, b in self._blocks(P):
                if g not in Kd:
                    continue
                U, dk = Kd[g]
                vals = self.gvals(g); gB = self.group((ne - vals[0],) + tuple(Q - v for Q, v in zip(Qtot, vals[1:])))
                dA, dB = int(self.gsize[g]), int(self.gsize[gB])
                Vb = np.zeros((dA, dB, n)); Vb[P["row"][a:b], P["col"][a:b]] = P["coef"][a:b, None] * V[P["j"][a:b]]
                W = np.tensordot(U, Vb, axes=([0], [0]))                 # (r, dB, n)
                G += np.einsum("kcn,k,kcm->nm", W, dk, W, optimize=True)
            return 0.5 * (G + G.T)

        def norm_check(self, P, V, Qtot, ne):
            """sum over blocks of <V_a|V_b> after splitting (must equal V^T V: the split is an isometry)."""
            n = V.shape[1]; G = np.zeros((n, n))
            for g, a, b in self._blocks(P):
                vals = self.gvals(g); gB = self.group((ne - vals[0],) + tuple(Q - v for Q, v in zip(Qtot, vals[1:])))
                Vb = np.zeros((int(self.gsize[g]), int(self.gsize[gB]), n)); Vb[P["row"][a:b], P["col"][a:b]] = P["coef"][a:b, None] * V[P["j"][a:b]]
                G += np.tensordot(Vb, Vb, axes=([0, 1], [0, 1]))
            return float(np.max(np.abs(G - V.T @ V)))


    def s2_weights(N, th):
        """orbital a = 0..N-1 (m = a - s, a = N-1 at the north pole): w_a = P(u > (1 + cos th)/2), u ~ Beta(a+1, N-a)."""
        from scipy.special import betainc
        u0 = (1 + np.cos(th)) / 2
        return np.array([betainc(N - a, a + 1, 1 - u0) for a in range(N)])


    def s4_level_weights(I, th):
        """level k = 0..I (k = I at the north pole): w_k = P(t > (1 + cos th)/2), t ~ Beta(k+2, I-k+2)."""
        from scipy.special import betainc
        t0 = (1 + np.cos(th)) / 2
        return np.array([betainc(I - k + 2, k + 2, 1 - t0) for k in range(I + 1)])
    return namespace(locals(), globals())


@section
def rs_3d():
    """3d test of real-space caps (rs_cap.py) against orbital caps on the Ising fuzzy sphere, same basis and schemes.

For each N: the ground-state basis of ope_gs.build (sector M = 0, raised by J+ and lowered by J- to M = +-1, +-2),
rotation-averaged real-space caps at the angles of the orbital caps (cos theta_l = 1 - 2 l / N), and the D_rec
spectra of single caps, the two-cap (V, dA) scheme and the three-cap C3 / G3 schemes, in units of d sigma - sigma.
Check: with orbital weights (w in {0, 1}) rs_cap reproduces gs_scale.gram_K in the M = 0 sector.
usage: python -B rs_3d.py N [N ...]  -> rs_3d.json

[research file: eb_drec/higher_d/rs_3d.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/rs_3d.py'))); ROOT = os.path.dirname(HERE)
    sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(ROOT))
    O = bootstrap.ope_gs()   # was: import ope_gs as O
    G = bootstrap.gs_scale()   # was: import gs_scale as G
    _fs_opsfast = fuzzy; build_jplus_fast = _fs_opsfast.build_jplus_fast   # was: from fs.opsfast import build_jplus_fast
    _capgeom_d = globals()['capgeom_d'](); geo = _capgeom_d.geo   # was: from capgeom_d import geo
    _rs_cap = globals()['rs_cap'](); RSCap, s2_weights = _rs_cap.RSCap, _rs_cap.s2_weights   # was: from rs_cap import RSCap, s2_weights
    _control_3d_singlecap = globals()['control_3d_singlecap'](); levels = _control_3d_singlecap.levels   # was: from control_3d_singlecap import levels


    def sectors(B, N):
        """{m: (states, V_m, ix)} for m = 0, +-1, +-2: columns ix of the M = 0 basis with L >= |m|, unit norm."""
        L = B["L"]; secs = B["secs"]; out = {0: (secs[0].states, B["V"], np.arange(B["n"]))}
        for sgn in (1, -1):
            Vm, ix = B["V"], np.arange(B["n"])
            for m in (1, 2):
                keep = np.nonzero(L[ix] >= m)[0]; Ls = L[ix[keep]]
                if sgn > 0:
                    J = build_jplus_fast(secs[m - 1], secs[m])
                else:
                    J = build_jplus_fast(secs[-m], secs[-m + 1]).T
                Vm = (J @ Vm[:, keep]) / np.sqrt(Ls * (Ls + 1) - (m - 1) * m)[None, :]; ix = ix[keep]
                out[sgn * m] = (secs[sgn * m].states, np.asarray(Vm), ix)
        return out


    def main():
        out = {}
        for N in map(int, sys.argv[1:]):
            t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
            B = O.build(N, "xz", 30, lambda m: None); B["N"] = N; h = N // 2; n = B["n"]
            L = B["L"]; M0 = N * (N - 1) // 2
            S = sectors(B, N)
            rs = RSCap(np.repeat(np.arange(N), 2))          # mode 2a + t has charge a
            log(f"N={N}: basis {n}, sector dims " + ", ".join(f"{m}:{len(S[m][0])}" for m in sorted(S)))
            psi0 = B["psi0"]
            # --- check: orbital weights reproduce gs_scale in M = 0
            wo = np.array([1.0 if a >= N - h else 0.0 for a in range(N)])
            P0 = rs.pairs(S[0][0], N, np.repeat(wo, 2)); Kd, _ = rs.gs_K(P0, psi0, (M0,), N)
            Gr = rs.gram(P0, S[0][1], Kd, (M0,), N)
            bidx = G.block_index(S[0][0], N, h, G.a_keys(h)); Go = G.gram_K(S[0][1], bidx, B["Kb"][h], None)
            log(f"  check orbital cap {h}: max|G_rs - G_orb| = {np.max(np.abs(Gr - Go)):.2e} (scale {np.max(np.abs(Go)):.1f})")
            mode = os.environ.get("RS_MODE", "rs")
            caps = list(range(1, h + 1)) if mode == "rs" else [h - 2, h - 1.5, h - 1, h - 0.5, h]
            ths = {l: np.arccos(1 - 2 * l / N) for l in caps}
            kb_rs, SA = {}, {}
            for l in caps:
                # "frac": whole top orbitals plus a fraction of the next one (orbital cut, continuous size)
                w = s2_weights(N, ths[l]) if mode == "rs" else np.clip(l - (N - 1 - np.arange(N)), 0, 1)
                tot = np.zeros((n, n))
                P0 = rs.pairs(S[0][0], N, np.repeat(w, 2)); Kd, SA[l] = rs.gs_K(P0, psi0, (M0,), N)
                for m, (st, Vm, ix) in S.items():
                    Pm = P0 if m == 0 else rs.pairs(st, N, np.repeat(w, 2))
                    tot[np.ix_(ix, ix)] += rs.gram(Pm, Vm, Kd, (M0 + m,), N)
                kb_rs[l] = 0.5 * (lambda t: t + t.T)(tot * (L[:, None] == L[None, :]) / (2 * L[:, None] + 1))
                log(f"  real-space cap l={l}: cos {np.cos(ths[l]):+.3f}, sum w/N = {w.sum()/N:.4f} (area {(1-np.cos(ths[l]))/2:.4f}), "
                    f"S_A = {SA[l]:.4f}, Kd blocks {len(Kd)}")
            res = {"H": levels(B["sp"].ell, B["sp"].z2, B["sp"].parity * B["pvac"], B["sp"].energies, B["pvac"])[0]}

            def spec(D):
                ev = np.zeros(n)
                for key in set(zip(L.tolist(), B["z2"].tolist(), B["P"].tolist())):
                    ii = np.nonzero((L == key[0]) & (B["z2"] == key[1]) & (B["P"] == key[2]))[0]
                    ev[ii] = np.linalg.eigvalsh(D[np.ix_(ii, ii)])
                lv, g = levels(L, B["z2"], B["P"], ev, B["pvac"]); lv["abs_gap"] = g; return lv
            schemes = [(f"cap{l}", (l,), ("V",)) for l in caps] + [("2cap V,dA", (h - 1, h), ("V", "dA")),
                                                                   ("C3", (h - 2, h - 1, h), ("V", "dA", "C")),
                                                                   ("G3", (h - 2, h - 1, h), ("V", "dA", "G"))]
            if mode == "frac":
                schemes += [("2cap h-.5,h", (h - 0.5, h), ("V", "dA")), ("2cap h-1,h-.5", (h - 1, h - 0.5), ("V", "dA")),
                            ("C3 h-1,h-.5,h", (h - 1, h - 0.5, h), ("V", "dA", "C")), ("G3 h-1,h-.5,h", (h - 1, h - 0.5, h), ("V", "dA", "G"))]
            for tag, kb in (("orb", B["kb"]), (mode, kb_rs)):
                for nm, cc, cd in schemes:
                    if not all(l in kb for l in cc):
                        continue
                    Gm = np.array([[geo(ths[l], 3)[k] for l in cc] for k in cd]); r = np.zeros(len(cd)); r[0] = 1
                    wts = np.linalg.solve(Gm, r); res[f"{tag} {nm}"] = spec(sum(wi * kb[l] for wi, l in zip(wts, cc)))
                    res[f"{tag} {nm}"]["weights"] = wts.tolist()
            out[N] = dict(levels=res, S_A=SA)
            keys = ["sigma", "eps", "T", "d eps", "dd sigma", "sigma'", "abs_gap"]
            print(f"\nN={N} (calibration d sigma - sigma = 1)\n{'':16s}" + "".join(f"{k:>9s}" for k in keys))
            for nm, lv in res.items():
                print(f"{nm:16s}" + "".join(f"{lv.get(k, np.nan):9.3f}" for k in keys), flush=True)
        json.dump(out, open(os.path.join(HERE, f"rs_3d_{mode}_N{'_'.join(sys.argv[1:])}.json"), "w"), indent=1, default=float)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def chain():
    """Conformally coupled free scalar on R x S^{d-1}, discretized along the polar angle only.

Why. The 5d reconstruction misses Delta_Phi at I = 3 (higher_d/i3/diag_2026-12-08/REPORT.md), and one size cannot
tell a slowly dying cut term from one that never dies. A free field gives exact modular Hamiltonians at any
resolution, so the same estimators can be followed to large R/a. 5d is above the upper critical dimension, so the
Gaussian point is the right universality class for the fuzzy-S^4 free-scalar point.

Model. Unit S^{d-1}, polar angle theta from the x_d axis, conformal mass m^2 = ((d-2)/2)^2, so the single-particle
energies are omega_l = l + (d-2)/2. The field is expanded in harmonics Y_j of the S^{d-2} at fixed theta (Spin(d-1)
channel j, centrifugal term j(j+d-3)/sin^2 theta, multiplicity mult(j)). Each channel is a chain of n cells,
theta_i = (i - 1/2) pi/n, with x_i = sqrt(h s_i) phi(theta_i), s = sin^{d-2}, h = pi/n:
    H_j = 1/2 sum_i y_i^2 + 1/2 x^T V_j x.
Channel j contains one mode of each Spin(d) multiplet l = j, j+1, ... (radial index r = l - j). Caps around the x_d
axis are Spin(d-1)-invariant, so their modular Hamiltonians split channel by channel: K_A = sum_j K_A^(j). This is
exact for the lattice theory, not an approximation.

Modular Hamiltonian of a region A (indices) in the ground state: with X = <x x>_A, P = <y y>_A, Y = X^1/2 P X^1/2 =
U diag(nu^2) U^T, eps = log((2 nu + 1)/(2 nu - 1)),
    K_A = 1/2 (x^T M x + y^T N y) + const,  M = X^-1/2 U nu^1/2 eps nu^1/2 U^T X^-1/2,  N = X^1/2 U nu^-1/2 eps nu^-1/2 U^T X^1/2.
Floor: nu is raised to 1/2 + delta (delta plays the role of p_min: a single mode's Schmidt weights fall as e^-eps,
and nu - 1/2 ~ e^-eps). delta = None keeps float64 values (modes with nu - 1/2 below roundoff are then noise).

In the normal modes of H_j (V = W w^2 W^T, x = W w^-1/2 q, y = W w^1/2 p), a quadratic form 1/2 (x^T M x + y^T N y)
becomes 1/2 (q^T alpha q + p^T beta p) with alpha = w^-1/2 W^T M W w^-1/2, beta = w^1/2 W^T N W w^1/2. Its
number-conserving part is a^dag A a with A = (alpha + beta)/2; its pair part is (alpha - beta)/4 (a a + a^dag a^dag).

[research file: eb_drec/higher_d/free_scalar/chain.py]
    """
    import numpy as np

    try:
        import mpmath as mp
    except ImportError:  # only needed for the high-precision check
        mp = None


    def mult(d, j):
        """Dimension of the Spin(d-1) irrep j (harmonics on S^{d-2})."""
        if d == 3:
            return 1 if j == 0 else 2
        if d == 5:
            return (j + 1) ** 2
        raise ValueError(d)


    def dim_l(d, l):
        return sum(mult(d, j) for j in range(l + 1))


    def potential(d, j, n, m2=None):
        """V_j for the n-cell chain; m2 defaults to the conformal value ((d-2)/2)^2."""
        m2 = ((d - 2) / 2) ** 2 if m2 is None else m2
        h = np.pi / n
        th = (np.arange(n) + 0.5) * h
        s = np.sin(th) ** (d - 2)
        sb = np.sin(np.arange(1, n) * h) ** (d - 2)          # s at the n-1 interior cell boundaries
        V = np.zeros((n, n))
        diag = m2 + j * (j + d - 3) / np.sin(th) ** 2
        up = np.zeros(n); up[:-1] = sb                        # boundary i+1/2 (none past the last cell)
        dn = np.zeros(n); dn[1:] = sb                         # boundary i-1/2 (none before the first cell)
        diag = diag + (up + dn) / (h * h * s)
        V[np.arange(n), np.arange(n)] = diag
        off = -sb / (h * h * np.sqrt(s[:-1] * s[1:]))
        V[np.arange(n - 1), np.arange(1, n)] = off
        V[np.arange(1, n), np.arange(n - 1)] = off
        return V


    class Channel:
        """Normal modes and ground-state correlators of one channel."""

        def __init__(self, d, j, n, m2=None):
            self.d, self.j, self.n = d, j, n
            self.V = potential(d, j, n, m2)
            w2, W = np.linalg.eigh(self.V)
            self.w = np.sqrt(w2); self.W = W
            self.X = 0.5 * (W / self.w) @ W.T                  # <x x> = V^-1/2 / 2
            self.P = 0.5 * (W * self.w) @ W.T                  # <y y> = V^1/2 / 2

        def omega_exact(self, r):
            return self.j + r + (self.d - 2) / 2

        def modular(self, idx, delta=1e-14):
            """(M, N) of K_A on the region idx, embedded in n x n, plus the symplectic eigenvalues nu."""
            idx = np.asarray(idx)
            X = self.X[np.ix_(idx, idx)]; P = self.P[np.ix_(idx, idx)]
            ex, Ux = np.linalg.eigh(X)
            Xh = (Ux * np.sqrt(ex)) @ Ux.T; Xmh = (Ux / np.sqrt(ex)) @ Ux.T
            nu2, U = np.linalg.eigh(Xh @ P @ Xh)
            nu = np.sqrt(np.clip(nu2, 0.25, None))
            nuf = nu if delta is None else np.maximum(nu, 0.5 + delta)
            with np.errstate(divide="ignore"):
                eps = np.log((2 * nuf + 1) / (2 * nuf - 1))
            eps = np.where(np.isfinite(eps), eps, np.log(4 / 1e-16))  # only reached with delta=None at nu = 1/2 exactly
            Mi = Xmh @ (U * (nuf * eps)) @ U.T @ Xmh
            Ni = Xh @ (U * (eps / nuf)) @ U.T @ Xh
            M = np.zeros((self.n, self.n)); N = np.zeros((self.n, self.n))
            M[np.ix_(idx, idx)] = Mi; N[np.ix_(idx, idx)] = Ni
            return M, N, nu

        def in_modes(self, M, N):
            """(alpha, beta) of 1/2 (x M x + y N y) in this channel's normal-mode coordinates."""
            Wa = self.W / np.sqrt(self.w)      # W w^-1/2
            Wb = self.W * np.sqrt(self.w)      # W w^1/2
            return Wa.T @ M @ Wa, Wb.T @ N @ Wb


    # ---------------------------------------------------------------- high-precision version (check only)

    def modular_mp(d, j, n, idx, dps=60, m2=None):
        """Same as Channel.modular + in_modes, in mpmath with no floor. Returns (alpha, beta) as float arrays."""
        mp.mp.dps = dps
        m2 = mp.mpf((d - 2)) ** 2 / 4 if m2 is None else mp.mpf(m2)
        h = mp.pi / n
        th = [(i + mp.mpf(1) / 2) * h for i in range(n)]
        s = [mp.sin(t) ** (d - 2) for t in th]
        sb = [mp.sin((i + 1) * h) ** (d - 2) for i in range(n - 1)]
        V = mp.zeros(n, n)
        for i in range(n):
            v = m2 + j * (j + d - 3) / mp.sin(th[i]) ** 2
            if i < n - 1: v += sb[i] / (h * h * s[i])
            if i > 0: v += sb[i - 1] / (h * h * s[i])
            V[i, i] = v
        for i in range(n - 1):
            V[i, i + 1] = V[i + 1, i] = -sb[i] / (h * h * mp.sqrt(s[i] * s[i + 1]))
        E, Q = mp.eigsy(V)
        w = [mp.sqrt(E[k]) for k in range(n)]
        def fn(f):
            D = mp.diag([f(w[k]) for k in range(n)])
            return Q * D * Q.T
        X = fn(lambda x: 1 / (2 * x)); P = fn(lambda x: x / 2)
        k = len(idx)
        Xa = mp.matrix(k, k); Pa = mp.matrix(k, k)
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                Xa[a, b] = X[ia, ib]; Pa[a, b] = P[ia, ib]
        ex, Ux = mp.eigsy(Xa)
        Xh = Ux * mp.diag([mp.sqrt(ex[i]) for i in range(k)]) * Ux.T
        Xmh = Ux * mp.diag([1 / mp.sqrt(ex[i]) for i in range(k)]) * Ux.T
        nu2, U = mp.eigsy(Xh * Pa * Xh)
        nu = [mp.sqrt(nu2[i]) for i in range(k)]
        eps = [mp.log((2 * x + 1) / (2 * x - 1)) for x in nu]
        Mi = Xmh * U * mp.diag([nu[i] * eps[i] for i in range(k)]) * U.T * Xmh
        Ni = Xh * U * mp.diag([eps[i] / nu[i] for i in range(k)]) * U.T * Xh
        M = mp.zeros(n, n); N = mp.zeros(n, n)
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                M[ia, ib] = Mi[a, b]; N[ia, ib] = Ni[a, b]
        Wa = Q * mp.diag([1 / mp.sqrt(x) for x in w]); Wb = Q * mp.diag([mp.sqrt(x) for x in w])
        al = Wa.T * M * Wa; be = Wb.T * N * Wb
        f = lambda A: np.array([[float(A[a, b]) for b in range(n)] for a in range(n)])
        return f(al), f(be), np.array([float(x - mp.mpf(1) / 2) for x in nu])
    return namespace(locals(), globals())


@section
def caps():
    """Rotation-averaged cap modular Hamiltonians and multi-cap schemes for the free scalar (the two-cap test of the
Letter, App. D, done on a lattice free field).

For a cap of half-angle th around the pole, the CFT modular Hamiltonian is K = 2 pi int (cos t - cos th)/sin th T_00.
Averaged over the cap's centre on S^{d-1} it becomes a(th) D + (edge terms) + const, with
    a(th) = 2 pi g(th)/sin th,   g(th) = [Vol S^{d-2}/Vol S^{d-1}] int_0^th (cos u - cos th) sin^{d-2} u du.
The edge terms are taken as e_s(th) O_s with fixed operators O_s and the three edge functions of the round cut
(higher_d/RESULTS_5d.md, Sec. 1): e_1 = sin^{d-2} (area), e_2 = sin^{d-3} cos, e_3 = sin^{d-4}. A scheme with caps th_c
and weights w_c solves sum w a = 1 and sum w e_s = 0 for the chosen s, and D_rec = sum w avg(K_c).

Average on the lattice. The lattice keeps only Spin(d-1), so the average is taken over approximate Spin(d) multiplets:
the l multiplet is the radial mode r = l - j of every channel j <= l, with multiplicity mult(j). A rotation-invariant
quadratic form is (1/2)(abar_l q^2 + bbar_l p^2) on each mode of the multiplet, with abar_l = sum_j mult(j)
alpha^(j)_rr / dim_l (and bbar_l likewise). Its excitation energies are Omega_l = sqrt(abar_l bbar_l); a full trial
space would give exactly these. No calibration: the weights normalize the bulk term, so Omega_l -> l + (d-2)/2.
usage: python -B caps.py -> caps.json

[research file: eb_drec/higher_d/free_scalar/caps.py]
    """
    import json, os
    import numpy as np
    from scipy.integrate import quad
    from scipy.special import gamma
    chain = globals()['chain']()   # was: import chain

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/free_scalar/caps.py')))
    LMAX = 3


    def vol(k):  # Vol S^k
        return 2 * np.pi ** ((k + 1) / 2) / gamma((k + 1) / 2)


    def a_bulk(d, th):
        g = vol(d - 2) / vol(d - 1) * quad(lambda u: (np.cos(u) - np.cos(th)) * np.sin(u) ** (d - 2), 0, th)[0]
        return 2 * np.pi * g / np.sin(th)


    def edge(d, th, s):
        return {1: np.sin(th) ** (d - 2), 2: np.sin(th) ** (d - 3) * np.cos(th), 3: np.sin(th) ** (d - 4)}[s]


    def averaged(d, n, k, delta=1e-14, chans=None):
        """(abar_l, bbar_l) for l = 0..LMAX of the cap of k cells (half-angle k pi/n)."""
        ab = np.zeros((LMAX + 1, 2))
        for j in range(LMAX + 1):
            c = chans[j] if chans else chain.Channel(d, j, n)
            M, N, _ = c.modular(np.arange(k), delta)
            al, be = c.in_modes(M, N)
            for l in range(j, LMAX + 1):
                r = l - j
                ab[l, 0] += chain.mult(d, j) * al[r, r]; ab[l, 1] += chain.mult(d, j) * be[r, r]
        for l in range(LMAX + 1):
            ab[l] /= chain.dim_l(d, l)
        return ab


    def scheme(d, n, ks, S, delta=1e-14, cache=None):
        """Omega_l of D_rec for caps ks (cells) cancelling the edge functions S. Returns (Omega, weights)."""
        th = [k * np.pi / n for k in ks]
        rows = [[a_bulk(d, t) for t in th]] + [[edge(d, t, s) for t in th] for s in S]
        rhs = np.zeros(len(rows)); rhs[0] = 1
        w = np.linalg.solve(np.array(rows), rhs)
        tot = np.zeros((LMAX + 1, 2))
        for wc, k in zip(w, ks):
            key = (d, n, k, delta)
            if cache is not None and key in cache:
                ab = cache[key]
            else:
                ab = averaged(d, n, k, delta)
                if cache is not None: cache[key] = ab
            tot += wc * ab
        prod = tot[:, 0] * tot[:, 1]
        Om = np.where(prod > 0, np.sign(tot[:, 0]) * np.sqrt(np.abs(prod)), np.nan)
        return Om, w


    SCHEMES = {  # name: (cap half-angles in units of pi, cancelled edge functions)
        "1 cap (hemisphere)": ([1 / 2], []),
        "2 caps 45,90 (area)": ([1 / 4, 1 / 2], [1]),
        "2 caps 60,90 (area)": ([1 / 3, 1 / 2], [1]),
        "3 caps 30,60,90 (area+e2)": ([1 / 6, 1 / 3, 1 / 2], [1, 2]),
        "3 caps 30,60,90 (area+e3)": ([1 / 6, 1 / 3, 1 / 2], [1, 3]),
        "4 caps 30,45,60,90 (all)": ([1 / 6, 1 / 4, 1 / 3, 1 / 2], [1, 2, 3]),
    }

    def main():
        out = []; cache = {}
        for d in (3, 5):
            ex = [l + (d - 2) / 2 for l in range(LMAX + 1)]
            print(f"\nd = {d}: Omega_l for l = 0..{LMAX} (CFT {ex})")
            for name, (fr, S) in SCHEMES.items():
                print(f"  {name}")
                for n in (12, 24, 48, 96, 192):
                    ks = [int(round(f * n)) for f in fr]
                    Om, w = scheme(d, n, ks, S, cache=cache)
                    out.append(dict(d=d, n=n, scheme=name, caps=ks, S=S, weights=w.tolist(), Omega=Om.tolist()))
                    print(f"    n {n:4d}  " + "  ".join(f"{x:7.4f}" for x in Om) + f"   weights {np.round(w, 3).tolist()}")
        json.dump(out, open(os.path.join(HERE, "caps.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def soft():
    """Free scalar with a fuzzy-sphere-type cut: band-limited field, regions = spectral subspaces of the projected coordinate.

On the fuzzy sphere the degrees of freedom are LLL orbitals, and an orbital at X_5 level k is an eigenstate of the
projected coordinate P x_5 P. A cap is a set of such orbitals, so its real-space edge is soft, with a width set by the
band limit. This file builds the same structure for the free scalar:
- keep the continuum modes l <= L (exact energies omega_l = l + (d-2)/2); L plays the role of I (the S^4 density modes
  at monopole I reach l = I, and channel j = 0 then has I + 1 orbitals, one per X_5 level);
- in each Spin(d-1) channel j, diagonalize the projected coordinate x_d = cos(theta) on the modes l = j..L. In the
  normalized Gegenbauer basis it is tridiagonal, with
      <n+1| x |n> = sqrt((n+1)(n+2 lam) / (4 (n+lam)(n+lam+1))),   n = l - j,  lam = j + (d-2)/2;
  its eigenvectors are the orbitals (a discrete-variable representation), its eigenvalues their positions;
- regions are sets of orbitals {x_k > c}. The field algebra factorizes over orbitals because the change of basis is
  orthogonal (phi_k = sum_r O_rk phi_r, pi_k likewise).
SoftChannel has the interface of chain.Channel (w, W, X, P, modular, in_modes), with orbitals ordered north to south.

[research file: eb_drec/higher_d/free_scalar/soft.py]
    """
    import numpy as np
    chain = globals()['chain']()   # was: import chain


    class SoftChannel(chain.Channel):
        def __init__(self, d, j, L):
            self.d, self.j, self.L = d, j, L
            m = L - j + 1
            assert m >= 1
            lam = j + (d - 2) / 2
            nn = np.arange(m - 1)
            b = np.sqrt((nn + 1) * (nn + 2 * lam) / (4 * (nn + lam) * (nn + lam + 1)))
            J = np.diag(b, 1) + np.diag(b, -1)
            x, O = np.linalg.eigh(J)              # columns: orbitals in the mode basis
            order = np.argsort(-x)                # north first
            self.x = x[order]; O = O[:, order]
            self.n = m
            self.w = j + np.arange(m) + (d - 2) / 2
            self.W = O.T                          # rows: orbitals, columns: modes (x_orb = W w^-1/2 q)
            self.X = 0.5 * (self.W / self.w) @ self.W.T
            self.P = 0.5 * (self.W * self.w) @ self.W.T
            self.gauss = O[0, :] ** 2 if j == 0 else None   # j = 0: Gauss weights = volume fractions

        def cap(self, c):
            return np.nonzero(self.x > c)[0]


    def jacobi_check(d=5, j=1, L=6, n=4000):
        """Projected cos(theta) from the analytic Jacobi matrix against a fine polar lattice (sanity check)."""
        s = SoftChannel(d, j, L)
        c = chain.Channel(d, j, n)
        th = (np.arange(n) + 0.5) * np.pi / n
        U = c.W[:, : L - j + 1]
        U = U * np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(U.shape[1])])
        Jl = U.T @ (np.cos(th)[:, None] * U)
        lam = j + (d - 2) / 2; nn = np.arange(L - j)
        b = np.sqrt((nn + 1) * (nn + 2 * lam) / (4 * (nn + lam) * (nn + lam + 1)))
        return np.abs(np.abs(np.diag(Jl, 1)) - b).max(), np.abs(np.diag(Jl)).max()
    return namespace(locals(), globals())


@section
def hemi():
    """Hemisphere vector-part estimator for the free scalar, the lattice analogue of the I = 3 eigenstate test.

Q = K_h - K_hbar for the hemispheres theta < pi/2 and theta > pi/2. In a CFT Q = pi (P_d + K_d), so for a primary
||Q Phi||^2 = 2 pi^2 Delta and all of Q Phi lies on the descendant d_d Phi. Q annihilates the vacuum exactly (purity),
so on a Gaussian state it is number conserving in the global modes: Q Phi = sum_k A_k0 |k>, with A from chain.py.
Phi (l = 0) and d_d Phi (the x_d component of l = 1) both live in channel j = 0, which is therefore exact here:
    Delta_me   = A_10^2 / (2 pi^2),   Delta_norm = sum_k A_k0^2 / (2 pi^2),   CFT: both = (d-2)/2.
Checks printed: the pair part |alpha - beta| (zero if Q kills the vacuum) and A_00 (zero by reflection).
usage: python -B hemi.py  -> hemi.json

[research file: eb_drec/higher_d/free_scalar/hemi.py]
    """
    import json, os, sys
    import numpy as np
    chain = globals()['chain']()   # was: import chain

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/free_scalar/hemi.py')))


    def hemi(d, n, delta=1e-14, mp_dps=None):
        assert n % 2 == 0
        h = np.arange(n // 2); hb = np.arange(n // 2, n)
        c = chain.Channel(d, 0, n)
        if mp_dps:
            a1, b1, nu_h = chain.modular_mp(d, 0, n, list(h), dps=mp_dps)
            a2, b2, _ = chain.modular_mp(d, 0, n, list(hb), dps=mp_dps)
            al, be = a1 - a2, b1 - b2
            numin = float(nu_h.min())
        else:
            Mh, Nh, nu_h = c.modular(h, delta); Mb, Nb, _ = c.modular(hb, delta)
            al, be = c.in_modes(Mh - Mb, Nh - Nb)
            numin = float(nu_h.min() - 0.5)
        A = (al + be) / 2
        pair = np.abs(al - be)[:, 0].max() / max(np.abs(A[:, 0]).max(), 1e-300)
        Dme = A[1, 0] ** 2 / (2 * np.pi ** 2); Dnorm = (A[:, 0] ** 2).sum() / (2 * np.pi ** 2)
        return dict(d=d, n=n, delta=delta, mp_dps=mp_dps, Delta=(d - 2) / 2, Dme=float(Dme), Dnorm=float(Dnorm),
                    ratio_me=float(Dme / ((d - 2) / 2)), ratio_norm=float(Dnorm / ((d - 2) / 2)),
                    fid=float(Dme / Dnorm), A00=float(A[0, 0]), pair=float(pair), nu_min_minus_half=numin,
                    omega0=float(c.w[0]))

    def main():
        out = []
        for d in (3, 5):
            print(f"d = {d}: n | Delta_me/Delta  Delta_norm/Delta  fid | pair  A00 | min(nu)-1/2")
            for n in (2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512):
                r = hemi(d, n)
                out.append(r)
                print(f"  {n:4d} | {r['ratio_me']:.4f}  {r['ratio_norm']:.4f}  {r['fid']:.4f} | {r['pair']:.1e}  {r['A00']:+.1e} | {r['nu_min_minus_half']:.1e}")
        json.dump(out, open(os.path.join(HERE, "hemi.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def soft_runs():
    """Hemisphere estimator and cap schemes for the band-limited free scalar with orbital (soft) cuts; see soft.py.

Hemisphere. Only channel j = 0 enters (Phi and d_d Phi live there). Odd L gives L + 1 orbitals, symmetric about
x = 0 with none on it, so the hemisphere {x > 0} is unambiguous.

Caps. A cap at nominal half-angle th is {x > cos th} in every channel j <= 3. Two effective angles are used in the
bulk and edge weights of caps.scheme:
  - nominal: th itself;
  - volume:  the half-angle whose spherical cap has the volume fraction sum_k gauss_k over the j = 0 orbitals in the cap
             (Gauss-Gegenbauer weights; this is the orbital-counting rule used on the fuzzy sphere).
An orbital exactly at x = cos th (odd j at th = 90 deg for odd L) is split: the cap's averaged form is the mean of
the forms with and without it. Results agree once L is large; at small L the spread between the rules is part of the
answer.
usage: python -B soft_runs.py -> soft.json

[research file: eb_drec/higher_d/free_scalar/soft_runs.py]
    """
    import json, os
    import numpy as np
    from scipy.optimize import brentq
    chain = globals()['chain'](); caps = globals()['caps'](); soft = globals()['soft']()   # was: import chain, caps, soft

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/free_scalar/soft_runs.py')))
    LMAX = caps.LMAX


    def hemi_soft(d, L, delta=1e-14):
        assert L % 2 == 1
        c = soft.SoftChannel(d, 0, L)
        h = np.nonzero(c.x > 0)[0]; hb = np.nonzero(c.x < 0)[0]
        Mh, Nh, nu = c.modular(h, delta); Mb, Nb, _ = c.modular(hb, delta)
        al, be = c.in_modes(Mh - Mb, Nh - Nb)
        A = (al + be) / 2
        D = (d - 2) / 2
        return dict(d=d, L=L, delta=delta, ratio_me=float(A[1, 0] ** 2 / (2 * np.pi ** 2) / D),
                    ratio_norm=float((A[:, 0] ** 2).sum() / (2 * np.pi ** 2) / D),
                    pair=float(np.abs(al - be)[:, 0].max() / np.abs(A[:, 0]).max()), A00=float(A[0, 0]),
                    nu_min_minus_half=float(nu.min() - 0.5))


    def cap_frac(d, th):
        """Volume fraction of the spherical cap of half-angle th on S^{d-1}."""
        from scipy.integrate import quad
        f = lambda u: np.sin(u) ** (d - 2)
        return quad(f, 0, th)[0] / quad(f, 0, np.pi)[0]


    def averaged_soft(d, L, cth, delta=1e-14, tol=1e-12):
        """(abar_l, bbar_l), l = 0..LMAX, of the soft cap {x > cth}, plus its j = 0 Gauss volume fraction."""
        ab = np.zeros((LMAX + 1, 2)); vol = None
        for j in range(LMAX + 1):
            c = soft.SoftChannel(d, j, L)
            inside = np.nonzero(c.x > cth + tol)[0]
            edge = np.nonzero(np.abs(c.x - cth) <= tol)[0]
            sets = [inside] if len(edge) == 0 else [inside, np.concatenate([inside, edge])]
            part = np.zeros((LMAX + 1, 2))
            for idx in sets:
                if len(idx) == 0:
                    continue                                  # empty region: K = 0
                M, N, _ = c.modular(idx, delta)
                al, be = c.in_modes(M, N)
                for l in range(j, LMAX + 1):
                    r = l - j
                    part[l, 0] += chain.mult(d, j) * al[r, r]; part[l, 1] += chain.mult(d, j) * be[r, r]
            ab += part / len(sets)
            if j == 0:
                vol = c.gauss[inside].sum() + 0.5 * c.gauss[edge].sum()
        for l in range(LMAX + 1):
            ab[l] /= chain.dim_l(d, l)
        return ab, float(vol)


    def scheme_soft(d, L, ths, S, rule, delta=1e-14):
        abs_, eff = [], []
        for th in ths:
            ab, vol = averaged_soft(d, L, np.cos(th), delta)
            abs_.append(ab)
            eff.append(th if rule == "nominal" else brentq(lambda t: cap_frac(d, t) - vol, 1e-9, np.pi - 1e-9))
        rows = [[caps.a_bulk(d, t) for t in eff]] + [[caps.edge(d, t, s) for t in eff] for s in S]
        rhs = np.zeros(len(rows)); rhs[0] = 1
        w = np.linalg.solve(np.array(rows), rhs)
        tot = sum(wc * ab for wc, ab in zip(w, abs_))
        prod = tot[:, 0] * tot[:, 1]
        Om = np.where(prod > 0, np.sign(tot[:, 0]) * np.sqrt(np.abs(prod)), np.nan)
        return Om, w, eff


    SCHEMES = {"1 cap (hemisphere)": ([1 / 2], []), "2 caps 45,90 (area)": ([1 / 4, 1 / 2], [1]),
               "2 caps 60,90 (area)": ([1 / 3, 1 / 2], [1])}

    def main():
        out = dict(hemi=[], caps=[])
        for d in (3, 5):
            print(f"\nd = {d} hemisphere: L | Delta_me/Delta  Delta_norm/Delta")
            for L in (1, 3, 5, 7, 9, 11, 15, 23, 31, 63, 127):
                r = hemi_soft(d, L); out["hemi"].append(r)
                print(f"  {L:4d} | {r['ratio_me']:.4f}  {r['ratio_norm']:.4f}   (pair {r['pair']:.0e})")
            ex = [l + (d - 2) / 2 for l in range(LMAX + 1)]
            print(f"d = {d} caps: Omega_l, l = 0..{LMAX} (CFT {ex})")
            for name, (fr, S) in SCHEMES.items():
                for rule in ("nominal", "volume"):
                    print(f"  {name}, {rule} angles")
                    for L in (3, 5, 7, 11, 15, 23, 31, 63, 127):
                        ths = [f * np.pi for f in fr]
                        Om, w, eff = scheme_soft(d, L, ths, S, rule)
                        out["caps"].append(dict(d=d, L=L, scheme=name, rule=rule, eff_deg=np.degrees(eff).tolist(),
                                                weights=w.tolist(), Omega=Om.tolist()))
                        print(f"    L {L:4d}  " + "  ".join(f"{x:7.4f}" for x in Om)
                              + f"   angles {np.round(np.degrees(eff), 1).tolist()}")
        json.dump(out, open(os.path.join(HERE, "soft.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def soft_single():
    """Single-cap D_rec of the free scalar at the fuzzy top-cap angles, in units of the first descendant gap
(Delta_Phi / (Omega_1 - Omega_0)), the quantity quoted for fuzzy I = 2 (0.98, free 1.5) and 3d N = 10 (1.02).
Soft caps: top-k j = 0 orbitals, volume-rule angle. Sharp caps: polar lattice, n = 360. Only l <= 1 is needed.
usage: python -B soft_single.py -> soft_single.json

[research file: eb_drec/higher_d/free_scalar/soft_single.py]
    """
    import json, os
    import numpy as np
    from scipy.optimize import brentq
    caps = globals()['caps'](); soft = globals()['soft'](); sr = globals()['soft_runs']()   # was: import caps, soft, soft_runs as sr

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/free_scalar/soft_single.py')))
    sr.LMAX = 1


    def soft_cap(d, L, k):
        x = soft.SoftChannel(d, 0, L).x
        ab, vol = sr.averaged_soft(d, L, 0.5 * (x[k - 1] + x[k]))
        te = brentq(lambda t: sr.cap_frac(d, t) - vol, 1e-9, np.pi - 1e-9)
        t = ab / caps.a_bulk(d, te); Om = np.sqrt(t[:, 0] * t[:, 1])
        return dict(d=d, L=L, k=k, vol=float(vol), angle=float(np.degrees(te)), Omega=Om.tolist(),
                    ratio=float(Om[0] / (Om[1] - Om[0])))


    def sharp_cap(d, deg, n=360):
        k = int(round(deg / 180 * n))
        ab = caps.averaged(d, n, k)[:2]; t = ab / caps.a_bulk(d, k * np.pi / n); Om = np.sqrt(t[:, 0] * t[:, 1])
        return dict(d=d, n=n, angle=k * 180 / n, Omega=Om.tolist(), ratio=float(Om[0] / (Om[1] - Om[0])))

    def main():
        out = dict(soft=[soft_cap(5, L, k) for L, k in ((2, 1), (3, 1), (4, 2), (5, 2), (6, 3))]
                   + [soft_cap(3, L, k) for L, k in ((8, 3), (9, 3), (10, 3), (11, 4))],
                   sharp=[sharp_cap(5, 74.2), sharp_cap(3, 66.4)],
                   fuzzy=dict(s4_I2=dict(ratio=0.98, free=1.5, cos=0.273), s2_N10=dict(ratio=1.02, H=0.53, cos=0.4)))
        for r in out["soft"]:
            print(f"soft  d={r['d']} L={r['L']:2d} top {r['k']}: angle {r['angle']:5.1f}  Delta/gap {r['ratio']:.3f}")
        for r in out["sharp"]:
            print(f"sharp d={r['d']} angle {r['angle']:.1f}: Delta/gap {r['ratio']:.3f}")
        json.dump(out, open(os.path.join(HERE, "soft_single.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def checks():
    """Coarse resolutions (matched to I = 2, 3), floor dependence and 60-digit checks -> checks.json.
usage: python -B checks.py

[research file: eb_drec/higher_d/free_scalar/checks.py]
    """
    import json, os
    import numpy as np
    caps = globals()['caps'](); hemi = globals()['hemi']()   # was: import caps, hemi

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/free_scalar/checks.py')))

    def main():
        out = dict(coarse=[], floor_caps=[], floor_hemi=[], mp_hemi=[])
        for d in (3, 5):
            for n, ks in [(4, [2]), (4, [1, 2]), (6, [3]), (6, [2, 3]), (8, [4]), (8, [2, 4]), (8, [3, 4]), (10, [4, 5]), (12, [3, 6]), (14, [5, 7])]:
                S = [] if len(ks) == 1 else [1]
                for delta in (1e-14, None):
                    Om, w = caps.scheme(d, n, ks, S, delta=delta)
                    out["coarse"].append(dict(d=d, n=n, caps=ks, th_deg=[k * 180 / n for k in ks], delta=delta, Omega=Om.tolist(), weights=w.tolist()))
            for n in (24, 96, 192):
                for delta in (1e-10, 1e-12, 1e-14, None):
                    Om, _ = caps.scheme(d, n, [n // 4, n // 2], [1], delta=delta)
                    out["floor_caps"].append(dict(d=d, n=n, delta=delta, Omega=Om.tolist()))
            for n in (4, 8, 16, 64, 256):
                for delta in (1e-8, 1e-10, 1e-12, 1e-14, None):
                    out["floor_hemi"].append(hemi.hemi(d, n, delta))
            for n in (4, 6, 8, 12, 16, 24):
                out["mp_hemi"].append(hemi.hemi(d, n, mp_dps=60))
        json.dump(out, open(os.path.join(HERE, "checks.json"), "w"), indent=1)
        for r in out["coarse"]:
            if r["delta"] is None:
                print(r["d"], r["n"], [round(t, 1) for t in r["th_deg"]], np.round(r["Omega"], 4))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def s1_report():
    """S1 report: tables from s1/chi*.json and a Spin(4) test of the cap spectra from s1/psi_<chi>.pkl.

Spin(4) test.  The cap is Spin(4) invariant and |0> is an SO(5) singlet, so rho_cap commutes with Spin(4).  The MPS
conserves only the Cartan (P, T).  With the s4d weights z0, z1 -> +-(1/2, -1/2) and z2, z3 -> +-(1/2, 1/2), the Weyl
group of Spin(4) acts on the Cartan by (P, T) -> (T, P) and (P, T) -> (-T, -P).  So in the exact state the Schmidt
spectrum in the sector (N_A, P, T) equals the spectrum in its Weyl images.  The test reports the largest relative
mismatch |p - p'| / p in bands of p (paired by rank inside each sector).
usage: python -B s1_report.py chi1 chi2 ...

[research file: eb_drec/higher_d/i3/s1_report.py]
    """
    import os, sys, json, pickle
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/i3/s1_report.py'))); OUT = os.path.join(HERE, "s1")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "s4d"))


    def sectors(psi, i):
        """{(N, P2, T4): sorted p} of the Schmidt values at the bond left of site i (charges of the left part)."""
        S = np.asarray(psi.get_SL(i), float); leg = psi.get_B(i, 'B').get_leg('vL'); q = leg.to_qflat()
        out = {}
        for s, c in zip(S, q):
            out.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(s * s)
        return {k: np.sort(v)[::-1] for k, v in out.items()}


    BANDS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


    def weyl_mismatch(sec):
        """worst |p - p'|/p for p in each band [b, 10 b), p' the same-rank value in a Weyl-image sector."""
        worst = {b: 0.0 for b in BANDS}
        for (N, P2, T4), p in sec.items():
            if T4 % 2:
                continue
            for img in ((N, T4 // 2, 2 * P2), (N, -T4 // 2, -2 * P2)):
                q = sec.get(img, np.zeros(0))
                for k in range(len(p)):
                    for b in BANDS:
                        if b <= p[k] < 10 * b:
                            qk = q[k] if k < len(q) else 0.0
                            worst[b] = max(worst[b], abs(p[k] - qk) / p[k])
        return worst


    def main():
        chis = [int(x) for x in sys.argv[1:]]
        recs = {c: json.load(open(os.path.join(OUT, f"chi{c}.json"))) for c in chis}
        spec = {c: np.load(os.path.join(OUT, f"chi{c}_spec.npz")) for c in chis}
        print("| chi | E0 | last-sweep dE | max trunc | time (s) | peak RSS (GB) |\n|---|---|---|---|---|---|")
        for c, r in recs.items():
            print(f"| {c} | {r['E']:.4f} | {r['E_sweeps'][-1]-r['E_sweeps'][-2]:.1e} | {r['trunc_sweeps'][-1]:.1e} | {r['time']:.0f} | {r['rss_gb']:.2f} |")
        for nm, key, bond in (("top level (4 orbitals)", "top", 32), ("hemisphere (10 orbitals)", "hemi", 20)):
            print(f"\n{nm}:\n\n| chi | bond dim | S | p_min | #p>1e-12 | #p>1e-8 | #p>1e-6 | tail beyond 64 | tail beyond 128 | " +
                  " | ".join(f"Weyl [{b:.0e},{10*b:.0e})" for b in BANDS) + " |")
            print("|---" * (9 + len(BANDS)) + "|")
            for c in chis:
                p = spec[c][key]; cs = np.cumsum(p); r = recs[c]["top_cap" if key == "top" else "hemisphere"]
                try:
                    psi = pickle.load(open(os.path.join(OUT, f"psi_{c}.pkl"), "rb")); w = weyl_mismatch(sectors(psi, bond))
                    wtxt = " | ".join(f"{w[b]:.1e}" for b in BANDS)
                except Exception as e:                     # noqa: BLE001
                    wtxt = " | ".join(["n/a"] * len(BANDS)); print("weyl test failed:", e)
                print(f"| {c} | {r['chi']} | {r['S']:.4f} | {r['p_min']:.1e} | {r['n_gt_1e12']} | {r['n_gt_1e8']} | {r['n_gt_1e6']} | "
                      f"{1-cs[63]:.1e} | {1-cs[127] if len(p) > 128 else float('nan'):.1e} | {wtxt} |")
            # convergence of the low entanglement spectrum between consecutive chi
            for a, b in zip(chis[:-1], chis[1:]):
                xa, xb = -np.log(spec[a][key][:40]), -np.log(spec[b][key][:40])
                print(f"  low ES (first 40 levels): max |xi(chi={a}) - xi(chi={b})| = {np.max(np.abs(xa - xb)):.3f}; "
                      f"first 6 at chi={b}: {np.round(xb[:6], 3).tolist()}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s1_gate():
    """S1 (go/no-go gate) for the two-cap D_rec at I = 3 on the fuzzy S^4.

Model: s4d i3A bulk (terms_i3A.pkl), critical field h = 4.5.  Ordering 'lat-P-T' (x5-latitude first, ascending), so the
top X_5 level (4 orbitals = 8 modes) is the right end of the chain and the north hemisphere (levels 2, 3: 10 orbitals =
20 modes) is the right half.  Cap bonds: left of site 32 (top level) and left of site 20 (hemisphere).

Step 0 checks the latitude convention of the s4d monomials (x5 = |z1|^2+|z2|^2-|z3|^2-|z4|^2 in s4d/geom.py, so the
level is k = a0 + a1, 0-indexed):
  (a) the LLL-projected x5 is diagonal on the monomials, proportional to 2k - I;
  (b) the level projectors commute with the 6 Spin(4) generators m_ab (a, b <= 4) and not with the 4 m_a5;
  (c) level k holds (k+1)(I-k+1) orbitals; the MPS order puts each cap contiguous at the right end.
Then DMRG stages chi = 256, 512, 1024, (2048), each warm-started from the previous one.

usage: python -B s1_gate.py [from=<chi>] chi1[:sweeps] chi2[:sweeps] ...   -> s1/<chi>.json, s1/<chi>_spec.npz, s1/psi_<chi>.pkl

[research file: eb_drec/higher_d/i3/s1_gate.py]
    """
    import os, sys, json, time, pickle, resource
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/i3/s1_gate.py')))
    S4D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "s4d")
    sys.path.insert(0, S4D)
    s4dmrg = globals()['s4dmrg']()   # was: import s4dmrg
    geom = globals()['geom']()   # was: import geom
    s4dmrg.MPO_CACHE = os.path.join(HERE, "mpo_cache")   # keep the cache out of s4d/
    OUT = os.path.join(HERE, "s1"); os.makedirs(OUT, exist_ok=True)
    I = 3; H_FIELD = 4.5; SCHEME = "lat-P-T"


    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


    def rss_gb():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS


    def check_latitude(orbs):
        g = geom.Grid(I, 40, 40)
        mons = g.mons; lev = np.array([a[0] + a[1] for a in mons])
        # (a) LLL-projected x5 within (P,T) blocks (x5 is torus invariant, so the reduced grid integrates it exactly)
        F = g.F; W = g.W
        nrm = np.sqrt(np.einsum('p,pam,pam->a', W, F.conj(), F).real)
        M = np.einsum('p,pam,pbm->ab', W * g.x5, F.conj(), F) / np.outer(nrm, nrm)
        PT = [geom.charges(a) for a in mons]
        same = np.array([[PT[i] == PT[j] for j in range(len(mons))] for i in range(len(mons))])
        off = float(np.max(np.abs(M[same & ~np.eye(len(mons), dtype=bool)]))) if np.any(same & ~np.eye(len(mons), dtype=bool)) else 0.0
        d = np.real(np.diag(M)); c = np.polyfit(2 * lev - I, d, 1)
        lin_res = float(np.max(np.abs(np.polyval(c, 2 * lev - I) - d)))
        # (b) Spin(4) commutant of the level projectors
        comm = []
        for k in range(I + 1):
            Pk = np.diag((lev == k).astype(float))
            comm.append([float(np.linalg.norm(L @ Pk - Pk @ L)) for L in g.Mlift])
        comm = np.array(comm)
        pres = [(a, b) for (a, b), col in zip(geom.PAIRS, comm.T) if np.max(col) < 1e-12]
        # (c) counts and the s4dmrg latitude
        counts = [int(np.sum(lev == k)) for k in range(I + 1)]
        lat_s4d = np.array([s4dmrg.latitude(dict(a=a)) for a in mons])
        lat_ok = bool(np.allclose(lat_s4d, lev - I / 2))
        res = dict(x5_offdiag_in_blocks=off, x5_diag_slope=float(c[0]), x5_diag_intercept=float(c[1]), x5_linear_resid=lin_res,
                   generators_preserving_all_levels=[f"m{a+1}{b+1}" for a, b in pres], counts=counts, s4dmrg_lat_equals_k_minus_I2=lat_ok)
        log(f"latitude check: LLL x5 off-diagonal within (P,T) blocks {off:.1e}; diag = {c[0]:.4f} (2k-I) + {c[1]:.1e}, resid {lin_res:.1e}")
        log(f"  generators preserving every level: {res['generators_preserving_all_levels']} (expect the 6 m_ab with a,b<=4)")
        log(f"  level sizes {counts} (expect 4,6,6,4); s4dmrg.latitude == k - I/2: {lat_ok}")
        assert off < 1e-10 and lin_res < 1e-10 and len(pres) == 6 and all(b <= 3 for _, b in pres) and counts == [4, 6, 6, 4] and lat_ok
        return res


    def spec_at(psi, i):
        s = psi.get_SL(i); p = np.sort(np.asarray(s, float) ** 2)[::-1]
        p = p[p > 0]
        return p


    def summarize(p):
        S = float(-np.sum(p * np.log(p)))
        return dict(chi=int(len(p)), S=S, sum_p=float(p.sum()), p_min=float(p.min()), n_gt_1e12=int(np.sum(p > 1e-12)),
                    n_gt_1e10=int(np.sum(p > 1e-10)), n_gt_1e8=int(np.sum(p > 1e-8)), n_gt_1e6=int(np.sum(p > 1e-6)),
                    n_gt_1e4=int(np.sum(p > 1e-4)), xi_low=(-np.log(p[:12])).tolist())


    def main():
        stages = []; start = None
        for a in sys.argv[1:]:
            if a.startswith("from="):
                start = int(a[5:]); continue
            c, _, s = a.partition(":"); stages.append((int(c), int(s) if s else None))
        d = pickle.load(open(os.path.join(S4D, "terms_i3A.pkl"), "rb"))
        orbs, terms = d["bulk_orbs"], d["bulk_terms"]; Ne = len(orbs) // 2
        t0 = time.time()
        chk = check_latitude(orbs)
        model, order = s4dmrg.build(orbs, terms, H_FIELD, scheme=SCHEME)
        log(f"MPO built/loaded [{time.time()-t0:.0f}s], MPO bond max {max(model.H_MPO.chi)}")
        levs = [orbs[k]['a'][0] + orbs[k]['a'][1] for k in order]
        log(f"  site levels: {''.join(str(x) for x in levs)}")
        assert all(x == 3 for x in levs[32:]) and all(x >= 2 for x in levs[20:]) and all(x <= 1 for x in levs[:20])
        from tenpy.networks.mps import MPS
        from tenpy.algorithms import dmrg
        prev = pickle.load(open(os.path.join(OUT, f"psi_{start}.pkl"), "rb")) if start else None
        if prev is not None:
            log(f"warm start from s1/psi_{start}.pkl")
        for chi, sweeps in stages:
            fn = os.path.join(OUT, f"chi{chi}.json")
            t1 = time.time()
            if prev is None:
                occ = s4dmrg.best_product_state(orbs, terms, H_FIELD, Ne, 0, 0.0, 1)
                psi = MPS.from_product_state(model.lat.mps_sites(), s4dmrg.DT.product_state(order, set(occ)), bc='finite')
                ramp = {0: 64, 2: 128, 4: 256}; k = 6
                while max(ramp.values()) < chi:
                    ramp[k] = min(2 * max(ramp.values()), chi); k += 2
                ramp = {s: min(c, chi) for s, c in ramp.items()}
                sweeps = sweeps or 14
            else:
                psi = prev.copy(); ramp = {0: chi}; sweeps = sweeps or 6
            params = {'mixer': True, 'max_E_err': 1e-12, 'max_S_err': 1e-9, 'min_sweeps': sweeps, 'max_sweeps': sweeps,
                      'trunc_params': {'chi_max': chi, 'svd_min': 1e-10}, 'chi_list': ramp, 'combine': True}
            eng = dmrg.TwoSiteDMRGEngine(psi, model, params)
            E, psi = eng.run()
            st = eng.sweep_stats
            pc, ph = spec_at(psi, 32), spec_at(psi, 20)
            rec = dict(chi=chi, h=H_FIELD, scheme=SCHEME, E=float(E), E_sweeps=[float(x) for x in st['E']],
                       trunc_sweeps=[float(x) for x in st['max_trunc_err']], chi_sweeps=[int(x) for x in st['max_chi']],
                       time=time.time() - t1, rss_gb=rss_gb(), S_bonds=[float(x) for x in psi.entanglement_entropy()],
                       chi_bonds=[int(x) for x in psi.chi], top_cap=summarize(pc), hemisphere=summarize(ph), latitude_check=chk,
                       warm_start=prev is not None)
            json.dump(rec, open(fn, "w"), indent=1)
            np.savez(os.path.join(OUT, f"chi{chi}_spec.npz"), top=pc, hemi=ph)
            pickle.dump(psi, open(os.path.join(OUT, f"psi_{chi}.pkl"), "wb"))
            log(f"chi={chi}: E={E:.6f} (last sweeps {', '.join(f'{x:.6f}' for x in rec['E_sweeps'][-3:])}), max trunc {rec['trunc_sweeps'][-1]:.2e}, "
                f"{rec['time']:.0f}s, peak RSS {rec['rss_gb']:.2f} GB")
            for nm in ("top_cap", "hemisphere"):
                r = rec[nm]
                log(f"   {nm:10s}: bond chi {r['chi']}, S={r['S']:.5f}, p_min={r['p_min']:.2e}, #p>1e-12: {r['n_gt_1e12']}, "
                    f"#p>1e-8: {r['n_gt_1e8']}, #p>1e-6: {r['n_gt_1e6']}, #p>1e-4: {r['n_gt_1e4']}")
            prev = psi
        log(f"done [{time.time()-t0:.0f}s]")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s1_control_I2():
    """Control for the S1 Spin(4) (Weyl) test: DMRG of the I = 2 bulk model (s4d terms_qianYL2.pkl, h = 5.366) in the same
lat-P-T ordering, where the MPS converges.  Top level = last 3 orbitals = 6 modes (bond left of site 14).
usage: python -B s1_control_I2.py -> s1/control_I2.json

[research file: eb_drec/higher_d/i3/s1_control_I2.py]
    """
    import os, sys, json, pickle, time
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/i3/s1_control_I2.py'))); S4D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "s4d")
    sys.path.insert(0, S4D); sys.path.insert(0, HERE)
    s4dmrg = globals()['s4dmrg']()   # was: import s4dmrg
    _s1_report = globals()['s1_report'](); sectors, weyl_mismatch = _s1_report.sectors, _s1_report.weyl_mismatch   # was: from s1_report import sectors, weyl_mismatch
    s4dmrg.MPO_CACHE = os.path.join(HERE, "mpo_cache")

    def main():
        d = pickle.load(open(os.path.join(S4D, "terms_qianYL2.pkl"), "rb")); orbs, terms, h = d["bulk_orbs"], d["bulk_terms"], d["h"]
        model, order = s4dmrg.build(orbs, terms, h, scheme="lat-P-T")
        levs = [orbs[k]['a'][0] + orbs[k]['a'][1] for k in order]; print("site levels", "".join(map(str, levs)))
        assert all(x == 2 for x in levs[14:]) and all(x < 2 for x in levs[:14])
        occ = s4dmrg.best_product_state(orbs, terms, h, len(orbs) // 2, 0, 0.0, 1)
        out = {}
        for chi in (32, 64, 128, 256):
            t0 = time.time(); E, psi = s4dmrg.run(model, order, occ, chi, sweeps=14)
            w = weyl_mismatch(sectors(psi, 14)); p = np.sort(np.asarray(psi.get_SL(14)) ** 2)[::-1]
            out[chi] = dict(E=float(E), weyl={f"{b:.0e}": v for b, v in w.items()}, bond=int(len(p)), p_min=float(p.min()), time=time.time() - t0)
            print(f"I=2 chi={chi}: E={E:.10f}, top-cap bond {len(p)}, p_min {p.min():.1e}, Weyl mismatch by band " +
                  ", ".join(f"[{b:.0e}]: {v:.1e}" for b, v in w.items()) + f" [{time.time()-t0:.0f}s]", flush=True)
        json.dump(out, open(os.path.join(HERE, "s1", "control_I2.json"), "w"), indent=1)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def s2_rough():
    """Rough two-cap D_rec at I = 3 on the DMRG ground states of S1 (s1/psi_<chi>.pkl).  Run after the NO-GO gate on request,
to see where the absolute scale lands; the errors are NOT controlled (see RESULTS_I3.md, S1).

Scalar sector only.  For SO(5)-singlet states the rotation average is trivial, <i|Kbar|j> = <i|K_A|j>.
Ground-state basis (as s4_ope.py at I = 2, but uniform densities only): strings of
    X = sum_o c^dag X c,  Z = sum_o c^dag Z c,  Y = sum_o c^dag (iY) c      (up/dn Pauli matrices; the chain is in the x basis,
                                                                           so X is diagonal and Z, Y flip Zm = R)
applied to |0>:  R+: 1, X, XX, ZZ, YY, ZY;   R-: Z, Y, XZ, XY, ZZZ.   Each application is an MPO apply compressed to chi.
Caps (right end of the lat-P-T chain): top X_5 level = sites 32..39 (bond 32), hemisphere = sites 20..39 (bond 20).
K_cap = sum_k kappa_k |R_k><R_k| + kappa_f (1 - P_kept), |R_k> the GS right Schmidt states, kappa_k = -log p_k.
    <vi|K|vj> = A_ij + kappa_f (G_ij - B_ij),  A = sum_k kappa_k M^k,  B = sum_k M^k,  M^k_ij = <vi|(1 x |R_k><R_k|)|vj>.
Two floors: kappa_f = -log 1e-14 (3d/ED convention) and kappa_f = -log p_min (the smallest kept Schmidt value).
D_rec = w_top K_top + w_hemi K_hemi with (V, dA) weights; single-cap K/V reported alongside.
usage: python -B s2_rough.py chi1[:chi_b] chi2[:chi_b] ...   (chi_b = bond of the basis states, default chi)
       -> s2/rough_chi<chi>[_b<chi_b>].json/.npz

[research file: eb_drec/higher_d/i3/s2_rough.py]
    """
    import os, sys, json, time, pickle, resource
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/i3/s2_rough.py'))); HD = os.path.dirname(HERE)
    S4D = os.path.join(os.path.dirname(os.path.dirname(HD)), "s4d")
    sys.path.insert(0, S4D); sys.path.insert(0, HD)
    s4dmrg = globals()['s4dmrg']()   # was: import s4dmrg
    _capgeom_d = globals()['capgeom_d'](); geo, th_of_frac, weights = _capgeom_d.geo, _capgeom_d.th_of_frac, _capgeom_d.weights   # was: from capgeom_d import geo, th_of_frac, weights
    import tenpy.linalg.np_conserved as npc           # noqa: E402
    from tenpy.models.lattice import TrivialLattice   # noqa: E402
    from tenpy.models.model import CouplingModel      # noqa: E402
    from tenpy.networks.mps import MPSEnvironment     # noqa: E402

    OUT = os.path.join(HERE, "s2"); os.makedirs(OUT, exist_ok=True)
    HAD = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    PAULI = {"X": np.array([[0., 1.], [1., 0.]]), "Z": np.diag([1., -1.]), "Y": np.array([[0., 1.], [-1., 0.]])}
    FLV = {a: HAD @ m @ HAD for a, m in PAULI.items()}           # in the (+, -) basis of the chain
    BONDS = {"top": 32, "hemi": 20}
    BASIS = ["", "X", "XX", "ZZ", "YY", "ZY", "Z", "Y", "XZ", "XY", "ZZZ"]
    EXTRA = ["ZX", "ZXX", "ZYY", "ZZY"]                          # Z applied to the R+ strings (ZZZ, Z already in BASIS)
    FLOOR_ED = -np.log(1e-14)


    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


    def rparity(s):
        return (s.count("Z") + s.count("Y")) % 2


    def chain_setup(gs):
        d = pickle.load(open(os.path.join(S4D, "terms_i3A.pkl"), "rb")); orbs = d["bulk_orbs"]
        keys = s4dmrg.order_keys(orbs, None, "lat-P-T"); rank = {k: i for i, k in enumerate(sorted(set(keys)))}
        mode_m = [rank[k] for k in keys]; order = sorted(range(len(mode_m)), key=lambda k: (mode_m[k], k))
        pos = {k: i for i, k in enumerate(order)}
        for p, k in enumerate(order):                               # the pickled sites carry the charges of orbs[order[p]]
            o = orbs[k]; q = gs.sites[p].leg.to_qflat()[1].tolist()
            assert q == [1, int(round(2 * o["P"])), int(round(4 * o["T"])), o["f"]], (p, q, o)
        by = {}
        for k, o in enumerate(orbs):
            by.setdefault((o["P"], o["T"], tuple(o["a"])), {})[o["f"]] = pos[k]
        pairs = list(by.values()); assert len(pairs) == 20 and all(abs(p[0] - p[1]) == 1 for p in pairs)
        return pairs


    def density_mpo(lat, pairs, F):
        cm = CouplingModel(lat); li = lambda p: list(lat.mps2lat_idx(p))
        for pp in pairs:
            for t in (0, 1):
                for u in (0, 1):
                    c = F[t, u]
                    if abs(c) < 1e-15:
                        continue
                    if t == u:
                        cm.add_onsite_term(c, pp[t], "N")
                    else:
                        cm.add_local_term(c, [("Cd", li(pp[t])), ("C", li(pp[u]))])
        return cm.calc_H_MPO()


    def apply(mpo, psi, chi):
        phi = psi.copy()
        err = mpo.apply(phi, {"compression_method": "SVD", "trunc_params": {"chi_max": chi, "svd_min": 1e-10}})
        return phi, float(err.eps)


    def right_proj(gs, v):
        env = MPSEnvironment(gs, v)
        return {nm: env.get_RP(n - 1) for nm, n in BONDS.items()}


    def pair(vi, vj, Xi, Xj, f):
        """{cap: <vi|(1 x sum_k f[cap]_k |R_k><R_k|)|vj>} for weight vectors f[cap] on the GS right Schmidt states."""
        env = MPSEnvironment(vi, vj); nrm = vi.norm * vj.norm; out = {}
        for nm, n in BONDS.items():
            LP = env.get_LP(n); vals = []
            for fk in f[nm]:
                Y = npc.tensordot(Xi[nm].conj(), Xj[nm].scale_axis(fk, "vL*"), axes=("vL", "vL*"))
                Y = Y.scale_axis(vi.get_SL(n), "vL*").scale_axis(vj.get_SL(n), "vL")
                vals.append(nrm * npc.inner(Y, LP, axes=[["vL*", "vL"], ["vR*", "vR"]]))
            out[nm] = vals
        return out


    def rr(B, Mats, tol=1e-10):
        """Rayleigh-Ritz: eigenpairs of Mats in span(B) given the Gram matrix G = Mats['G']."""
        G = Mats["G"]; w, U = np.linalg.eigh(G); k = w > tol * w.max(); C = U[:, k] / np.sqrt(w[k])
        return C


    def analyse(sec, w2, Vc, floors):
        """Spectra and states for each scheme/floor.  sec[r] = dict(G, A_top, B_top, A_hemi, B_hemi)."""
        res = {}
        for fl_name, kf in floors.items():
            K = {r: {cap: s[f"A_{cap}"] + kf[cap] * (s["G"] - s[f"B_{cap}"]) for cap in BONDS} for r, s in sec.items()}
            for scheme in ("two-cap", "top only", "hemi only"):
                ev, vecs = {}, {}
                for r, s in sec.items():
                    C = rr(None, s)
                    if scheme == "two-cap":
                        D = w2[0] * K[r]["top"] + w2[1] * K[r]["hemi"]
                    elif scheme == "top only":
                        D = K[r]["top"] / Vc["top"]
                    else:
                        D = K[r]["hemi"] / Vc["hemi"]
                    Hm = C.T @ (0.5 * (D + D.T)) @ C; e, W = np.linalg.eigh(Hm)
                    ev[r], vecs[r] = e, C @ W
                vac = ev[0][0]
                res[f"{scheme} | {fl_name}"] = dict(vac=float(vac), Rplus=(ev[0] - vac).tolist(), Rminus=(ev[1] - vac).tolist(),
                                                    phi=float(ev[1][0] - vac), phi2=float(ev[0][1] - vac), phi3=float(ev[1][1] - vac),
                                                    vecs={r: vecs[r] for r in vecs})
        return res


    def main():
        runs = [(int(a.split(":")[0]), int(a.split(":")[1]) if ":" in a else int(a)) for a in sys.argv[1:]]
        vth = {"top": th_of_frac(0.2, 5), "hemi": th_of_frac(0.5, 5)}
        Vc = {c: geo(t, 5)["V"] for c, t in vth.items()}
        w2 = weights([vth["top"], vth["hemi"]], 5, ("V", "dA"))
        log(f"weights (V, dA): top {w2[0]:.4f}, hemi {w2[1]:.4f}; V_top {Vc['top']:.4f}, V_hemi {Vc['hemi']:.4f}")
        for chi, chib in runs:
            t0 = time.time(); tag = f"chi{chi}" + (f"_b{chib}" if chib != chi else "")
            gs = pickle.load(open(os.path.join(HERE, "s1", f"psi_{chi}.pkl"), "rb"))
            gs.canonical_form()
            pairs = chain_setup(gs)
            lat = TrivialLattice(gs.sites, bc_MPS="finite")
            mpo = {a: density_mpo(lat, pairs, FLV[a]) for a in FLV}
            log(f"chi={chi}, basis chi_b={chib}: GS loaded, MPO bond dims {[max(m.chi) for m in mpo.values()]}, gs norm {gs.norm:.6f}")
            st, terr = {"": gs}, {"": 0.0}
            for s in sorted(BASIS + EXTRA, key=len):
                if s == "":
                    continue
                st[s], terr[s] = apply(mpo[s[0]], st[s[1:]], chib)
                log(f"   {s:4s}: |v|^2 = {st[s].norm**2:.4e}, trunc {terr[s]:.1e}, max chi {max(st[s].chi)} ({time.time()-t0:.0f}s)")
            # GS Schmidt data at the cap bonds
            p = {}; f = {}
            for nm, n in BONDS.items():
                S2 = np.asarray(gs.get_SL(n), float) ** 2; S2 = S2 / S2.sum(); p[nm] = S2
                f[nm] = [-np.log(S2), np.ones_like(S2)]
            floors = {"floor 1e-14": {c: FLOOR_ED for c in BONDS}, "floor p_min": {c: float(-np.log(p[c].min())) for c in BONDS}}
            X = {s: right_proj(gs, st[s]) for s in BASIS}
            # checks on |0>: <0|K|0> = S_A, sum_k M^k = 1
            el = pair(gs, gs, X[""], X[""], f)
            chk = {nm: dict(K00=float(np.real(el[nm][0])), S_A=float(-np.sum(p[nm] * np.log(p[nm]))), B00=float(np.real(el[nm][1])))
                   for nm in BONDS}
            log(f"   check <0|K|0> = S_A: " + ", ".join(f"{nm} {c['K00']:.8f} vs {c['S_A']:.8f}, B00 {c['B00']:.10f}" for nm, c in chk.items()))
            sec = {}; imag = 0.0; wout = {}
            for r in (0, 1):
                ss = [s for s in BASIS if rparity(s) == r]; n = len(ss)
                M = {k: np.zeros((n, n)) for k in ("G", "A_top", "B_top", "A_hemi", "B_hemi")}
                for a in range(n):
                    for b in range(a, n):
                        va, vb = st[ss[a]], st[ss[b]]
                        ov = va.overlap(vb); el = pair(va, vb, X[ss[a]], X[ss[b]], f)
                        vals = {"G": ov, "A_top": el["top"][0], "B_top": el["top"][1], "A_hemi": el["hemi"][0], "B_hemi": el["hemi"][1]}
                        for k, v in vals.items():
                            imag = max(imag, abs(np.imag(v))); M[k][a, b] = M[k][b, a] = float(np.real(v))
                sec[r] = M; sec[r]["labels"] = ss
                for a, s in enumerate(ss):
                    wout[s] = {c: float(1 - M[f"B_{c}"][a, a] / M["G"][a, a]) for c in BONDS}
                log(f"   R{'+-'[r]} block ({n} strings) done ({time.time()-t0:.0f}s)")
            log("   weight outside the GS Schmidt span (top, hemi): " + ", ".join(f"{s or '1'} {w['top']:.1e}/{w['hemi']:.1e}" for s, w in wout.items()))
            # Z matrix elements <v_i (R-)| Z | v_j (R+)> via v_i . (Z v_j)
            Zv = {"": "Z", "X": "ZX", "XX": "ZXX", "ZZ": "ZZZ", "YY": "ZYY", "ZY": "ZZY"}
            Zm = np.array([[float(np.real(st[i].overlap(st[Zv[j]]))) for j in sec[0]["labels"]] for i in sec[1]["labels"]])
            res = analyse({r: {k: v for k, v in sec[r].items() if k != "labels"} for r in sec}, w2, Vc, floors)
            out = dict(chi=chi, chi_b=chib, weights=w2.tolist(), V=Vc, checks=chk, max_imag=imag, trunc=terr, w_out=wout,
                       labels={r: sec[r]["labels"] for r in sec}, floors={k: v for k, v in floors.items()}, time=time.time() - t0,
                       rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, results={})
            for name, r in res.items():
                v = r["vecs"]; v0, vp, vp2 = v[0][:, 0], v[1][:, 0], v[0][:, 1]
                z01 = float(vp @ Zm @ v0); z12 = float(vp @ Zm @ vp2)
                fz = abs(z12 / z01) if abs(z01) > 1e-14 else float("nan")
                out["results"][name] = {k: r[k] for k in ("vac", "phi", "phi2", "phi3", "Rplus", "Rminus")}
                out["results"][name].update(phi2_over_phi=r["phi2"] / r["phi"], phi3_over_phi=r["phi3"] / r["phi"], f_ppp2=fz)
            # "input vacuum" variant of the two-cap scheme is not needed for the scale; the json keeps all matrices
            np.savez(os.path.join(OUT, f"rough_{tag}.npz"), Zm=Zm, **{f"{k}_R{r}": sec[r][k] for r in sec for k in sec[r] if k != "labels"})
            json.dump(out, open(os.path.join(OUT, f"rough_{tag}.json"), "w"), indent=1, default=float)
            for name, r in out["results"].items():
                log(f"   {name:24s}: phi {r['phi']:.4f}  phi2/phi {r['phi2_over_phi']:.3f}  phi3/phi {r['phi3_over_phi']:.3f}  f_ppp2 {r['f_ppp2']:.3f}")
            log(f"chi={chi} done ({time.time()-t0:.0f}s, peak RSS {out['rss_gb']:.2f} GB, max imag {imag:.1e})")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s2_report():
    """Tables from s2/rough_*.json (s2_rough.py).  usage: python -B s2_report.py

[research file: eb_drec/higher_d/i3/s2_report.py]
    """
    import os, glob, json

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/i3/s2_report.py')))
    FREE = dict(phi=1.5, phi2_over_phi=2.0, phi3_over_phi=3.0, f_ppp2=2 ** 0.5)


    def main():
        runs = []
        for fn in glob.glob(os.path.join(HERE, "s2", "rough_chi*.json")):
            r = json.load(open(fn)); r.setdefault("chi_b", r["chi"]); runs.append(r)
        runs.sort(key=lambda r: (r["chi"], r["chi_b"]))
        for scheme in ("two-cap", "top only", "hemi only"):
            print(f"\n{scheme}:\n\n| chi | chi_b | floor | Delta_phi (raw) | phi^2/phi | phi^3/phi | f_phi phi phi^2 |\n|---|---|---|---|---|---|---|")
            for r in runs:
                for fl in ("floor 1e-14", "floor p_min"):
                    x = r["results"][f"{scheme} | {fl}"]
                    print(f"| {r['chi']} | {r['chi_b']} | {fl[6:]} | {x['phi']:.4f} | {x['phi2_over_phi']:.3f} | {x['phi3_over_phi']:.3f} | {x['f_ppp2']:.3f} |")
            print(f"| free | | | {FREE['phi']} | {FREE['phi2_over_phi']} | {FREE['phi3_over_phi']} | {FREE['f_ppp2']:.3f} |")
        print("\nbasis-state truncation (max over strings) and hemisphere weight outside the GS Schmidt span (max over strings):\n")
        print("| chi | chi_b | max trunc | max w_out hemi | w_out hemi for Z, ZZ, ZZZ |\n|---|---|---|---|---|")
        for r in runs:
            wo = r["w_out"]
            print(f"| {r['chi']} | {r['chi_b']} | {max(r['trunc'].values()):.1e} | {max(w['hemi'] for w in wo.values()):.1e} | "
                  f"{wo['Z']['hemi']:.1e}, {wo['ZZ']['hemi']:.1e}, {wo['ZZZ']['hemi']:.1e} |")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def s2_control_I2_basis():
    """I = 2 control for s2_rough.py: how much of 0, phi, phi^2, phi^3 does the uniform-density string basis used at I = 3
capture, and what does it do to the single-cap D_rec numbers?  (Exact diagonalization; reuses ../s4_ope.py and
../s4_drec.py without modifying them.)
Bases: "uniform" = 1, X, XX, ZZ, YY, ZY | Z, Y, XZ, XY, ZZZ  (strings of n^a_00 on |0>, exactly as at I = 3);
       "H16"     = the 16 lowest singlet H eigenstates per R sector (the converged reference of s4_ope.py).
usage: python3 -B s2_control_I2_basis.py   -> s2/control_I2_basis.json

[research file: eb_drec/higher_d/i3/s2_control_I2_basis.py]
    """
    import os, sys, json, time
    import numpy as np
    import scipy.sparse as sp

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/higher_d/i3/s2_control_I2_basis.py'))); HD = os.path.dirname(HERE); sys.path.insert(0, HD)
    _s4_ope = globals()['s4_ope'](); FuzzyS4, build_H, full_basis, spinflip, one_body, geo, th_of_frac, FL = _s4_ope.FuzzyS4, _s4_ope.build_H, _s4_ope.full_basis, _s4_ope.spinflip, _s4_ope.one_body, _s4_ope.geo, _s4_ope.th_of_frac, _s4_ope.FL   # was: from s4_ope import FuzzyS4, build_H, full_basis, spinflip, one_body, geo, th_of_frac, FL

    STR = {1: ["", "X", "XX", "ZZ", "YY", "ZY"], -1: ["Z", "Y", "XZ", "XY", "ZZZ"]}


    def main():
        t0 = time.time(); I = 2
        fs = FuzzyS4(I)
        lev0 = np.array([a[0] + a[2] for a in fs.mons]); perm = np.argsort(-lev0, kind="stable")
        fs.mons = tuple(fs.mons[p] for p in perm); fs.w = fs.w[perm]; fs.reps = [R[np.ix_(perm, perm)] for R in fs.reps]
        lev = lev0[perm]; ncap = int(np.sum(lev == I))
        chs = {(round(c["c2"]), c["parity"]): c for c in fs.pair_channels()}
        V = fs.interaction_tensor([(chs[(16, 1)], 1.0), (chs[(12, -1)], 0.011), (chs[(6, -1)], 1.6)])
        st0, ix0 = fs.basis(); st0 = np.asarray(st0, dtype=np.int64)
        E, Vec = np.linalg.eigh(build_H(fs, V, 5.366, st0, ix0, inter_flavor=True).toarray())
        stF, _ = full_basis(fs, fs.d); stF = np.asarray(stF, dtype=np.int64); emb = np.searchsorted(stF, st0)
        Emb = sp.csr_matrix((np.ones(len(st0)), (emb, np.arange(len(st0)))), shape=(len(stF), len(st0)))
        G = [one_body(R, FL["0"], stF) for R in fs.reps]; GE = [g @ Emb for g in G]
        C0 = sum(fs.Ginv[A, B] * (Emb.T @ (G[A] @ GE[B])) for A in range(10) for B in range(10) if fs.Ginv[A, B] != 0.0) * fs.cas_scale
        c2 = np.einsum("ij,ij->j", Vec, C0 @ Vec); Rop = spinflip(fs, st0, ix0); rr = np.einsum("ij,ij->j", Vec, Rop @ Vec)
        sing = np.abs(c2) < 1e-6
        iH = {r: np.nonzero(sing & (np.sign(rr) == r))[0] for r in (1, -1)}
        print(f"H done ({time.time()-t0:.0f}s)", flush=True)
        ncm = 2 * ncap; mask = np.int64((1 << ncm) - 1)
        cap0 = (st0 & mask).astype(int); rest0 = st0 >> ncm; _, ridx = np.unique(rest0, return_inverse=True); nr = int(ridx.max()) + 1
        Psi = np.zeros((1 << ncm, nr)); Psi[cap0, ridx] = Vec[:, 0]
        p, Ur = np.linalg.eigh(Psi @ Psi.T); K = (Ur * (-np.log(np.clip(p, 1e-14, None)))) @ Ur.T

        def applyK(v):
            Vm = np.zeros((1 << ncm, nr)); Vm[cap0, ridx] = v; return (K @ Vm)[cap0, ridx]

        Vcap = geo(th_of_frac(ncap / fs.d, 5), 5)["V"]
        n00 = {a: one_body(np.eye(fs.d), FL[a.lower()], st0) for a in ("X", "Y", "Z")}   # weight-preserving: stay in st0
        psi0 = Vec[:, 0]
        vec = {"": psi0}
        for s in sorted(set(sum(STR.values(), [])), key=len):
            if s:
                vec[s] = n00[s[0]] @ vec[s[1:]]
        Zop = n00["Z"]

        def basis(vs, r):
            B = np.stack(vs, 1); B = 0.5 * (B + r * (Rop @ B))
            U, s, _ = np.linalg.svd(B, full_matrices=False); return U[:, s > 1e-8 * s.max()]

        Hst = dict(v0=Vec[:, iH[1][0]], vp=Vec[:, iH[-1][0]], vp2=Vec[:, iH[1][1]], vp3=Vec[:, iH[-1][1]])
        out = {}
        for name, Bs in (("uniform", {r: basis([vec[s] for s in STR[r]], r) for r in (1, -1)}),
                         ("H16", {r: Vec[:, iH[r][:16]] for r in (1, -1)})):
            ev, W = {}, {}
            for r, B in Bs.items():
                KB = np.stack([applyK(B[:, k]) for k in range(B.shape[1])], 1); Kb = B.T @ KB
                e, U = np.linalg.eigh(0.5 * (Kb + Kb.T) / Vcap); ev[r], W[r] = e, B @ U
            vac = ev[1][0]; v0, vp, vp2, vp3 = W[1][:, 0], W[-1][:, 0], W[1][:, 1], W[-1][:, 1]
            cap = {k: float(np.sum((Bs[1 if k in ("v0", "vp2") else -1].T @ Hst[k]) ** 2)) for k in Hst}
            F = {k: float((v @ Hst[k]) ** 2) for k, v in dict(v0=v0, vp=vp, vp2=vp2, vp3=vp3).items()}
            out[name] = dict(dims={str(r): int(B.shape[1]) for r, B in Bs.items()}, capture_H=cap, F=F,
                             phi=float(ev[-1][0] - vac), phi2_over_phi=float((ev[1][1] - vac) / (ev[-1][0] - vac)),
                             phi3_over_phi=float((ev[-1][1] - vac) / (ev[-1][0] - vac)),
                             f_ppp2=float(abs((vp @ (Zop @ vp2)) / (vp @ (Zop @ v0)))))
            print(name, json.dumps(out[name]), flush=True)
        json.dump(out, open(os.path.join(HERE, "s2", "control_I2_basis.json"), "w"), indent=1)
        print(f"done ({time.time()-t0:.0f}s)")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def make_s4_tables_v2():
    """5D tables of export_2026-12-02/main.tex from the saved runs in ../../higher_d/ (2026-12-03 version).

Differences from make_s4_tables.py: one field for every free-scalar table (default the Lee-Naskar point h* = 5.454,
where (E_Phi - E_0)/(E_dPhi - E_Phi) = 3/2 in H), the three-density ground-state trial space (s4_ope_full.py with
S4_THREE=1, which holds Phi^3_H), the descendant check of s4_desc.py, the fibre multiplets of s4_drec_fibre.py, and
the Yang-Lee rows at lambda_EP/3, 2 lambda_EP/3, the tower point and 3.2.
Writes tab_s4_{main,spectrum,ope,yl}_v2.tex (tabular bodies, inlined by hand into main.tex) and prints the numbers
quoted in the text.
usage: python3 make_s4_tables_v2.py [suffix]      (suffix "_hx5.454" by default; "" for the old h = 5.366 runs)

[research file: eb_drec/prl/two_column_letter/make_s4_tables_v2.py]
    """
    import json, os, sys
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/prl/two_column_letter/make_s4_tables_v2.py'))); HD = os.path.join(HERE, "..", "..", "higher_d")

    def main():
        SUF = sys.argv[1] if len(sys.argv) > 1 else "_hx5.454"
        J = lambda name: json.load(open(os.path.join(HD, name)))
        d = J(f"s4_drec_I2{SUF}.json")["floors"]["1e-14"]
        o = J(f"s4_ope_I2_base_three{SUF}.json")
        q = J(f"s4_desc_I2{SUF}.json")["desc"]
        fpath = os.path.join(HD, f"s4_drec_I2_fibre{SUF}.json")
        fb = json.load(open(fpath))["floors"]["1e-14"] if os.path.exists(fpath) else None

        # --- calibration d Phi - Phi = 1 in each column
        aH = 1.0 / (d["(0,1)-"]["E_H"][0] - d["(0,0)-"]["E_H"][0])
        aR = 1.0 / (d["(0,1)-"]["D_rec"][0] - d["(0,0)-"]["D_rec"][0])
        print(f"[{SUF or 'h=5.366'}] H criterion (E_Phi-E_0)/(E_dPhi-E_Phi) = {aH * d['(0,0)-']['E_H'][0]:.4f}; "
              f"uncalibrated D_rec gap dPhi - Phi = {1 / aR:.3f}; H gap = {1 / aH:.4f}")

        # --- Table II (main text): odd-density estimators and scalar ratios
        H, rec, vac = o["H"], o["D_rec[gs basis]"], o["  vac=|0> [gs basis]"]
        EH = lambda sec, k: d[sec]["E_H"][k]
        hr2, hr3 = EH("(0,0)+", 1) / EH("(0,0)-", 0), EH("(0,0)-", 1) / EH("(0,0)-", 0)
        L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Ratio & Free & $H$ & $\Drec$ & $\Drec$, input $|0\rangle$ \\", r"\midrule",
             rf"$|f_{{\Phi\Phi\Phi^2}}|$ & 1.414 & {abs(H['f_ppp2']):.3f} & {abs(rec['f_ppp2']):.3f} & {abs(vac['f_ppp2']):.3f} \\",
             rf"$|f_{{\Phi\Phi^2\Phi^3}}|$ & 1.732 & {abs(H['f_pp2p3[z]']):.3f} & {abs(rec['f_pp2p3[z]']):.3f} & {abs(vac['f_pp2p3[z]']):.3f} \\",
             rf"$\Delta_{{\Phi^2}}/\Delta_\Phi$ & 2 & {hr2:.2f} & {rec['phi2/phi']:.2f} & {vac['phi2/phi']:.2f} \\",
             rf"$\Delta_{{\Phi^3}}/\Delta_\Phi$ & 3 & {hr3:.2f} & {rec['phi3/phi']:.2f} & {vac['phi3/phi']:.2f} \\",
             r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(HERE, "tab_s4_main_v2.tex"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
        print("fidelities rec  :", {k: round(v, 3) for k, v in rec["F"].items()})
        print("fidelities vac  :", {k: round(v, 3) for k, v in vac["F"].items()})
        print("trial space dims:", o["gs_basis_dims"], " capture:", {k: round(v, 6) for k, v in o["capture_H_in_gs"].items()})
        if "D_rec[all singlets]" in o:
            a = o["D_rec[all singlets]"]
            print("all singlets    :", {k: round(abs(a[k]), 4) for k in ("f_ppp2", "f_pp2p3[z]", "f_ppp2[x]", "f_p2p2p2")},
                  {k: round(v, 3) for k, v in a["F"].items()}, round(a["phi2/phi"], 3), round(a["phi3/phi"], 3))

        # --- Table XIV: spectrum, with the descendant check and the fibre multiplets
        FL = {"(0,1)-": q["phi->dphi"], "(0,1)+": q["phi2->dphi2"], "(0,2)-": q["dphi->ddphi"]}
        rows = [(r"$\Phi$", "(0,0)-", 0, "1.5"), (r"$\partial\Phi$", "(0,1)-", 0, "2.5"), (r"$\Phi^2$", "(0,0)+", 1, "3"),
                (r"$\partial^2\Phi$", "(0,2)-", 0, "3.5"), (r"$\partial\Phi^2$", "(0,1)+", 0, "4"), (r"$\Phi^3$", "(0,0)-", 1, "4.5"),
                (r"$\Phi^4$", "(0,0)+", 3, "6")]
        L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r"State & Free & $H$ & $\Drec$ & $F_\alpha$ & $F_\Lambda$ \\", r"\midrule"]
        for lab, sec, k, free in rows:
            s = d[sec]; ov = np.array(s["overlap2"]); fl = f"{FL[sec]['F_to_lowest_rec']:.3f}" if (sec in FL and k == 0) else "--"
            L.append(f"{lab} & {free} & {aH * s['E_H'][k]:.2f} & {aR * s['D_rec'][k]:.2f} & {np.max(ov[:, k]):.3f} & {fl} \\\\")
        if fb is not None:
            bH = 1.0 / (fb["(0,1)-"]["E_H"][0] - fb["(0,0)-"]["E_H"][0]); bR = 1.0 / (fb["(0,1)-"]["D_rec"][0] - fb["(0,0)-"]["D_rec"][0])
            print(f"fibre run calibration matches: H {bH / aH:.6f}, D_rec {bR / aR:.6f}")
            L.append(r"\midrule")
            for rep in ("(2,0)", "(2,1)", "(4,0)"):
                s = fb[rep + "-"]; ov = np.array(s["overlap2"])
                L.append(f"Fiber ${rep}$ & -- & {bH * s['E_H'][0]:.2f} & {bR * s['D_rec'][0]:.2f} & {np.max(ov[:, 0]):.3f} & -- \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(HERE, "tab_s4_spectrum_v2.tex"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
        t = q["dphi2->(0,2)+"]
        print("descendant weights on H:", {k: [round(x, 3) for x in v["weights_on_H"]] for k, v in q.items()})
        print("(0,2)+ H levels (units of dPhi-Phi):", [round(aH * e, 3) for e in d["(0,2)+"]["E_H"][:5]],
              " T_proj:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t["T_proj"].items()} if isinstance(t["T_proj"], dict) else t["T_proj"])

        # --- Table XV: even-density estimators
        f2 = lambda x: f"{abs(x):.2f}"
        L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Ratio & Free & $H$ & $\Drec$ & $\Drec$, input $|0\rangle$ \\", r"\midrule",
             rf"$|f^{{(x)}}_{{\Phi\Phi\Phi^2}}|$ & 1.414 & {f2(H['f_ppp2[x]'])} & {f2(rec['f_ppp2[x]'])} & {f2(vac['f_ppp2[x]'])} \\",
             rf"$|f_{{\Phi^2\Phi^2\Phi^2}}|$ & 2.828 & {f2(H['f_p2p2p2'])} & {f2(rec['f_p2p2p2'])} & {f2(vac['f_p2p2p2'])} \\",
             r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(HERE, "tab_s4_ope_v2.tex"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

        # --- Table XVI: Yang-Lee
        y = J("s4_yl_I2.json"); V = "tail1e-10_cut0.0001_vacrec"
        L = [r"\begin{tabular}{@{}r|rr|rr|rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c|}{Gap ratio} & \multicolumn{2}{c|}{$|f_{\phi\phi\phi}|$, $n^z_{00}$} & \multicolumn{2}{c}{$|f_{\phi\phi\phi}|$, $n^x_{00}$} \\",
             r"$\lambda$ & $H$ & $\Drec$ & $H$ & $\Drec$ & $H$ & $\Drec$ \\", r"\midrule"]
        for key, lab in (("1.1633", "1.163"), ("2.3267", "2.327"), ("2.6974", "2.697"), ("3.2000", "3.2")):
            r = y[key]; v = r["variants"][V]
            L.append(f"{lab} & {r['H']['gap_ratios'][0]:.3f} & {v['gap_ratios'][0]:.3f} & {r['H']['C']['z'][0]:.3f} & {v['C']['z'][0]:.3f} & "
                     f"{r['H']['C']['x'][0]:.3f} & {v['C']['x'][0]:.3f} \\\\")
            print(f"  YL {lab}: rec/H gap {v['gap_ratios'][0] / r['H']['gap_ratios'][0] - 1:+.3f}, z {v['C']['z'][0] / r['H']['C']['z'][0] - 1:+.3f}, "
                  f"x {v['C']['x'][0] / r['H']['C']['x'][0] - 1:+.3f}, F {[round(x, 3) for x in v['F']]}")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(HERE, "tab_s4_yl_v2.tex"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


STEPS = {'run_i2': run_i2,
         's4flow': s4flow,
         'qian_sign_test': qian_sign_test,
         'qian_fit': qian_fit,
         'yl_norm': yl_norm,
         'capgeom_d': capgeom_d,
         's4_drec': s4_drec,
         's4_drec_report': s4_drec_report,
         's4_ope': s4_ope,
         's4_ope_full': s4_ope_full,
         's4_desc': s4_desc,
         's4_drec_fibre': s4_drec_fibre,
         's4_kernel_diag': s4_kernel_diag,
         's4_charge_test': s4_charge_test,
         's4_yl': s4_yl,
         'intra_model': intra_model,
         'compare_intra': compare_intra,
         'compare_yl_intra': compare_yl_intra,
         'verify_intra': verify_intra,
         'control_3d_singlecap': control_3d_singlecap,
         'rs_3d': rs_3d,
         'caps': caps,
         'hemi': hemi,
         'soft_runs': soft_runs,
         'soft_single': soft_single,
         'checks': checks,
         's1_report': s1_report,
         's1_gate': s1_gate,
         's1_control_I2': s1_control_I2,
         's2_rough': s2_rough,
         's2_report': s2_report,
         's2_control_I2_basis': s2_control_I2_basis,
         'make_s4_tables_v2': make_s4_tables_v2}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
