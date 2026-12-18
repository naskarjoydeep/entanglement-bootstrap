"""DMRG (TeNPy 0.10) for the fuzzy-sphere models, and the reconstruction from an MPS ground state.

Orbitals are ordered from the south pole, two fermion modes (or F flavour modes) per orbital, so the cap of the l
southernmost orbitals is the left half of the chain at bond 2l (Ising) or F l. Its modular Hamiltonian comes from the
Schmidt spectrum at that bond. A rotation maps it to the northern cap of the same size, and the rotation average
cannot tell the two apart.

Sections: the DMRG model and runner (dmrg_twist, dmrg_jobs, test_dmrg_ising, from the defect project, used here
untwisted); the Ising reconstruction from an MPS (mps_drec), its hemisphere dipole (mps_dipole) and the Hamiltonian
comparison states (hdmrg_ope); the O(N), free-scalar and Potts reconstruction from an MPS (mps_on), and the
complement cap that scheme F adds to it (fm_on_mps).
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
def dmrg_twist():
    """DMRG (TeNPy 0.10) for the fuzzy-sphere monodromy defects.

One fermion mode per chain site, sites ordered by orbital angular momentum m (so momentum-conserving
interactions are as local as they can be). Conserved U(1) charges per mode are passed in, and TeNPy
blocks the MPS by them, so each run targets one (N_e, L_z, flavour-charge) sector and DMRG returns the
lowest state there. The Hamiltonian terms come unchanged from the ED builders (twist.py / o2twist.py),
so the ED spectra validate this code directly.

[research file: twist/dmrg_twist.py]
    """
    import numpy as np
    import tenpy.linalg.np_conserved as npc
    from tenpy.networks.site import Site
    from tenpy.networks.mps import MPS
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.algorithms import dmrg


    def fermion_site(charges, names, mods=None):
        """Single fermion mode; |1> carries `charges` under the charges `names` (mod 1 = U(1), 2 = Z2)."""
        chinfo = npc.ChargeInfo(mods or [1] * len(names), names)
        leg = npc.LegCharge.from_qflat(chinfo, [[0] * len(names), list(charges)])
        C = np.array([[0., 1.], [0., 0.]])
        Cd = C.T.copy()
        Nn = np.diag([0., 1.])
        JW = np.diag([1., -1.])
        site = Site(leg, ['empty', 'full'], C=C, Cd=Cd, N=Nn, JW=JW)
        site.need_JW_string |= {'C', 'Cd'}
        return site


    def build_model(mode_m, mode_charges, charge_names, terms, onsite, mods=None):
        """mode_m[k]: angular momentum of ED mode k; terms: (k1,k2,k3,k4,v) for c+_k1 c+_k2 c_k3 c_k4;
        onsite[k]: coefficient of n_k.  Returns (model, order) with order[pos] = ED mode index."""
        order = sorted(range(len(mode_m)), key=lambda k: (mode_m[k], k))
        pos = {k: i for i, k in enumerate(order)}
        sites = [fermion_site(mode_charges[k], charge_names, mods) for k in order]
        from tenpy.models.lattice import TrivialLattice
        lat = TrivialLattice(sites, bc_MPS='finite')
        model = CouplingModel(lat)
        li = lambda p: list(lat.mps2lat_idx(p))
        for (k1, k2, k3, k4, v) in terms:           # add_local_term handles JW strings and reordering
            model.add_local_term(v, [('Cd', li(pos[k1])), ('Cd', li(pos[k2])),
                                     ('C', li(pos[k3])), ('C', li(pos[k4]))])
        for k, v in enumerate(onsite):
            if v != 0:
                model.add_onsite_term(v, pos[k], 'N')
        H = model.calc_H_MPO()
        return MPOModel(lat, H), order


    def product_state(order, occupied_modes):
        return ['full' if k in occupied_modes else 'empty' for k in order]


    def run_dmrg(model, order, occupied_modes, chi_max=400, sweeps=12, svd_min=1e-10, verbose=0,
                 orthogonal_to=None):
        """Lowest state in the sector of `occupied_modes`; with orthogonal_to=[psi0, ...] the lowest state
        orthogonal to those (excited states within the same sector)."""
        psi = MPS.from_product_state(model.lat.mps_sites(), product_state(order, set(occupied_modes)),
                                     bc='finite')
        params = {'mixer': True, 'max_E_err': 1e-9, 'max_S_err': 1e-6, 'min_sweeps': 4,
                  'max_sweeps': sweeps, 'trunc_params': {'chi_max': chi_max, 'svd_min': svd_min},
                  'chi_list': {0: min(64, chi_max), 2: min(160, chi_max), 4: chi_max},
                  'combine': True}
        eng = dmrg.TwoSiteDMRGEngine(psi, model, params, orthogonal_to=orthogonal_to or [])
        E, psi = eng.run()
        return E, psi, eng


    def compress_mpo(H, rel_tol=1e-12):
        """SVD compression of a finite MPO, dropping singular values < rel_tol * max on each bond (numerically
        lossless at rel_tol = 1e-12, but a truncation, not an exact algebraic compression).

        Left-to-right QR puts the MPO in left-canonical form (Frobenius norm), then a right-to-left SVD
        truncates.  The finite-state-machine identity indices are lost on interior bonds (IdL/IdR = None
        there); TeNPy's DensityMatrixMixer handles that case.
        """
        from tenpy.networks.mpo import MPO
        Ws = [W.copy() for W in H._W]
        L = len(Ws)
        # project the boundary bonds onto their boundary states (TeNPy keeps dim 2 there: IdL and IdR)
        m0 = np.zeros(Ws[0].get_leg('wL').ind_len, bool); m0[H.IdL[0]] = True
        Ws[0].iproject(m0, 'wL')
        mL = np.zeros(Ws[-1].get_leg('wR').ind_len, bool); mL[H.IdR[L]] = True
        Ws[-1].iproject(mL, 'wR')
        for i in range(L - 1):
            W = Ws[i].combine_legs([['wL', 'p', 'p*'], ['wR']], qconj=[+1, -1])
            Q, R = npc.qr(W, inner_labels=['wR', 'wL'])
            Ws[i] = Q.split_legs([0]).itranspose(['wL', 'wR', 'p', 'p*'])
            R = R.split_legs([1])
            Ws[i + 1] = npc.tensordot(R, Ws[i + 1], axes=('wR', 'wL')).itranspose(['wL', 'wR', 'p', 'p*'])
        for i in range(L - 1, 0, -1):
            W = Ws[i].combine_legs([['wL'], ['wR', 'p', 'p*']], qconj=[+1, -1])
            U, S, VH = npc.svd(W, inner_labels=['wR', 'wL'])
            keep = S > rel_tol * S.max()
            U.iproject(keep, 'wR')
            VH.iproject(keep, 'wL')
            S = S[keep]
            Ws[i] = VH.split_legs([1]).itranspose(['wL', 'wR', 'p', 'p*'])
            US = U.scale_axis(S, 'wR').split_legs([0])
            Ws[i - 1] = npc.tensordot(Ws[i - 1], US, axes=('wR', 'wL')).itranspose(['wL', 'wR', 'p', 'p*'])
        return MPO(H.sites, Ws, bc='finite', IdL=[0] + [None] * L, IdR=[None] * L + [0])
    return namespace(locals(), globals())


@section
def test_dmrg_ising():
    """Validate TeNPy DMRG against ED for the Ising twist defect (and the untwisted bulk).

[research file: twist/test_dmrg_ising.py]
    """
    import sys, time
    import numpy as np
    _twist = fuzzy.twist(); couplings_for, orbital_ms, interaction_terms, TwistBasis, build_H_fast = _twist.couplings_for, _twist.orbital_ms, _twist.interaction_terms, _twist.TwistBasis, _twist.build_H_fast   # was: from twist import couplings_for, orbital_ms, interaction_terms, TwistBasis, build_H_fast
    _dmrg_twist = globals()['dmrg_twist'](); build_model, run_dmrg = _dmrg_twist.build_model, _dmrg_twist.run_dmrg   # was: from dmrg_twist import build_model, run_dmrg
    import scipy.sparse.linalg as sla

    def ising_setup(N, twisted, h=3.16):
        G0, G1, _ = couplings_for(N, 4.75, 1.0)
        mp, mm = orbital_ms(N, False), orbital_ms(N, twisted)
        mode_m = list(mp) + list(mm)
        charges = [(1, int(round(2 * m)), 0) for m in mp] + [(1, int(round(2 * m)), 1) for m in mm]
        terms = interaction_terms(N, twisted, G0, G1)
        onsite = [-h] * len(mp) + [+h] * len(mm)
        return mode_m, charges, terms, onsite, len(mp)

    def occupied_for(N, twisted, twoLz, z2):
        """Product state in the target sector: fill all + orbitals, then move electrons to - orbitals."""
        s = (N - 1) / 2
        mp, mm = orbital_ms(N, False), orbital_ms(N, twisted)
        occ = set(range(len(mp)))
        if z2 == -1:
            # move one electron from + orbital a to - orbital b with 2(m_b - m_a) = twoLz
            for a, ma in enumerate(mp):
                for b, mb in enumerate(mm):
                    if int(round(2 * (mb - ma))) == twoLz:
                        return (occ - {a}) | {len(mp) + b}
        else:
            if twoLz == 0:
                return occ
            # hop one + electron to ... need a free + orbital: use two - electrons instead
            for a1, ma1 in enumerate(mp):
                for a2, ma2 in enumerate(mp):
                    if a2 <= a1: continue
                    for b1, mb1 in enumerate(mm):
                        for b2, mb2 in enumerate(mm):
                            if b2 <= b1: continue
                            if int(round(2 * (mb1 + mb2 - ma1 - ma2))) == twoLz:
                                return (occ - {a1, a2}) | {len(mp) + b1, len(mp) + b2}
        raise ValueError

    def main():
        N = int(sys.argv[1]); chi = int(sys.argv[2])
        for twisted, sectors in ((True, [(0, 1), (1, -1), (2, 1)]), (False, [(0, 1), (4, 1)])):
            mode_m, charges, terms, onsite, npl = ising_setup(N, twisted)
            t0 = time.time()
            model, order = build_model(mode_m, charges, ['N', '2Lz', 'Z2'], terms, onsite, mods=[1, 1, 2])
            chiH = max(model.H_MPO.chi)
            print(f"N={N} twisted={twisted}: {len(terms)} terms, MPO chi_max={chiH}, build {time.time()-t0:.1f}s", flush=True)
            for (tl, z2) in sectors:
                t1 = time.time()
                E, psi, eng = run_dmrg(model, order, occupied_for(N, twisted, tl, z2), chi_max=chi)
                b = TwistBasis(N, twisted, tl, z2)
                H = build_H_fast(b, terms, 3.16)
                Eed = sla.eigsh(H, k=1, which='SA', tol=1e-12)[0][0] if b.dim > 2000 else np.linalg.eigvalsh(H.toarray())[0]
                print(f"   (2Lz={tl}, Z2={z2:+d}): DMRG E={E:.8f}  ED E={Eed:.8f}  diff={E-Eed:.2e}  "
                      f"chi={max(psi.chi)}  ({time.time()-t1:.1f}s)", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def dmrg_jobs():
    """Parallel DMRG jobs for the fuzzy-sphere monodromy defects (Ising twist and O(2) at angle alpha).

A job = lowest state in one symmetry sector. Results go to dmrg_results/<name>.json.
usage:  python dmrg_jobs.py <jobfile.json> <nworkers> <threads_per_worker>

[research file: twist/dmrg_jobs.py]
    """
    import os, sys, json, time, subprocess
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('twist/dmrg_jobs.py')))
    OUT = os.path.join(HERE, 'dmrg_results')


    def job_name(j):
        if j['kind'] in ('ising', 'o2'):
            return f"{j['kind']}_N{j['N']}_a{j['alpha']}_s{j['sector'][0]}_{j['sector'][1]}_chi{j['chi']}"
        q, K, par = j['sector']                       # O(N) models of onmodel.py: [pair charges, K, parities]
        flat = '_'.join(str(x) for x in list(q) + [K] + list(par))
        return f"{j['kind']}_N{j['N']}_a{j['alpha']}_s{flat}_chi{j['chi']}"


    # ------------------------------------------------------------------------------------------------
    def ising_problem(N, alpha, sector):
        _twist = fuzzy.twist(); couplings_for, orbital_ms, interaction_terms = _twist.couplings_for, _twist.orbital_ms, _twist.interaction_terms   # was: from twist import couplings_for, orbital_ms, interaction_terms
        twisted = alpha != 0
        h = 3.16
        G0, G1, _ = couplings_for(N, 4.75, 1.0)
        mp, mm = orbital_ms(N, False), orbital_ms(N, twisted)
        mode_m = list(mp) + list(mm)
        charges = [(1, int(round(2 * m)), 0) for m in mp] + [(1, int(round(2 * m)), 1) for m in mm]
        terms = interaction_terms(N, twisted, G0, G1)
        onsite = [-h] * len(mp) + [+h] * len(mm)
        _test_dmrg_ising = globals()['test_dmrg_ising'](); occupied_for = _test_dmrg_ising.occupied_for   # was: from test_dmrg_ising import occupied_for
        occ = occupied_for(N, twisted, sector[0], sector[1])
        return mode_m, charges, ['N', '2Lz', 'Z2'], [1, 1, 2], terms, onsite, occ


    def o2_problem(N, alpha, sector, D):
        _twist = fuzzy.twist(); couplings_for = _twist.couplings_for   # was: from twist import couplings_for
        from o2twist import orbitals, build_terms
        G0, G1, _ = couplings_for(N, 4.0, 1.0)
        orb = orbitals(N, alpha)
        tw = 1 if alpha != 0 else 0
        off = [0, len(orb[0]), len(orb[0]) + len(orb[1])]
        mode_m, charges = [], []
        Qf = [+1, 0, -1]
        for f in range(3):
            for j, m in enumerate(orb[f]):
                mode_m.append(m)
                charges.append((1, j + (tw if f == 2 else 0), Qf[f]))
        two, U = build_terms(N, alpha, G0, G1)
        onsite = []
        for f in range(3):
            for j in range(len(orb[f])):
                onsite.append(U[f][j] + (D if f != 1 else 0.0))
        # product state: all electrons in flavour 0 (Q=0, K=0); then promote to reach (Q, K)
        Q, K = sector
        s = (N - 1) / 2
        base = [off[1] + j for j in range(N)]                 # flavour-0 modes, all filled
        Kc = lambda occ: sum(charges[k][1] for k in occ) - int(round(s * N))
        Qc = lambda occ: sum(charges[k][2] for k in occ)
        occ0 = set(base)
        cands = [occ0]
        # single promotions 0 -> +1 or 0 -> -1, and pair promotions
        f_modes = {f: [off[f] + j for j in range(len(orb[f]))] for f in range(3)}
        import itertools
        for a in base:
            for f in (0, 2):
                for b in f_modes[f]:
                    cands.append((occ0 - {a}) | {b})
        for a1, a2 in itertools.combinations(base, 2):
            for b1 in f_modes[0]:
                for b2 in f_modes[2]:
                    cands.append((occ0 - {a1, a2}) | {b1, b2})
            for b1, b2 in itertools.combinations(f_modes[0], 2):
                cands.append((occ0 - {a1, a2}) | {b1, b2})
        occ = next(c for c in cands if Qc(c) == Q and Kc(c) == K)
        return mode_m, charges, ['N', 'K', 'Q'], [1, 1, 1], two, onsite, occ


    def on_problem(name, N, alpha, sector, h):
        """O(N) models of onmodel.py (configs in run_on_defect.CONFIGS); sector = [pair charges, K, parities]."""
        import itertools
        M = fuzzy.onmodel()   # was: import onmodel as M
        from run_on_defect import CONFIGS
        cfg = CONFIGS[name]
        fl, orbs, koff, two, mu = M.build_terms(cfg['model'], cfg['Nv'], N, alpha, cfg['U'], h,
                                                pairs=cfg['pairs'], twist=cfg['twist'])
        off = np.concatenate([[0], np.cumsum([len(o) for o in orbs])]).astype(int)
        npair, par_fl = len(fl.pairs), list(fl.unpaired)
        mode_m, charges, fmode = [], [], []
        for f in range(fl.F):
            for jj, m in enumerate(orbs[f]):
                mode_m.append(m); fmode.append((f, jj))
                charges.append(tuple([1, jj + koff[f]] + [int(fl.qpair[f, p]) for p in range(npair)]
                                     + [1 if f == g else 0 for g in par_fl]))
        names = ['N', 'K'] + [f'Q{p}' for p in range(npair)] + [f'P{i}' for i in range(len(par_fl))]
        mods = [1, 1] + [1] * npair + [2] * len(par_fl)
        q_t, K_t, par_t = sector
        par_t = [0 if x > 0 else 1 for x in par_t]
        s = (N - 1) / 2
        def tag(occ):
            c = np.array([charges[k] for k in occ]).sum(0)
            return (list(c[2:2 + npair]), int(c[1] - round(s * N)), [int(x) % 2 for x in c[2 + npair:]])
        base = set(range(N))                           # psi_0 filled: the paramagnet, K = 0
        others = [k for k in range(len(mode_m)) if k >= N]
        for npro in range(0, 4):
            for rem in itertools.combinations(sorted(base), npro):
                for add in itertools.combinations(others, npro):
                    occ = (base - set(rem)) | set(add)
                    qq, KK, pp = tag(occ)
                    if qq == list(q_t) and KK == K_t and pp == par_t:
                        return mode_m, charges, names, mods, two, list(mu), occ
        raise RuntimeError('no product state in sector')


    # ------------------------------------------------------------------------------------------------
    def run_job(j):
        from tenpy.models.model import MPOModel
        _dmrg_twist = globals()['dmrg_twist'](); build_model, compress_mpo, run_dmrg = _dmrg_twist.build_model, _dmrg_twist.compress_mpo, _dmrg_twist.run_dmrg   # was: from dmrg_twist import build_model, compress_mpo, run_dmrg
        t0 = time.time()
        if j['kind'] == 'ising':
            prob = ising_problem(j['N'], j['alpha'], tuple(j['sector']))
        elif j['kind'] == 'o2':
            prob = o2_problem(j['N'], j['alpha'], tuple(j['sector']), j['D'])
        else:
            prob = on_problem(j['kind'], j['N'], j['alpha'], j['sector'], j['h'])
        mode_m, charges, names, mods, terms, onsite, occ = prob
        shift = 0.0
        if j.get('nstates', 1) > 1:
            # excited states use a projector, whose null space sits at energy 0; shift every level (N_e is
            # fixed in a sector) far below 0 so the projected-out direction is never the lowest
            shift = 2.0
            onsite = [v - shift for v in onsite]
        model, order = build_model(mode_m, charges, names, terms, onsite, mods=mods)
        Hc = compress_mpo(model.H_MPO)
        mc = MPOModel(model.lat, Hc)
        tb = time.time() - t0
        E, psi, eng = run_dmrg(mc, order, occ, chi_max=j['chi'], sweeps=j.get('sweeps', 14))
        st = eng.sweep_stats
        E = E + shift * len(occ)
        res = dict(j, E=float(E), chi_reached=int(max(psi.chi)), mpo_chi=int(max(Hc.chi)),
                   trunc=float(st['max_trunc_err'][-1]), E_sweeps=[float(x) for x in st['E']],
                   t_build=tb, t_total=time.time() - t0)
        if j['kind'] == 'o2':
            # Hellmann-Feynman input for tuning D: dE/dD = <N_D>, N_D = occupation of the charged flavours
            nexp = psi.expectation_value('N')
            res['nD'] = float(sum(nexp[p] for p in range(len(order)) if charges[order[p]][2] != 0))
        if j.get('nstates', 1) > 1:                   # excited states in the same sector
            states, Es, trs = [psi], [float(E)], [float(st['max_trunc_err'][-1])]
            for _ in range(j['nstates'] - 1):
                E2, psi2, eng2 = run_dmrg(mc, order, occ, chi_max=j['chi'], sweeps=j.get('sweeps', 14),
                                          orthogonal_to=list(states))
                states.append(psi2); Es.append(float(E2 + shift * len(occ)))
                trs.append(float(eng2.sweep_stats['max_trunc_err'][-1]))
            res.update(E_list=Es, trunc_list=trs, t_total=time.time() - t0)
        os.makedirs(OUT, exist_ok=True)
        json.dump(res, open(os.path.join(OUT, job_name(j) + '.json'), 'w'))
        return res

    def main():
        if sys.argv[1] == '--one':                      # worker mode: run a single job given as JSON
            j = json.loads(sys.argv[2])
            # skip if another runner finished or is running this job (lock file holds the worker's pid)
            os.makedirs(OUT, exist_ok=True)
            lock = os.path.join(OUT, job_name(j) + '.running')
            if os.path.exists(os.path.join(OUT, job_name(j) + '.json')):
                print(f"SKIP {job_name(j)} (done)", flush=True); sys.exit(0)
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                txt = open(lock).read().strip()
                try:
                    os.kill(int(txt), 0)
                    print(f"SKIP {job_name(j)} (running)", flush=True); sys.exit(0)
                except (ValueError, ProcessLookupError):       # stale lock from a killed worker
                    if not txt:
                        sys.exit(0)
                    os.remove(lock)
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            try:
                r = run_job(j)
            finally:
                os.remove(lock)
            print(f"DONE {job_name(j)} E={r['E']:.9f} trunc={r['trunc']:.1e} chi={r['chi_reached']} "
                  f"mpo={r['mpo_chi']} t={r['t_total']:.0f}s", flush=True)
            sys.exit(0)
        jobs = json.load(open(sys.argv[1]))
        nw, nt = int(sys.argv[2]), int(sys.argv[3])
        env = dict(os.environ, OMP_NUM_THREADS=str(nt), OPENBLAS_NUM_THREADS=str(nt),
                   MKL_NUM_THREADS=str(nt), VECLIB_MAXIMUM_THREADS=str(nt))
        todo = [j for j in jobs if not os.path.exists(os.path.join(OUT, job_name(j) + '.json'))]
        running = []
        py = sys.executable
        while todo or running:
            while todo and len(running) < nw:
                j = todo.pop(0)
                p = subprocess.Popen([py, fuzzy.work_file('twist/dmrg_jobs.py'), '--one', json.dumps(j)], env=env, cwd=HERE)
                running.append((p, j))
            time.sleep(5)
            for p, j in list(running):
                if p.poll() is not None:
                    running.remove((p, j))
                    if p.returncode != 0:
                        print(f"FAILED {job_name(j)} rc={p.returncode}", flush=True)
        print("ALL JOBS FINISHED", flush=True)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def mps_drec():
    """Ground-state-only D_rec from a DMRG ground state (TeNPy 0.10).

Chain: one fermion mode per site, ordered by m (twist/dmrg_twist.py); flavours in the x-basis
(c_± = (c_up ± c_dn)/sqrt2), charges (N, 2Lz, Z2).  The cap of l_A orbitals is the bottom cap
m = -s..-s+l_A-1 = sites 0..2l_A-1 (equivalent to the top cap by rotation).
  * K_A = kappa_f + sum_k (kappa_k - kappa_f)|k><k|, |k> = GS left Schmidt states at bond 2 l_A,
    kappa_k = -log S_k^2, kappa_f = -log(1e-14) (the ED floor convention).
  * Basis MPS: |0>, n^a_{L0}|0> (a in 1,x,z,iy), and sum_m CG n^a_{l1 m} n^b_{l2,-m}|0> with a,b in x,z
    (l <= 2, L <= 2); density modes are charged MPOs built with CouplingModel (same coefficients as
    fs/opsfast.build_density_mode_fast, spin matrix rotated to the x-basis).  (Z2, P) labels come from the
    ED table data/rawlabels_N8_xz.json (checked identical for N = 8..12).
  * M = 1, 2 partners by a J+ MPO; M < 0 through the parity factor (1 + p_i p_j) as in ED.
  * <v_i|K_A|v_j> = kappa_f <v_i|v_j> + sum_k (kappa_k-kappa_f) sum conj(X_i[k,b]) X_j[k,b'] S_i[b] S_j[b'] RP_ij[b,b']
    with X_j = LP(GS, v_j) at the bond (A-form left parts) and RP_ij the B-form right overlap.

[research file: eb_drec/mps_drec.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/mps_drec.py'))); FS = os.path.dirname(HERE)
    sys.path.insert(0, HERE); sys.path.insert(0, FS); sys.path.insert(0, os.path.join(FS, "twist"))
    _dmrg_jobs = globals()['dmrg_jobs'](); ising_problem = _dmrg_jobs.ising_problem   # was: from dmrg_jobs import ising_problem
    _dmrg_twist = globals()['dmrg_twist'](); build_model, compress_mpo, product_state = _dmrg_twist.build_model, _dmrg_twist.compress_mpo, _dmrg_twist.product_state   # was: from dmrg_twist import build_model, compress_mpo, product_state
    import tenpy.linalg.np_conserved as npc
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.networks.mps import MPS, MPSEnvironment
    from tenpy.algorithms import dmrg
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    HAD = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    CHZ = {"1": np.eye(2), "x": np.array([[0., 1], [1, 0]]), "z": np.diag([1., -1]), "y": np.array([[0., 1], [-1, 0]])}
    KF = -np.log(1e-14)


    class Chain:
        def __init__(self, N):
            self.N = N; self.s = (N - 1) / 2
            mode_m, charges, names, mods, terms, onsite, occ = ising_problem(N, 0, (0, +1))
            model, order = build_model(mode_m, charges, names, terms, onsite, mods=mods)
            self.H = MPOModel(model.lat, compress_mpo(model.H_MPO))
            self.lat, self.order, self.occ, self.mode_m = model.lat, order, occ, mode_m
            pos = {k: i for i, k in enumerate(order)}
            self.site = {}                                   # (orbital a = m+s, flavour t) -> chain position
            for k, m in enumerate(mode_m):
                self.site[(int(round(m + self.s)), 0 if k < N else 1)] = pos[k]
            self._mpo = {}

        def ground_state(self, chi, sweeps=30, svd_min=1e-9, E_tol=1e-12, S_tol=1e-10):
            psi = MPS.from_product_state(self.lat.mps_sites(), product_state(self.order, set(self.occ)), bc="finite")
            chis = {0: min(64, chi), 2: min(200, chi), 4: min(600, chi), 6: chi}
            params = {"mixer": True, "mixer_params": {"amplitude": 1e-5, "decay": 2.0, "disable_after": 10},
                      "max_E_err": E_tol, "max_S_err": S_tol, "min_sweeps": 14, "max_sweeps": sweeps,
                      "trunc_params": {"chi_max": chi, "svd_min": svd_min}, "chi_list": chis, "combine": True}
            eng = dmrg.TwoSiteDMRGEngine(psi, self.H, params)
            E, psi = eng.run()
            psi.canonical_form()
            return E, psi, eng.sweep_stats

        def _li(self, p):
            return list(self.lat.mps2lat_idx(p))

        def bilinear_mpo(self, pairs):
            """sum c * c+_i c_j over (i, j, c) chain positions -> MPO."""
            cm = CouplingModel(self.lat)
            for i, j, c in pairs:
                if abs(c) < 1e-15:
                    continue
                if i == j:
                    cm.add_onsite_term(c, i, "N")
                else:
                    cm.add_local_term(c, [("Cd", self._li(i)), ("C", self._li(j))])
            return cm.calc_H_MPO()

        def density_mpo(self, a, l, mm):
            key = ("n", a, l, mm)
            if key not in self._mpo:
                s = self.s; A = HAD @ CHZ[a] @ HAD
                Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0)
                pairs = []
                for a1 in range(self.N):
                    m1 = a1 - s
                    for a2 in range(self.N):
                        m2 = a2 - s
                        if abs((m1 - m2) - mm) > 1e-9:
                            continue
                        c = Nsl * ((-1.0) ** (s - m1)) * np.sqrt(2 * l + 1) * w3j(s, s, l, m1, -m2, -mm)
                        for t in (0, 1):
                            for tp in (0, 1):
                                if abs(A[t, tp]) > 1e-15 and abs(c) > 1e-15:
                                    pairs.append((self.site[(a1, t)], self.site[(a2, tp)], c * A[t, tp]))
                self._mpo[key] = self.bilinear_mpo(pairs)
            return self._mpo[key]

        def jplus_mpo(self):
            if "J+" not in self._mpo:
                s = self.s; pairs = []
                for a in range(self.N - 1):
                    m = a - s; amp = np.sqrt(s * (s + 1) - m * (m + 1))
                    for t in (0, 1):
                        pairs.append((self.site[(a + 1, t)], self.site[(a, t)], amp))
                self._mpo["J+"] = self.bilinear_mpo(pairs)
            return self._mpo["J+"]


    def apply(mpo, psi, chi, svd_min=1e-10):
        phi = psi.copy()
        mpo.apply(phi, {"compression_method": "SVD", "trunc_params": {"chi_max": chi, "svd_min": svd_min}})
        return phi


    # ---------------------------------------------------------------------------------------------------
    def lincomb(states, coefs, chi, svd_min=1e-10):
        acc = None
        for st, c in zip(states, coefs):
            if acc is None:
                acc = st.copy(); acc.norm *= c
            else:
                acc = acc.add(st, 1.0, c)
        if len(states) > 1:
            acc.canonical_form()
            acc.compress_svd({"chi_max": chi, "svd_min": svd_min})
        return acc


    def raw_keys():
        lab = json.load(open(os.path.join(HERE, "data", "rawlabels_N8_xz.json")))
        out = []
        for k, v in lab.items():
            key = eval(k)
            L = 0 if key is None else (key[2] if key[0] == "1b" else key[5])
            out.append((key, int(L), int(v[0][0]), int(v[0][1])))
        return out


    def build_raw(ch, gs, chi_b, log=print):
        """Raw (non-orthonormal) basis MPS at M=0 with labels (L, Z2, P)."""
        states, labels, keys = [], [], []
        inner = {}
        for key, L, z, p in raw_keys():
            if key is None:
                v = gs.copy()
            elif key[0] == "1b":
                v = apply(ch.density_mpo(key[1], key[2], 0), gs, chi_b)
            else:
                _, a, l1, b, l2, L = key
                terms, cgs = [], []
                for m in range(-min(l1, l2), min(l1, l2) + 1):
                    cg = (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)
                    if abs(cg) < 1e-14:
                        continue
                    if (b, l2, -m) not in inner:
                        inner[(b, l2, -m)] = apply(ch.density_mpo(b, l2, -m), gs, chi_b)
                    terms.append(apply(ch.density_mpo(a, l1, m), inner[(b, l2, -m)], chi_b)); cgs.append(cg)
                v = lincomb(terms, cgs, chi_b)
            states.append(v); labels.append((L, z, p)); keys.append(key)
        log(f"  raw basis: {len(states)} MPS, max chi {max(max(v.chi) for v in states)}")
        return states, np.array(labels), keys


    def gs_projections(gs, v, bonds):
        """X[n] = LP(GS, v) at bond n: overlaps of v's A-form left states with the GS left Schmidt states."""
        env = MPSEnvironment(gs, v)
        return {n: env.get_LP(n) for n in bonds}


    def pair_elements(vi, vj, Xi, Xj, bonds, kap):
        """For each bond n: <vi|K_A (x) 1|vj> - KF <vi|vj>, with K_A from the GS Schmidt data kap[n] = kappa_k - KF."""
        env = MPSEnvironment(vi, vj)
        nrm = vi.norm * vj.norm
        out = {}
        for n in sorted(bonds, reverse=True):
            RP = env.get_RP(n - 1)
            Y = npc.tensordot(Xi[n].conj().scale_axis(kap[n], "vR"), Xj[n], axes=("vR", "vR*"))
            Y = Y.scale_axis(vi.get_SL(n), "vR*").scale_axis(vj.get_SL(n), "vR")
            out[n] = nrm * npc.inner(Y, RP, axes=[["vR*", "vR"], ["vL*", "vL"]])
        return out


    def kbar_mps(ch, gs, states, labels, caps, chi_b, log=print):
        """Rotation-averaged cap modular Hamiltonians in the orthonormalised basis (as gs_scale.py)."""
        bonds = [2 * c for c in caps]
        kap = {}
        for n in bonds:
            S2 = gs.get_SL(n) ** 2; S2 = S2 / S2.sum()
            kap[n] = -np.log(np.maximum(S2, 1e-14)) - KF
        nraw = len(states); L = labels[:, 0]; Z = labels[:, 1]; P = labels[:, 2]
        same = (L[:, None] == L[None, :]) & (Z[:, None] == Z[None, :]) & (P[:, None] == P[None, :])
        G0 = np.zeros((nraw, nraw)); tot = {c: np.zeros((nraw, nraw)) for c in caps}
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
            Gm = np.zeros((len(ix), len(ix))); Km = {c: np.zeros((len(ix), len(ix))) for c in caps}
            for a in range(len(ix)):
                for b in range(a, len(ix)):
                    i, j = ix[a], ix[b]
                    if not same[i, j]:
                        continue
                    ov = (vecs[a].overlap(vecs[b])).real
                    el = pair_elements(vecs[a], vecs[b], X[a], X[b], bonds, kap)
                    Gm[a, b] = Gm[b, a] = ov
                    for c in caps:
                        Km[c][a, b] = Km[c][b, a] = (KF * ov + el[2 * c]).real
            fac = np.ones((len(ix), len(ix))) if m == 0 else (1.0 + P[ix][:, None] * P[ix][None, :])
            for c in caps:
                tot[c][np.ix_(ix, ix)] += Km[c] * fac
            if m == 0:
                G0 = Gm.copy()
            log(f"  sector M={m}: {len(ix)} states ({time.time()-t0:.0f}s)")
        # orthonormalise per (L, Z2, P) block with the M=0 Gram matrix
        keys = sorted(set(map(tuple, labels.tolist())))
        Cs, Lo, Zo, Po = [], [], [], []
        cols = []
        for key in keys:
            ii = np.nonzero((L == key[0]) & (Z == key[1]) & (P == key[2]))[0]
            w, U = np.linalg.eigh(G0[np.ix_(ii, ii)])
            k = w > 1e-10 * w.max()
            Cblk = U[:, k] / np.sqrt(w[k])
            cols.append((ii, Cblk)); Lo += [key[0]] * k.sum(); Zo += [key[1]] * k.sum(); Po += [key[2]] * k.sum()
        n = len(Lo)
        C = np.zeros((nraw, n)); c0 = 0
        for ii, Cblk in cols:
            C[np.ix_(ii, np.arange(c0, c0 + Cblk.shape[1]))] = Cblk; c0 += Cblk.shape[1]
        out = dict(L=np.array(Lo), z2=np.array(Zo), P=np.array(Po), N=ch.N, E=np.zeros(n), C=C, rawL=L, rawZ=Z, rawP=P, G0=G0)
        Lr = L[:, None]
        for c in caps:
            kb = tot[c] * same / (2 * Lr + 1)
            kb = C.T @ ((kb + kb.T) / 2) @ C
            out[f"kbar{c}"] = (kb + kb.T) / 2
        return out


    def ope_raw(ch, states, labels, chi_b, log=print):
        """<b_i| n^a_{l,0} |b_j> between raw basis MPS: (z,0),(x,0) with L_j = 0 and (z,2),(x,2) with L_j = 2;
        bras restricted to L_i = 0 (all that the OPE ratios need)."""
        L = labels[:, 0]; nraw = len(states); out = {}
        bras = [i for i in range(nraw) if L[i] == 0]
        for a, l in (("z", 0), ("x", 0), ("z", 2), ("x", 2)):
            R = np.zeros((nraw, nraw)); mpo = ch.density_mpo(a, l, 0); t0 = time.time()
            for j in range(nraw):
                if L[j] != l:
                    continue
                phi = apply(mpo, states[j], chi_b)
                for i in bras:
                    if states[i].get_total_charge().tolist() != phi.get_total_charge().tolist():
                        continue
                    R[i, j] = float(np.real(states[i].overlap(phi)))
            out[f"R_{a}{l}"] = R
            log(f"  OPE elements n^{a}_{l}0 ({time.time()-t0:.0f}s)")
        return out


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        log = lambda m: print(m, flush=True)
        t0 = time.time()
        ch = Chain(N)
        E, gs, st = ch.ground_state(chi)
        log(f"N={N} chi={chi}: E={E:.12f} max chi {max(gs.chi)} trunc {st['max_trunc_err'][-1]:.1e} "
            f"sweeps {len(st['E'])} ({time.time()-t0:.0f}s)")
        caps = list(range(1, N // 2 + 1))
        for c in caps:
            S2 = gs.get_SL(2 * c) ** 2
            log(f"  cap {c}: rank {len(S2)}, smallest S^2 {S2.min():.1e}")
        states, labels, keys = build_raw(ch, gs, chi_b, log)
        log(f"  basis built ({time.time()-t0:.0f}s)")
        out = kbar_mps(ch, gs, states, labels, caps, chi_b, log)
        out.update(E0=E, chi=chi, chi_b=chi_b, trunc=st["max_trunc_err"][-1])
        if os.environ.get("EB_OPE", "0") == "1":
            out.update(ope_raw(ch, states, labels, chi_b, log))
        tag = "_ope" if os.environ.get("EB_OPE", "0") == "1" else ""
        path = os.path.join(HERE, "data", f"kbar_mps_N{N}_chi{chi}{tag}.npz")
        np.savez(path, **out)
        log(f"done {time.time()-t0:.0f}s -> {os.path.basename(path)}  basis {len(out['L'])}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def mps_dipole():
    """DMRG version of the descendant projection of T (ope_desc.py 'hemi'), for the MPS sizes of Fig. 1(b).

One self-consistent run per (N, chi):
  * ground state, raw basis, rotation-averaged caps (h-2, h-1, h) and OPE elements R_*, exactly as
    mps_drec.py with EB_OPE=1 (h = N // 2);
  * the k = 1, q = 0 part of the hemisphere modular Hamiltonian K_h between raw basis states, from its
    M = -1, 0, +1 matrix elements by Wigner-Eckart (ope_desc.dipole_blocks).  M = +1 states by J+, M = -1
    states by J- (computed directly, no parity shortcut), both normalised by sqrt(L(L+1)).
    Pairs: (L=2, L=1) and (L=1, L=0) with equal Z2, restricted to the Z2 sectors in ZS.
The analysis (D_rec, projection, ratios) is in ope_mps_desc.py.
usage: python -B mps_dipole.py N chi [chi_b]   -> data/kbar_mps_N{N}_chi{chi}_dip.npz
env:   EB_DIP_Z = "1" (default, Z2-even only) or "1,-1" (also the sigma tower, for the d sigma -> d^2 sigma check)

[research file: eb_drec/mps_dipole.py]
    """
    import os, sys, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/mps_dipole.py'))); sys.path.insert(0, HERE)
    from sympy.physics.quantum.cg import CG
    _mps_drec = globals()['mps_drec'](); Chain, apply, build_raw, gs_projections, pair_elements, kbar_mps, ope_raw, KF = _mps_drec.Chain, _mps_drec.apply, _mps_drec.build_raw, _mps_drec.gs_projections, _mps_drec.pair_elements, _mps_drec.kbar_mps, _mps_drec.ope_raw, _mps_drec.KF   # was: from mps_drec import Chain, apply, build_raw, gs_projections, pair_elements, kbar_mps, ope_raw, KF

    cg = lambda j1, m1, j2, m2, J, Mm: float(CG(j1, m1, j2, m2, J, Mm).doit())


    def jminus_mpo(ch):
        if "J-" not in ch._mpo:
            s = ch.s; pairs = []
            for a in range(ch.N - 1):
                m = a - s; amp = np.sqrt(s * (s + 1) - m * (m + 1))
                for t in (0, 1):
                    pairs.append((ch.site[(a, t)], ch.site[(a + 1, t)], amp))
            ch._mpo["J-"] = ch.bilinear_mpo(pairs)
        return ch._mpo["J-"]


    def dipole_mps(ch, gs, states, labels, h, chi_b, zs=(1,), log=print):
        L, Z = labels[:, 0], labels[:, 1]; nraw = len(states); n = 2 * h
        S2 = gs.get_SL(n) ** 2; S2 = S2 / S2.sum(); kap = {n: -np.log(np.maximum(S2, 1e-14)) - KF}
        i0 = [i for i in range(nraw) if L[i] == 0 and Z[i] in zs]
        i1 = [i for i in range(nraw) if L[i] == 1 and Z[i] in zs]
        i2 = [i for i in range(nraw) if L[i] == 2 and Z[i] in zs]
        pairs21 = [(i, j) for i in i2 for j in i1 if Z[i] == Z[j]]
        pairs10 = [(i, j) for i in i1 for j in i0 if Z[i] == Z[j]]
        G = {M: np.zeros((nraw, nraw)) for M in (-1, 0, 1)}; OV = {M: np.zeros((nraw, nraw)) for M in (-1, 0, 1)}
        t0 = time.time()

        def elements(vec, prs, M):
            X = {i: gs_projections(gs, vec[i], [n]) for i in vec}
            for i, j in prs:
                ov = float(np.real(vec[i].overlap(vec[j])))
                el = pair_elements(vec[i], vec[j], X[i], X[j], [n], kap)[n]
                G[M][i, j] = KF * ov + float(np.real(el)); OV[M][i, j] = ov
        elements({i: states[i] for i in i0 + i1 + i2}, pairs21 + pairs10, 0)
        log(f"  dipole M=0: {len(pairs21)} + {len(pairs10)} pairs ({time.time()-t0:.0f}s)")
        for M, mpo in ((1, ch.jplus_mpo()), (-1, jminus_mpo(ch))):
            vec = {}
            for i in i1 + i2:
                v = apply(mpo, states[i], chi_b); v.norm /= np.sqrt(L[i] * (L[i] + 1)); vec[i] = v
            elements(vec, pairs21, M)
            log(f"  dipole M={M:+d}: {len(pairs21)} pairs ({time.time()-t0:.0f}s)")
        A21 = np.array([[cg(1, Mm, k, 0, 2, Mm) for k in (1, 2, 3)] for Mm in (-1, 0, 1)]); A21i = np.linalg.inv(A21)
        c21 = cg(1, 0, 1, 0, 2, 0); Lam = np.zeros((nraw, nraw))
        for i, j in pairs10:
            Lam[i, j] = Lam[j, i] = G[0][i, j]
        for i, j in pairs21:
            R = A21i @ np.array([G[-1][i, j], G[0][i, j], G[1][i, j]]); Lam[i, j] = Lam[j, i] = c21 * R[0]
        return dict(Lam_raw=Lam, Gdip_m1=G[-1], Gdip_0=G[0], Gdip_p1=G[1], OVdip_m1=OV[-1], OVdip_0=OV[0], OVdip_p1=OV[1],
                    dip_cap=h, dip_z=np.array(zs))


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2])
        chi_b = int(sys.argv[3]) if len(sys.argv) > 3 else chi
        zs = tuple(int(x) for x in os.environ.get("EB_DIP_Z", "1").split(","))
        t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
        ch = Chain(N); h = N // 2
        E, gs, st = ch.ground_state(chi)
        log(f"N={N} chi={chi}: E={E:.12f} max chi {max(gs.chi)} trunc {st['max_trunc_err'][-1]:.1e} sweeps {len(st['E'])}")
        states, labels, keys = build_raw(ch, gs, chi_b, log)
        log("  basis built")
        out = dict(dipole_mps(ch, gs, states, labels, h, chi_b, zs, log))
        path = os.path.join(HERE, "data", f"kbar_mps_N{N}_chi{chi}_dip.npz")
        np.savez(path, **out, N=N, chi=chi, chi_b=chi_b, E0=E, trunc=st["max_trunc_err"][-1])     # checkpoint
        log(f"  checkpoint -> {os.path.basename(path)}")
        caps = [h - 2, h - 1, h]
        out.update(kbar_mps(ch, gs, states, labels, caps, chi_b, log))
        log("  caps done")
        out.update(ope_raw(ch, states, labels, chi_b, log))
        out.update(E0=E, chi=chi, chi_b=chi_b, trunc=st["max_trunc_err"][-1], caps=np.array(caps))
        np.savez(path, **out)
        log(f"done -> {os.path.basename(path)}  basis {len(out['L'])}")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def hdmrg_ope():
    """Hamiltonian-state f_sse by DMRG (comparison column for the MPS sizes, where only |0> was computed).

States: |0> = lowest (2Lz=0, Z2=+) state, |eps> = next state in that sector (orthogonal_to=[|0>]),
|sigma> = lowest (2Lz=0, Z2=-) state.  Same chain, Hamiltonian and density MPOs as mps_drec.py.
f_sse = |<sigma|n^z_00|eps>| / |<0|n^z_00|sigma>|  (ope_gs.py convention, magnitudes).
usage: python -B hdmrg_ope.py N chi   -> data/hdmrg_ope_N{N}_chi{chi}.json

[research file: eb_drec/hdmrg_ope.py]
    """
    import os, sys, json, time, numpy as np
    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/hdmrg_ope.py'))); sys.path.insert(0, HERE)
    _mps_drec = globals()['mps_drec'](); Chain, apply = _mps_drec.Chain, _mps_drec.apply   # was: from mps_drec import Chain, apply
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "twist"))
    _test_dmrg_ising = globals()['test_dmrg_ising'](); occupied_for = _test_dmrg_ising.occupied_for   # was: from test_dmrg_ising import occupied_for
    _dmrg_twist = globals()['dmrg_twist'](); product_state = _dmrg_twist.product_state   # was: from dmrg_twist import product_state
    from tenpy.networks.mps import MPS
    from tenpy.algorithms import dmrg


    def run(ch, chi, occ, ortho=(), sweeps=30):
        psi = MPS.from_product_state(ch.lat.mps_sites(), product_state(ch.order, set(occ)), bc="finite")
        params = {"mixer": True, "mixer_params": {"amplitude": 1e-5, "decay": 2.0, "disable_after": 10},
                  "max_E_err": 1e-12, "max_S_err": 1e-10, "min_sweeps": 14, "max_sweeps": sweeps,
                  "trunc_params": {"chi_max": chi, "svd_min": 1e-9},
                  "chi_list": {0: min(64, chi), 2: min(200, chi), 4: min(600, chi), 6: chi}, "combine": True}
        eng = dmrg.TwoSiteDMRGEngine(psi, ch.H, params, orthogonal_to=list(ortho))
        E, psi = eng.run(); psi.canonical_form()
        return E, psi, float(eng.sweep_stats["max_trunc_err"][-1])


    def main():
        N, chi = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
        log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
        ch = Chain(N); out = {"N": N, "chi": chi}
        E0, gs, tr0 = run(ch, chi, ch.occ); log(f"N={N} chi={chi} E0={E0:.10f} trunc {tr0:.1e}")
        Es, sg, trs = run(ch, chi, occupied_for(N, False, 0, -1)); log(f"E_sigma-E0={Es-E0:.8f} trunc {trs:.1e}")
        Ee, ep, tre = run(ch, chi, ch.occ, ortho=[gs]); log(f"E_eps-E0={Ee-E0:.8f} trunc {tre:.1e} |<0|eps>|={abs(gs.overlap(ep)):.1e}")
        z0 = ch.density_mpo("z", 0, 0)
        zs = apply(z0, sg, 2 * chi); ze = apply(z0, ep, 2 * chi)
        a = float(np.real(gs.overlap(zs))); b = float(np.real(sg.overlap(ze)))
        out.update(E0=E0, gap_sigma=Es - E0, gap_eps=Ee - E0, ratio_gaps=(Ee - E0) / (Es - E0),
                   trunc=[tr0, trs, tre], ov_0_eps=abs(gs.overlap(ep)), me_0zs=a, me_sze=b, f_sse=abs(b / a))
        log(f"gap ratio eps/sigma = {(Ee-E0)/(Es-E0):.5f} (CFT 2.7277)  f_sse = {abs(b/a):.6f}")
        json.dump(out, open(os.path.join(HERE, "data", f"hdmrg_ope_N{N}_chi{chi}.json"), "w"), indent=1)
        log("done")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def mps_on():
    """O(N) Wilson-Fisher fuzzy sphere (GZWH, twist/onmodel.py) by DMRG: the ground-state entanglement reconstruction
(D_rec) and the Hamiltonian comparison beyond ED.  TeNPy 0.10, quantum conda env.

Chain: one fermion mode per site, orbital-major, position p = F a + f (orbital a = m + s, charge-basis flavour f of
onmodel.Flavours), so the bottom cap of l orbitals with all flavours is sites 0..F l-1 (bond F l); rotation-averaged cap
operators equal the top-cap ones of the ED code.  Conserved: N_e, M = sum a n_a, the pair charges Q_p and the Z2 parity of
each unpaired vector flavour.  H = onmodel.build_terms at alpha = 0 (same terms as the ED drivers), minus SHIFT per particle.

D_rec side (as eb_drec/mps_drec.py): K_A = kappa_f + sum_k (kappa_k - kappa_f)|k><k| with |k> the ground-state left Schmidt
states at bond F l, kappa_k = -log max(S_k^2, p_min), kappa_f = -log p_min; trial vectors are MPS (density-mode MPOs on |0>),
the 2L+1 components come from J+ and J- MPOs, and <v_i|K_A|v_j> is contracted at the cap bond.
H side (as eb_drec/hdmrg_ope.py, hdmrg_desc.py): DMRG eigenstates in (M, charge) sectors, excited ones with orthogonal_to,
the M = 0 components by J- ladders.

Plug-ins.  Two dicts, filled by a plug-in module that imports mps_on and then calls mps_on.tune / mps_on.run:
  CFGS[name] = dict(folder=..., prefix=..., terms=callable(N, h) -> dict(F, qf, cnames, cmods, two, mu), ...)
     terms: F flavours per orbital; qf[f] = tuple of the extra conserved charges of flavour f (after N_e and M);
     cnames/cmods their names and moduli (1 = U(1), 2 = Z2); two = [(p1, p2, p3, p4, v)] for v c+_p1 c+_p2 c_p3 c_p4 in chain
     positions p = F a + f; mu[p] one-body diagonal.  Default (no 'terms'): onmodel.build_terms with model/Nv/U/pairs/twist.
  SPEC[name] = callable() -> dict(F, flav={name: (F x F matrix, charge tuple)}, Qs=[charge tuples; Qs[0] = vacuum sector],
     qkey, two=[two-body channel flavours], skip_l0=[flavours without an l = 0 two-body mode], cmap (Z2 image of each flavour
     with sign, applied at Qs[0]; None if there is no such reflection), c_even/c_odd (flavours used to read the Z2 label of
     H states), probes=[(name, flavour, l, iQ_from, iQ_to)], hstates=[(name, q, M, k, L, Z2 label)],
     tune_states=[(name, q, dM)] and criterion(E dict) -> f with f(h_c) = 0).
  hstates index k counts every level of the (q, M) sector, both Z2 (C) values: excited searches start from
     Chain.mixed_start, a random superposition of product states, because a single product state can be a C eigenstate
     and would reach the opposite-C levels only through noise. h_side checks the C label of every q = Qs[0] state but the
     vacuum (c_label: two-sided with a factor-10 margin for L > 0, and for L = 0 if SPEC gives 'c_odd0', a C-odd density
     with a nonzero l = 0 mode on |0>; otherwise one-sided, as a fraction of the connected c_even_00|0>) and raises if the
     label disagrees with SPEC or is undecided.
  SPEC['o2wf'] is the O(2) trial space of o2_wf/o2_drec.py (restricted 'even' channels) and its h_c criterion.

usage:  python -B mps_on.py tune <cfg> N chi h_guess   -> <folder>/data/mps_hc_N{N}.json   (Newton on SPEC criterion,
                                                          Hellmann-Feynman slope, two steps)
        python -B mps_on.py run  <cfg> N chi [chi_b]   -> <folder>/data/<prefix>_N{N}_mps{chi}.npz (keys of o2_drec.py)
A plug-in calls the same functions: import mps_on; mps_on.CFGS[...] = ...; mps_on.SPEC[...] = ...; mps_on.run(cfg, N, chi, chi_b).
h_c: <folder>/data/mps_hc_N{N}.json, else <folder>/data/hc_N{N}.json, else twist/on_results/<cfg>_N{N}.json.
States are pickled in <folder>/data/mps_N{N}_chi{chi}/ (resumable); raw trial MPS go to its raw/ subfolder and are deleted.

[research file: eb_drec/examples/mps_on.py]
    """
    import os, sys, json, time, pickle, shutil, resource, itertools
    import numpy as np

    EX = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/examples/mps_on.py'))); EB = os.path.dirname(EX); FS = os.path.dirname(EB)
    for p in (os.path.join(FS, "twist"), FS, EB):
        if p not in sys.path:
            sys.path.insert(0, p)
    OM = fuzzy.onmodel()   # was: import onmodel as OM
    _dmrg_twist = globals()['dmrg_twist'](); fermion_site, compress_mpo = _dmrg_twist.fermion_site, _dmrg_twist.compress_mpo   # was: from dmrg_twist import fermion_site, compress_mpo
    _mps_drec = globals()['mps_drec'](); lincomb, gs_projections = _mps_drec.lincomb, _mps_drec.gs_projections   # was: from mps_drec import lincomb, gs_projections

    TRUNC = {"max": 0.0}


    def apply(mpo, psi, chi, svd_min=1e-10):
        """MPO on MPS with SVD compression (as mps_drec.apply); records the largest truncation error in TRUNC."""
        phi = psi.copy()
        err = mpo.apply(phi, {"compression_method": "SVD", "trunc_params": {"chi_max": chi, "svd_min": svd_min}})
        try:
            TRUNC["max"] = max(TRUNC["max"], float(err.eps))
        except Exception:
            pass
        return phi
    import tenpy.linalg.np_conserved as npc
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.models.lattice import TrivialLattice
    from tenpy.networks.mps import MPS, MPSEnvironment
    from tenpy.algorithms import dmrg
    _fs_wigner = fuzzy; w3j = _fs_wigner.w3j   # was: from fs.wigner import w3j

    CFGS = {"o2wf": dict(model="wf", Nv=2, U=0.270, pairs=[(1, 2)], twist=[1], dphi=0.519088, folder="o2_wf", prefix="o2drec"),
            "o3wf": dict(model="wf", Nv=3, U=0.264, pairs=[(1, 2)], twist=[1], dphi=0.518942, folder="o3_wf", prefix="o3drec"),
            "o2gauss": dict(model="gauss", Nv=2, U=0.148, pairs=[(1, 2)], twist=[1], dphi=0.5, folder="free_scalar",
                            prefix="fsdrec")}
    SHIFT = 1.0                     # -SHIFT per particle (exact at fixed N_e): keeps every energy negative for orthogonal_to
    FLOORS = (1e-10, 1e-12, 1e-14, 1e-16)
    T0 = time.time()


    def log(m):
        print(f"[{time.time()-T0:7.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:5.2f}GB] {m}", flush=True)


    def _E(F, a, b):
        m = np.zeros((F, F)); m[a, b] = 1.0
        return m


    def _o2_spec():
        E = lambda a, b: _E(3, a, b)
        flav = {"S0": (E(0, 0), (0,)), "Sv": (E(1, 1) + E(2, 2), (0,)), "Jc": (E(1, 1) - E(2, 2), (0,)),
                "P1": (E(1, 0) + E(0, 2), (1,)), "R1": (E(1, 0) - E(0, 2), (1,)), "P1m": (E(0, 1) + E(2, 0), (-1,)),
                "R1m": (E(0, 1) - E(2, 0), (-1,)), "T2": (E(1, 2), (2,)), "T2m": (E(2, 1), (-2,))}
        cmap = {"S0": ("S0", 1), "Sv": ("Sv", 1), "Jc": ("Jc", -1), "P1": ("P1m", 1), "R1": ("R1m", -1),
                "P1m": ("P1", 1), "R1m": ("R1", -1), "T2": ("T2m", 1), "T2m": ("T2", 1)}
        probes = [("P1_00", "P1", 0, 0, 1), ("P1_10", "P1", 1, 0, 1), ("P1_20", "P1", 2, 0, 1), ("P1_00_12", "P1", 0, 1, 2),
                  ("S0_00", "S0", 0, 0, 0), ("S0_20", "S0", 2, 0, 0), ("S0_00_11", "S0", 0, 1, 1), ("S0_00_22", "S0", 0, 2, 2)]
        # H states: name, charge, M of the DMRG sector, index in that sector, L, expected C (Q = 0; None = not tested)
        hst = [("0", (0,), 0, 0, 0, 1), ("s", (0,), 0, 1, 0, 1), ("phi", (1,), 0, 0, 0, 0), ("dphi", (1,), 1, 0, 1, 0),
               ("t", (2,), 0, 0, 0, 0), ("J", (0,), 1, 0, 1, -1), ("T", (0,), 2, 0, 2, 1)]
        tgt = 0.519088 / 1.519088
        return dict(F=3, flav=flav, cmap=cmap, two=["S0", "P1", "P1m", "T2", "T2m"], skip_l0=["Sv", "Jc"], Qs=[(0,), (1,), (2,)],
                    probes=probes, hstates=hst, c_even="S0", c_odd="Jc", qkey=lambda q: q[0],
                    tune_states=[("0", (0,), 0), ("phi", (1,), 0), ("dphi", (1,), 1)],
                    # Gram ranks of the restricted trial space per (L, Q, C): ED gives the same at N = 6, 8, 10, 11 (exact
                    # identities); MPS truncation lifts the null directions to 1e-8..3e-6, so these ranks replace the cutoff
                    ranks={(0, 0, 1): 11, (1, 0, -1): 9, (1, 0, 1): 7, (2, 0, -1): 5, (2, 0, 1): 14, (0, 1, 0): 8, (1, 1, 0): 14,
                           (2, 1, 0): 14, (0, 2, 0): 7, (1, 2, 0): 9, (2, 2, 0): 11},
                    criterion=lambda E: (E["phi"] - E["0"]) / (E["dphi"] - E["0"]) - tgt)


    SPEC = {"o2wf": _o2_spec}


    # ------------------------------------------------------------------------------------------------ chain
    def onmodel_terms(cfg, N, h):
        """Default term provider: onmodel.build_terms at alpha = 0, relabelled to chain positions."""
        c = CFGS[cfg]
        fl, orbs, koff, two, mu = OM.build_terms(c["model"], c["Nv"], N, 0.0, c["U"], h, pairs=c["pairs"], twist=c["twist"])
        assert all(len(o) == N for o in orbs)
        F = fl.F; unp = list(fl.unpaired); npair = fl.qpair.shape[1]
        pos = lambda k: F * (k % N) + k // N                           # onmodel mode k = N f + a  ->  chain position
        mup = np.zeros(F * N)
        for k, v in enumerate(mu):
            mup[pos(k)] = v
        return dict(F=F, qf=[tuple(int(x) for x in fl.qpair[f]) + tuple(1 if f == u else 0 for u in unp) for f in range(F)],
                    cnames=[f"Q{i}" for i in range(npair)] + [f"P{u}" for u in unp], cmods=[1] * npair + [2] * len(unp),
                    two=[(pos(t[0]), pos(t[1]), pos(t[2]), pos(t[3]), t[4]) for t in two], mu=mup)


    def terms_for(cfg, N, h):
        return CFGS[cfg].get("terms", lambda N, h: onmodel_terms(cfg, N, h))(N, h)


    class Chain:
        def __init__(self, cfg, N, h):
            T = terms_for(cfg, N, h)
            self.cfg, self.N, self.h, self.F, self.s = cfg, N, h, T["F"], (N - 1) / 2
            F = self.F; self.L = F * N; self.qf = [tuple(q) for q in T["qf"]]; self.nU1 = sum(1 for m in T["cmods"] if m == 1)
            self.cmods = list(T["cmods"])
            sites = [fermion_site([1, p // F] + list(self.qf[p % F]), ["N", "M"] + list(T["cnames"]), [1, 1] + self.cmods)
                     for p in range(self.L)]
            self.lat = TrivialLattice(sites, bc_MPS="finite")
            model = CouplingModel(self.lat)
            for (p1, p2, p3, p4, v) in T["two"]:
                model.add_local_term(v, [("Cd", self._li(p1)), ("Cd", self._li(p2)), ("C", self._li(p3)), ("C", self._li(p4))])
            self.mu = np.asarray(T["mu"], float)
            for p, v in enumerate(self.mu):
                model.add_onsite_term(v - SHIFT, p, "N")
            self.H = MPOModel(self.lat, compress_mpo(model.calc_H_MPO()))
            self._mpo = {}

        def p(self, a, f):
            return self.F * a + f

        def _li(self, p):
            return list(self.lat.mps2lat_idx(p))

        def bilinear_mpo(self, pairs):
            cm = CouplingModel(self.lat)
            for i, j, c in pairs:
                if abs(c) < 1e-15:
                    continue
                if i == j:
                    cm.add_onsite_term(c, i, "N")
                else:
                    cm.add_local_term(c, [("Cd", self._li(i)), ("C", self._li(j))])
            return cm.calc_H_MPO()

        def density_mpo(self, A, l, mm):
            """n^A_{l,mm} (fs/opsfast convention, as o2lib.density_terms); A: F x F flavour matrix, charge basis."""
            key = ("n", A.tobytes(), l, mm)
            if key not in self._mpo:
                s = self.s; Nsl = (2 * s + 1) * w3j(s, s, l, s, -s, 0); pairs = []
                for a1 in range(self.N):
                    for a2 in range(self.N):
                        m1, m2 = a1 - s, a2 - s
                        if abs((m1 - m2) - mm) > 1e-9:
                            continue
                        c = Nsl * ((-1.0) ** round(s - m1)) * np.sqrt(2 * l + 1) * w3j(s, s, l, m1, -m2, -mm)
                        if abs(c) < 1e-14:
                            continue
                        for f in range(self.F):
                            for g in range(self.F):
                                if A[f, g] != 0:
                                    pairs.append((self.p(a1, f), self.p(a2, g), c * A[f, g]))
                self._mpo[key] = self.bilinear_mpo(pairs)
            return self._mpo[key]

        def ladder_mpo(self, sign):
            key = ("J", sign)
            if key not in self._mpo:
                s = self.s; pairs = []
                for a in range(self.N - 1):
                    amp = np.sqrt(s * (s + 1) - (a - s) * (a - s + 1))
                    for f in range(self.F):
                        pairs.append((self.p(a + 1, f), self.p(a, f), amp) if sign > 0 else (self.p(a, f), self.p(a + 1, f), amp))
                self._mpo[key] = self.bilinear_mpo(pairs)
            return self._mpo[key]

        def occ_list(self, q, dM, n=1):
            """Up to n distinct product states (sets of occupied positions) in the sector of charge q and M = M_0 + dM, made by
            moving 1-3 electrons out of the filled singlet flavour (the filled singlet itself comes first when q = 0, dM = 0)."""
            base = {self.p(a, 0) for a in range(self.N)}
            q = tuple(q); z = tuple(0 for _ in q)
            out = [base] if (q == z and dM == 0) else []
            mid = self.N // 2
            moves = [(a, b, g) for a in range(max(0, mid - 3), min(self.N, mid + 4)) for g in range(1, self.F)
                     for b in range(max(0, a - 2), min(self.N, a + 3))]
            for k in (1, 2, 3):
                for mv in itertools.combinations(moves, k):
                    if len(out) >= n:
                        return out
                    if len({m[0] for m in mv}) < k or len({(m[1], m[2]) for m in mv}) < k:
                        continue
                    if sum(m[1] - m[0] for m in mv) != dM:
                        continue
                    qq = tuple(sum(x) for x in zip(*[self.qf[m[2]] for m in mv]))
                    qq = tuple(x % self.cmods[i] if self.cmods[i] > 1 else x for i, x in enumerate(qq))
                    if qq == q:
                        o = (base - {self.p(m[0], 0) for m in mv}) | {self.p(m[1], m[2]) for m in mv}
                        if o not in out:
                            out.append(o)
            if not out:
                raise ValueError(f"no product state for q={q} dM={dM}")
            return out

        def occ_for(self, q, dM):
            return self.occ_list(q, dM, 1)[0]

        def mixed_start(self, q, dM, seed, n=6):
            """Random superposition of up to n product states of the sector (bond dimension <= n). One product state can be an
            eigenstate of an exact symmetry the chain does not conserve (the O(2) or Potts reflection C): DMRG started there
            reaches the opposite-C levels only through truncation and mixer noise, so the k-th state found would depend on
            noise. A random-unitary (TEBD) start does not help here: in the orbital-major chain neighbouring sites carry
            different conserved charges, so charge-conserving two-site gates only add phases to a product state."""
            sites = self.lat.mps_sites()
            ps = [MPS.from_product_state(sites, ["full" if p in o else "empty" for p in range(self.L)], bc="finite")
                  for o in self.occ_list(q, dM, n)]
            c = np.random.default_rng(seed).normal(size=len(ps))
            psi = lincomb(ps, c, 4 * n); psi.canonical_form(); psi.norm = 1.0
            return psi

        def dmrg(self, occ, chi, ortho=(), init=None, H=None, min_sweeps=8, max_sweeps=30):
            ramp = init is None or 4 * max(init.chi) <= chi                                # fresh or low-chi start: grow chi
            if init is not None:
                psi = init.copy()
            else:
                psi = MPS.from_product_state(self.lat.mps_sites(), ["full" if p in occ else "empty" for p in range(self.L)],
                                             bc="finite")
            prm = {"mixer": True, "mixer_params": {"amplitude": 1e-5, "decay": 2.0, "disable_after": 6},
                   "max_E_err": 1e-12, "max_S_err": 1e-10, "min_sweeps": min_sweeps, "max_sweeps": max_sweeps,
                   "trunc_params": {"chi_max": chi, "svd_min": 1e-9}, "combine": True}
            if ramp:
                prm["chi_list"] = {0: min(64, chi), 2: min(300, chi), 4: chi}
            eng = dmrg.TwoSiteDMRGEngine(psi, H or self.H, prm, orthogonal_to=list(ortho))
            E, psi = eng.run(); psi.canonical_form(); psi.norm = 1.0                # eigenvector: drop any init prefactor
            assert E < -1.0, "energies must stay negative for orthogonal_to (raise SHIFT)"
            return float(E) + SHIFT * self.N, psi, float(eng.sweep_stats["max_trunc_err"][-1]), len(eng.sweep_stats["E"])


    def unit(v):
        v.norm /= np.sqrt(float(np.real(v.overlap(v))))
        return v


    def ov(a, b):
        return float(np.real(a.overlap(b)))


    # ------------------------------------------------------------------------------------------------ h_c
    def onsite(cfg, N, h):
        return np.asarray(terms_for(cfg, N, h)["mu"], float)


    def tune(cfg, N, chi, h):
        """Two Newton steps on f(h) = (E_phi - E_0)/(E_dphi - E_0) - Delta_phi/(1 + Delta_phi), slope by Hellmann-Feynman."""
        sp = SPEC[cfg](); c = CFGS[cfg]
        out = os.path.join(EX, c["folder"], "data", f"mps_hc_N{N}.json")
        dmu = onsite(cfg, N, 1.0) - onsite(cfg, N, 0.0)              # H(h) = H(0) + h sum_p dmu_p n_p
        hist, st = [], {}
        for it in range(2):
            ch = Chain(cfg, N, h)
            E, D = {}, {}
            for name, q, dM in sp["tune_states"]:
                E[name], st[name], tr, sw = ch.dmrg(ch.occ_for(q, dM), chi, init=st.get(name))
                D[name] = float(np.dot(dmu, st[name].expectation_value("N")))
                log(f"tune N={N} h={h:.9f} {name}: E={E[name]:.10f} dE/dh={D[name]:.6f} trunc {tr:.1e} sweeps {sw}")
            f = sp["criterion"](E); eps = 1e-6                      # slope: criterion along E + eps dE/dh
            fp = (sp["criterion"]({k: E[k] + eps * D[k] for k in E}) - sp["criterion"]({k: E[k] - eps * D[k] for k in E})) / (2 * eps)
            hist.append(dict(h=h, E=E, dEdh=D, f=f, fprime=fp)); h = h - f / fp
            log(f"  f={f:+.3e} f'={fp:.4f} -> h={h:.10f}")
        json.dump(dict(N=N, chi=chi, h_c=h, steps=hist, note="Newton on the o2_tune.py criterion, HF slope"), open(out, "w"), indent=1)
        return h


    def h_crit(cfg, N):
        c = CFGS[cfg]; d = os.path.join(EX, c["folder"], "data")
        for f in (os.path.join(d, f"mps_hc_N{N}.json"), os.path.join(d, f"hc_N{N}.json"),
                  os.path.join(FS, "twist", "on_results", f"{cfg}_N{N}.json")):
            if os.path.exists(f):
                return json.load(open(f))["h_c"], f
        raise FileNotFoundError(f"no h_c for {cfg} N={N}: run tune first")


    # ------------------------------------------------------------------------------------------------ H side
    def c_label(ch, sp, v, gs, L, M, chi_b, conn):
        """Reflection (C) label of a q = Qs[0] state from <v|O_{L,M}|0> for a C-even and a C-odd density O.
        Two-sided (L > 0 with c_odd; L = 0 with SPEC 'c_odd0', a C-odd density whose l = 0 mode does not annihilate |0>):
        returns (+1 or -1, |even|, |odd|, 2), or ('?', ...) unless the two overlaps differ by a factor 10. Truncation leaves the
        wrong-C overlap at ~1e-4..1e-3, so an absolute threshold is not safe (Potts N = 10: a C-odd scalar had 4.7e-4).
        One-sided (L = 0, no c_odd0; O(2) has none: its only C-odd one-body density, the charge, is conserved): the overlap
        as a fraction of the connected part of c_even_00|0>; returns (+1, |even|, frac, 1) if frac > 1e-2, ('?', ...) if not
        (C-odd, or a C-even state that decouples from c_even_00|0>), and (None, ..., 0) when there is nothing to test."""
        dens = lambda f, l, m: apply(ch.density_mpo(sp["flav"][f][0], l, m), gs, chi_b)
        ce = sp["c_even"]; co = sp["c_odd"] if L > 0 else sp.get("c_odd0")
        if L == 0 and co is None and ce in sp.get("skip_l0", ()):
            return (None, None, None, 0)
        ev = abs(ov(v, dens(ce, L, M)))
        if co is not None:
            od = abs(ov(v, dens(co, L, M)))
            if max(ev, od) < 10 * min(ev, od):
                return ("?", ev, od, 2)
            return (1 if ev > od else -1, ev, od, 2)
        if ce not in conn:
            w = dens(ce, 0, 0); c0 = ov(gs, w); conn[ce] = np.sqrt(max(ov(w, w) - c0 * c0, 0.0))
        fr = ev / conn[ce]
        return (1 if fr > 1e-2 else "?", ev, fr, 1)


    def h_side(ch, sp, chi, chi_b, sd):
        """DMRG states of SPEC['hstates'] at M = 0 (unit norm, Condon-Shortley phases); pickled per state."""
        out = {}
        cache = {}

        def sector(q, M, k):
            key = (q, M, k)
            if key in cache:
                return cache[key]
            f = os.path.join(sd, f"H_q{'_'.join(map(str, q))}_M{M}_k{k}.pkl")
            if os.path.exists(f):
                cache[key] = pickle.load(open(f, "rb")); return cache[key]
            ortho = [sector(q, M, j)[1] for j in range(k)]
            init = None if (q == tuple(sp["Qs"][0]) and M == 0 and k == 0) else ch.mixed_start(q, M, 1000 + 7 * M + k)
            t = time.time(); E, psi, tr, sw = ch.dmrg(ch.occ_for(q, M), chi, ortho=ortho, init=init)
            extra = max((abs(psi.overlap(o)) for o in ortho), default=0.0)
            cache[key] = (E, psi, tr, sw); pickle.dump(cache[key], open(f, "wb"))
            log(f"  H q={q} M={M} k={k}: E={E:.10f} trunc {tr:.1e} sweeps {sw} max chi {max(psi.chi)} |<ortho>| {extra:.1e} "
                f"[{time.time()-t:.0f}s]")
            return cache[key]

        gs = sector(sp["Qs"][0], 0, 0)[1]
        conn = {}
        for (name, q, M, k, L, Cexp) in sp["hstates"]:
            E, v, tr, sw = sector(q, M, k)
            Ctest = None
            if q == sp["Qs"][0] and sp.get("cmap") and (L > 0 or k > 0):
                Ctest = c_label(ch, sp, v, gs, L, M, chi_b, conn)
                got, sided = Ctest[0], Ctest[3]
                bad = (got == "?" or got != Cexp) if sided == 2 else \
                      ((got != 1) if Cexp == 1 else (got == 1)) if sided == 1 else False
                if bad:
                    raise RuntimeError(f"{name}: state k={k} of its sector has C={got} (test {Ctest}, SPEC says {Cexp}); "
                                       f"take another k in SPEC")
            w = v; Jm = ch.ladder_mpo(-1); chk = []
            for Mn in range(M - 1, -1, -1):
                w = apply(Jm, w, chi_b); nrm = np.sqrt(ov(w, w)); cs = np.sqrt(L * (L + 1) - (Mn + 1) * Mn)
                w.norm /= nrm; chk.append(nrm / cs)
            out[name] = dict(E=E, psi=w, trunc=tr, sweeps=sw, L=L, q=q, C=Cexp, Ctest=Ctest, cs=chk)
            log(f"H {name}: E={E:.10f} L={L} q={q} C test {Ctest} ladder |J-v|/CS {['%.8f' % x for x in chk]}")
        return out


    # ------------------------------------------------------------------------------------------------ D_rec side
    def cg(l1, l2, L, m):
        return (-1) ** (l1 - l2) * np.sqrt(2 * L + 1) * w3j(l1, l2, L, m, -m, 0)


    def raw_recipes(sp):
        """[(L, q, ops-terms, image-terms or None)]: terms = [(coef, ((flav, l, m) applied first, ...))]."""
        flav, cmap = sp["flav"], sp.get("cmap"); Q0 = sp["Qs"][0]; add = lambda a, b: tuple(x + y for x, y in zip(a, b))
        rec = [(0, Q0, [(1.0, ())], None)]
        for q in sp["Qs"]:
            for Lb in range(3):
                for nm, (A, qa) in flav.items():
                    if qa == q:
                        img = [(cmap[nm][1], ((cmap[nm][0], Lb, 0),))] if (q == Q0 and cmap) else None
                        rec.append((Lb, q, [(1.0, ((nm, Lb, 0),))], img))
        chans = [(a, l) for l in range(3) for a in sp["two"] if not (l == 0 and a in sp.get("skip_l0", ()))]
        for i in range(len(chans)):
            for j in range(i, len(chans)):
                (a, l1), (b, l2) = chans[i], chans[j]
                qa, qb = flav[a][1], flav[b][1]
                if add(qa, qb) not in sp["Qs"]:
                    continue
                if sp["qkey"](qa) > sp["qkey"](qb):
                    (a, l1), (b, l2) = (b, l2), (a, l1); qa, qb = qb, qa
                q = add(qa, qb)
                for Lb in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    terms = [(cg(l1, l2, Lb, m), ((b, l2, -m), (a, l1, m))) for m in range(-min(l1, l2), min(l1, l2) + 1)]
                    terms = [t for t in terms if abs(t[0]) > 1e-14]
                    if not terms:
                        continue
                    img = None
                    if q == Q0 and cmap:
                        (a2, sa), (b2, sb) = cmap[a], cmap[b]
                        img = [(sa * sb * c, ((b2, l2, -m), (a2, l1, m))) for c, ((_, _, mm), (_, _, m)) in terms]
                    rec.append((Lb, q, terms, img))
        return rec


    class Builder:
        """Builds the MPS of recipe terms; caches the one-operator vectors n^b_{l,m}|0>."""

        def __init__(self, ch, sp, gs, chi_b):
            self.ch, self.sp, self.gs, self.chi_b, self.inner = ch, sp, gs, chi_b, {}

        def term(self, ops):
            if not ops:
                return self.gs.copy()
            k = ops[0]
            if k not in self.inner:
                self.inner[k] = apply(self.ch.density_mpo(self.sp["flav"][k[0]][0], k[1], k[2]), self.gs, self.chi_b)
            v = self.inner[k]
            for (nm, l, m) in ops[1:]:
                v = apply(self.ch.density_mpo(self.sp["flav"][nm][0], l, m), v, self.chi_b)
            return v

        def vec(self, terms):
            return lincomb([self.term(o) for _, o in terms], [c for c, _ in terms], self.chi_b)


    def k_elements(vi, vj, Xi, Xj, bonds, kaps):
        """{(bond, floor): <vi|K_A|vj>} for every floor (kaps[f][n] = kappa - kappa_f), one environment."""
        env = MPSEnvironment(vi, vj); nrm = vi.norm * vj.norm; o = ov(vi, vj); out = {}
        for n in sorted(bonds, reverse=True):
            RP = env.get_RP(n - 1)
            for f, kap in kaps.items():
                Y = npc.tensordot(Xi[n].conj().scale_axis(kap[n], "vR"), Xj[n], axes=("vR", "vR*"))
                Y = Y.scale_axis(vi.get_SL(n), "vR*").scale_axis(vj.get_SL(n), "vR")
                out[(n, f)] = -np.log(f) * o + float(np.real(nrm * npc.inner(Y, RP, axes=[["vR*", "vR"], ["vL*", "vL"]])))
        return out, o


    def d_side(ch, sp, gs, Hs, caps, chi_b, sd):
        F = ch.F; bonds = [F * l for l in caps]; Q0 = sp["Qs"][0]
        kaps = {}
        for f in FLOORS:
            kaps[f] = {}
            for n in bonds:
                S2 = gs.get_SL(n) ** 2; S2 = S2 / S2.sum()
                kaps[f][n] = -np.log(np.maximum(S2, f)) + np.log(f)
        rd = os.path.join(sd, "raw"); os.makedirs(rd, exist_ok=True)
        B = Builder(ch, sp, gs, chi_b)
        labels, xn = [], []                                          # (L, q, C) and C-part norm per stored raw vector
        for i, (Lb, q, terms, img) in enumerate(raw_recipes(sp)):
            v = B.vec(terms); nv = np.sqrt(max(ov(v, v), 0))
            if nv < 1e-6:                                            # exact zeros (e.g. the total charge on |0>) in MPS noise
                log(f"  raw {i} (L={Lb} q={q}) dropped: |v| = {nv:.1e}"); continue
            v.norm /= nv
            if img is None:
                cand = [(1 if (q == Q0 and sp.get("cmap")) else 0, v, 1.0)]
            elif img == [(c, o) for c, o in terms] or img == [(-c, o) for c, o in terms]:
                cand = [(1 if img[0][0] == terms[0][0] else -1, v, 1.0)]
            else:
                w = B.vec(img); w.norm /= nv; cand = []
                for cs in (1, -1):
                    x = lincomb([v, w], [0.5, 0.5 * cs], chi_b); nx = np.sqrt(max(ov(x, x), 0))
                    if nx > 1e-8:
                        x.norm /= nx; cand.append((cs, x, nx))
                    if nx < 1e-2:
                        log(f"  raw {i} (L={Lb} q={q}) C={cs:+d} part |x| = {nx:.1e}")
            for cs, x, nx in cand:
                pickle.dump(x, open(os.path.join(rd, f"{len(labels)}.pkl"), "wb")); labels.append((Lb, q, cs)); xn.append(nx)
        B.inner.clear()
        log(f"raw trial vectors: {len(labels)}; " + " ".join(f"{k}:{sum(1 for x in labels if x == k)}" for k in sorted(set(labels))))
        load = lambda i: pickle.load(open(os.path.join(rd, f"{i}.pkl"), "rb"))
        bra0 = {q: [i for i, x in enumerate(labels) if x[0] == 0 and x[1] == q] for q in sp["Qs"]}
        G0, Kt, U0, OH, R = {}, {}, {}, {}, {}
        for key in sorted(set(labels)):
            Lb, q, cs = key; ii = [i for i, x in enumerate(labels) if x == key]; n = len(ii)
            V0 = [load(i) for i in ii]
            G = np.zeros((n, n)); K = {(l, f): np.zeros((n, n)) for l in caps for f in FLOORS}
            for direction in (+1, -1):
                V = V0
                for m in range(0, Lb + 1):
                    if m == 0 and direction < 0:
                        continue
                    if m > 0:
                        J = ch.ladder_mpo(direction); cs_ = np.sqrt(Lb * (Lb + 1) - (m - 1) * m)
                        V = [apply(J, v, chi_b) for v in V]
                        for v in V:
                            v.norm /= cs_
                    X = [gs_projections(gs, v, bonds) for v in V]
                    for a in range(n):
                        for b in range(a, n):
                            el, o = k_elements(V[a], V[b], X[a], X[b], bonds, kaps)
                            if m == 0:
                                G[a, b] = G[b, a] = o
                            for l in caps:
                                for f in FLOORS:
                                    K[(l, f)][a, b] += el[(F * l, f)]
                                    if b != a:
                                        K[(l, f)][b, a] += el[(F * l, f)]
            G0[key] = G; Kt[key] = {k: v / (2 * Lb + 1) for k, v in K.items()}
            if q == Q0 and Lb == 0:
                U0[key] = np.array([ov(v, gs) for v in V0])
            OH[key] = {nm: np.array([ov(v, h["psi"]) for v in V0]) for nm, h in Hs.items() if h["q"] == q and h["L"] == Lb}
            for (pn, fl_, l, qf, qt) in sp["probes"]:
                if sp["Qs"][qf] != q or l != Lb:
                    continue
                bras = [load(i) for i in bra0[sp["Qs"][qt]]]
                for jj, v in zip(ii, V0):
                    w = apply(ch.density_mpo(sp["flav"][fl_][0], l, 0), v, chi_b)
                    for ib, b in zip(bra0[sp["Qs"][qt]], bras):
                        R[(pn, ib, jj)] = ov(b, w)
                del bras
            log(f"  block {key}: {n} raw, MPO-apply trunc so far {TRUNC['max']:.1e}, Gram min/max {np.linalg.eigvalsh(G).min()/np.linalg.eigvalsh(G).max():.1e}")
            del V0
        return labels, xn, G0, Kt, U0, OH, R


    GRAM_CUT, X_CUT = 1e-8, 1e-3     # ED: kept Gram ratios >= 1.3e-6 (o2wf, N = 10-11), dependent ones exactly 0; MPS noise ~1e-10


    def assemble(ch, sp, labels, xn, G0, Kt, U0, OH, R, Hs, caps, gram_cut=GRAM_CUT, x_cut=X_CUT):
        """Orthonormalise per (L, q, C) block as o2_drec.py (Gram cutoff gram_cut x max instead of 1e-10: MPS truncation noise
        lifts the exactly dependent directions to ~1e-10; C-parts with norm < x_cut are noise) and write its keys."""
        drop = {i for i, x in enumerate(xn) if x < x_cut}
        ii_of = {key: [i for i, x in enumerate(labels) if x == key] for key in G0}
        sub = {key: [r for r, i in enumerate(ii_of[key]) if i not in drop] for key in G0}
        G0 = {k: G0[k][np.ix_(sub[k], sub[k])] for k in G0 if sub[k]}
        Kt = {k: {kk: vv[np.ix_(sub[k], sub[k])] for kk, vv in Kt[k].items()} for k in G0}
        U0 = {k: v[sub[k]] for k, v in U0.items() if k in G0}
        OH = {k: {nm: a[sub[k]] for nm, a in d.items()} for k, d in OH.items() if k in G0}
        labels = [x if i not in drop else None for i, x in enumerate(labels)]
        R = {k: v for k, v in R.items() if k[1] not in drop and k[2] not in drop}
        out = {}; coef = {}; gaps = {}
        for qi, q in enumerate(sp["Qs"]):
            cols, Ls, Cs = [], [], []
            keys = sorted(k for k in G0 if k[1] == q)
            for key in keys:
                w, U = np.linalg.eigh(G0[key])
                r = sp.get("ranks", {}).get((key[0], sp["qkey"](key[1]), key[2]))
                if r is not None:                                    # rank fixed by operator identities (ED, N-independent)
                    keep = np.zeros(len(w), bool); keep[np.argsort(w)[::-1][:r]] = True
                else:
                    keep = w > gram_cut * w.max()
                gaps[str(key)] = (float(w[keep].min() / w.max()), float(w[~keep].max() / w.max()) if (~keep).any() else 0.0, int(keep.sum()))
                Cb = U[:, keep] / np.sqrt(w[keep]); cols.append((key, Cb)); Ls += [key[0]] * Cb.shape[1]; Cs += [key[2]] * Cb.shape[1]
                if key in sp.get("casimir_blocks", ()):
                    # Use these same coordinates for the independently computed O(3) Casimir.
                    out[f"gram_basis_L{key[0]}"] = Cb
                    out[f"gram_norms_L{key[0]}"] = np.asarray(xn)[ii_of[key]]
                    out[f"gram_trace_L{key[0]}"] = np.trace(G0[key])
            nB = len(Ls); raw = [i for i, x in enumerate(labels) if x is not None and x[1] == q]; ridx = {i: r for r, i in enumerate(raw)}
            Cm = np.zeros((len(raw), nB)); c0 = 0
            for key, Cb in cols:
                ii = [ridx[i] for i, x in enumerate(labels) if x == key]
                Cm[np.ix_(ii, range(c0, c0 + Cb.shape[1]))] = Cb; c0 += Cb.shape[1]
            coef[qi] = (Cm, ridx)
            for l in caps:
                for f in FLOORS:
                    Kq = np.zeros((nB, nB)); c0 = 0
                    for key, Cb in cols:
                        k = Cb.shape[1]; Kb = Kt[key][(l, f)]; Kb = (Kb + Kb.T) / 2
                        Kq[c0:c0 + k, c0:c0 + k] = Cb.T @ Kb @ Cb; c0 += k
                    out[f"kbar_{l}_{f:g}_Q{qi}"] = (Kq + Kq.T) / 2
            out[f"L_Q{qi}"] = np.array(Ls); out[f"C_Q{qi}"] = np.array(Cs)
            names = [nm for nm, h in Hs.items() if h["q"] == q]
            out[f"eH_Q{qi}"] = np.array([Hs[nm]["E"] for nm in names]); out[f"LH_Q{qi}"] = np.array([Hs[nm]["L"] for nm in names])
            out[f"CH_Q{qi}"] = np.array([Hs[nm]["C"] for nm in names]); out[f"names_Q{qi}"] = np.array(names)
            O = np.zeros((len(raw), len(names)))
            for key, d in OH.items():
                if key[1] != q:
                    continue
                ii = [ridx[i] for i, x in enumerate(labels) if x == key]
                for c, nm in enumerate(names):
                    if nm in d:
                        O[ii, c] = d[nm]
            out[f"ovH_Q{qi}"] = Cm.T @ O
            if qi == 0:
                u = np.zeros(len(raw))
                for key, d in U0.items():
                    if key[1] == q:
                        u[[ridx[i] for i, x in enumerate(labels) if x == key]] = d
                out["u0"] = Cm.T @ u
        for (pn, fl_, l, qf, qt) in sp["probes"]:
            (Ct, rt), (Cf, rf) = coef[qt], coef[qf]
            Rm = np.zeros((len(rt), len(rf)))
            for (p_, ib, jj), x in R.items():
                if p_ == pn:
                    Rm[rt[ib], rf[jj]] = x
            out[f"pB_{pn}"] = Ct.T @ Rm @ Cf
        out["gram_gaps"] = json.dumps(gaps); out["cuts"] = np.array([gram_cut, x_cut])
        log("Gram (smallest kept, largest dropped, rank) per block: " + "; ".join(f"{k} {v[0]:.1e}/{v[1]:.1e}/{v[2]}" for k, v in gaps.items()))
        return out


    def h_probes(ch, sp, Hs, chi_b, out):
        for (pn, fl_, l, qf, qt) in sp["probes"]:
            nf = [nm for nm, h in Hs.items() if h["q"] == sp["Qs"][qf]]; nt = [nm for nm, h in Hs.items() if h["q"] == sp["Qs"][qt]]
            P = np.zeros((len(nt), len(nf)))
            for j, a in enumerate(nf):
                if Hs[a]["L"] != l:
                    continue
                w = apply(ch.density_mpo(sp["flav"][fl_][0], l, 0), Hs[a]["psi"], chi_b)
                for i, b in enumerate(nt):
                    if Hs[b]["L"] == 0:
                        P[i, j] = ov(Hs[b]["psi"], w)
            out[f"pH_{pn}"] = P


    def run(cfg, N, chi, chi_b):
        sp = SPEC[cfg](); c = CFGS[cfg]; hc, src = h_crit(cfg, N)
        sd = os.path.join(EX, c["folder"], "data", f"mps_N{N}_chi{chi}"); os.makedirs(sd, exist_ok=True)
        ch = Chain(cfg, N, hc)
        log(f"{cfg} N={N} h_c={hc:.10f} ({os.path.basename(src)}) chi={chi} chi_b={chi_b}; MPO max bond {max(ch.H.H_MPO.chi)}")
        Hs = h_side(ch, sp, chi, chi_b, sd)
        gs = Hs["0"]["psi"]
        caps = list(range(max(1, N // 2 - 3), N // 2 + 1))
        for l in caps:
            S2 = gs.get_SL(ch.F * l) ** 2
            log(f"  cap {l}: Schmidt rank {len(S2)}, smallest S^2 {S2.min():.1e}, #S^2 > 1e-14: {(S2 > 1e-14).sum()}")
        tag = "" if chi_b == chi else f"_b{chi_b}"
        rawf = os.path.join(sd, f"drec_raw{tag}.pkl")
        if os.path.exists(rawf):
            D = pickle.load(open(rawf, "rb")); log("D side loaded from drec_raw.pkl")
        else:
            D = d_side(ch, sp, gs, Hs, caps, chi_b, sd); pickle.dump(D, open(rawf, "wb"))
        out = assemble(ch, sp, *D, Hs, caps, float(os.environ.get("EB_GRAMCUT", GRAM_CUT)), float(os.environ.get("EB_XCUT", X_CUT)))
        h_probes(ch, sp, Hs, chi_b, out)
        out.update(N=N, h_c=hc, E0=Hs["0"]["E"], caps=np.array(caps), floors=np.array(FLOORS), chans2="even-mps", chi=chi, chi_b=chi_b,
                   trunc=json.dumps({k: v["trunc"] for k, v in Hs.items()}), ladder=json.dumps({k: v["cs"] for k, v in Hs.items()}))
        for l in caps:
            S2 = gs.get_SL(ch.F * l) ** 2; out[f"SA_{l}"] = float(-(S2 * np.log(S2)).sum()); out[f"rhospec_{l}"] = np.sort(S2)[::-1][:2000]
        path = os.path.join(EX, c["folder"], "data", f"{c.get('prefix', cfg)}_N{N}_mps{chi}{tag}.npz")
        np.savez(path, **out)
        shutil.rmtree(os.path.join(sd, "raw"), ignore_errors=True)
        log(f"saved {os.path.basename(path)}; trial sizes " + " ".join(str(len(out[f'L_Q{i}'])) for i in range(len(sp['Qs']))))

    def main():
        cmd, cfg, N, chi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        if cmd == "tune":
            tune(cfg, N, chi, float(sys.argv[5]))
        elif cmd == "run":
            run(cfg, N, chi, int(sys.argv[5]) if len(sys.argv) > 5 else chi)
        else:
            raise SystemExit(__doc__)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())


@section
def fm_on_mps():
    """Scheme F at the DMRG sizes of the O(N) and Potts examples: O(2) N = 12 (chi 4000 / chi_b 2500), O(3) N = 10 (chi 2000),
Potts N = 12 (chi 1500) and N = 13 (chi 2000); Potts N = 10 (chi 1000) checks the route against exact diagonalization.

Reruns the D side of ../examples/mps_on.py (raw trial MPS, rotation-averaged caps, probes, H overlaps) from the pickled
Hamiltonian states of the production run, with the complement cap N - l_F added to the cap list.  As in mps_drec.py the
cap of l orbitals is the bottom cap (bond F l) in the low-rank form kappa_f 1 + sum_k (kappa_k - kappa_f)|k><k|, so the
complement of the cap l_F enters as the bottom cap of N - l_F orbitals (bond F (N - l_F)).
Nothing in examples/ is written: the run uses a staging folder full_modular/on_mps/<folder>/data/ that holds symlinks to the
production H states (mps_N{N}_chi{chi}/H_*.pkl) and h_c files; mps_on writes its drec_raw pickle and the output npz there.
Hooks (module attributes of mps_on): CFGS[cfg]['folder'] -> staging folder; d_side and assemble get caps + [N - l_F].
usage: OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_on_mps.py o2wf 12 4000 2500
       OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_on_mps.py o3wf 10 2000
       OPENBLAS_NUM_THREADS=4 ~/anaconda3/envs/quantum/bin/python -B fuzzy_sphere/eb_drec/full_modular/fm_on_mps.py potts3 12 1500
       -> full_modular/on_mps/<folder>/data/<prefix>_N{N}_mps{chi}[_b{chi_b}].npz ; analysis: fm_on_mps_analyse.py

[research file: eb_drec/full_modular/fm_on_mps.py]
    """
    import os, sys, glob

    HERE = os.path.dirname(os.path.abspath(fuzzy.work_file('eb_drec/full_modular/fm_on_mps.py')))
    EB = os.path.dirname(HERE)
    EX = os.path.join(EB, "examples")

    def main():
        cfg, N, chi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        chi_b = int(sys.argv[4]) if len(sys.argv) > 4 else chi
        folder = {"o2wf": "o2_wf", "o3wf": "o3_wf", "potts3": "potts3"}[cfg]
        sys.path.insert(0, os.path.join(EX, folder)); sys.path.insert(0, EX)
        if cfg == "o3wf":
            o3_mps = fuzzy.model('o3').o3_mps()   # was: import o3_mps
        if cfg == "potts3":
            PM = fuzzy.model('potts').potts_mps()   # was: import potts_mps as PM
        MO = globals()['mps_on']()   # was: import mps_on as MO
        if cfg == "potts3":
            MO.SPEC["potts3"] = lambda: PM.spec(N)                   # as potts_mps.__main__

        h = N // 2; lF = h - 1 if N % 2 == 0 else h; cF = N - lF
        prod = os.path.join(EX, folder, "data")
        stage = os.path.join(HERE, "on_mps", folder, "data")
        sd_prod = os.path.join(prod, f"mps_N{N}_chi{chi}"); sd = os.path.join(stage, f"mps_N{N}_chi{chi}")
        os.makedirs(sd, exist_ok=True)
        for f in glob.glob(os.path.join(sd_prod, "H_*.pkl")):        # production H states, read only
            dst = os.path.join(sd, os.path.basename(f))
            if not os.path.exists(dst):
                os.symlink(f, dst)
        for nm in (f"mps_hc_N{N}.json", f"hc_N{N}.json"):
            if os.path.exists(os.path.join(prod, nm)) and not os.path.exists(os.path.join(stage, nm)):
                os.symlink(os.path.join(prod, nm), os.path.join(stage, nm))
        MO.CFGS[cfg]["folder"] = os.path.relpath(os.path.dirname(stage), MO.EX)
        assert os.path.realpath(os.path.join(MO.EX, MO.CFGS[cfg]["folder"], "data")) == os.path.realpath(stage)
        _d_side, _assemble = MO.d_side, MO.assemble


        def d_side(ch, sp, gs, Hs, caps, chi_b_, sd_):
            assert os.path.realpath(sd_) == os.path.realpath(sd)
            S2 = gs.get_SL(ch.F * cF) ** 2
            MO.log(f"  complement cap {cF} (of l_F = {lF}): Schmidt rank {len(S2)}, smallest S^2 {S2.min():.1e}")
            return _d_side(ch, sp, gs, Hs, list(caps) + [cF], chi_b_, sd_)


        def assemble(ch, sp, labels, xn, G0, Kt, U0, OH, R, Hs, caps, *a, **k):
            return _assemble(ch, sp, labels, xn, G0, Kt, U0, OH, R, Hs, list(caps) + [cF], *a, **k)


        MO.d_side, MO.assemble = d_side, assemble
        MO.run(cfg, N, chi, chi_b)

    def cli(argv):
        sys.argv = list(argv)
        main()
    return namespace(locals(), globals())
