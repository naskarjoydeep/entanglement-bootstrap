"""The five figures and the numerical-data folder of the draft (export_2026-12-02/data_v2).

make_figs_v2 rebuilds fig_{ope,T,overlap,even,comparison}_v2.pdf from the stored runs of ising.json (and the O(3)
rows of ope_3d.csv); it re-derives the model A estimates and checks them against ope_3d.csv at the tabulated
precision before plotting, and writes ising_curves.csv and ising_ward.csv. ising_density_control writes
ising_density_control.csv from the stored N = 18 reconstruction matrices. figstyle is the shared plot style.
ope_3d.csv, floor_scan.csv, dmrg.csv, fidelities.csv and stress_fidelities.csv were assembled by hand from the model
runs; they are stored here as inputs, with the folder README.

Steps: make_figs_v2 [--even-only], ising_density_control. Before make_figs_v2, rebuild the one large ED archive it
reads: python ising.py run_drec 8 100000 (kbar_N8_nev100000.npz, 36 MB). The PDFs are written to
work/eb_drec/prl/two_column_letter/export_2026-12-02/. Research environment: the venv (numpy 2, matplotlib).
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
def figstyle():
    """Shared figure style for the letter: Times-like fonts matching revtex, closed frames with inward ticks,
Okabe-Ito colours (colour-blind safe), one marker per state construction.

Semantics used in every figure
  H eigenstates (T_H)     near-black, filled circles, solid line
  T_sel (primary cond.)   near-black, filled diamonds, dash-dotted line
  D_rec, scheme C         blue, squares
  D_rec, scheme G         vermilion, triangles
  T_rec / T_proj          open markers on dotted lines / filled markers on solid lines
  bootstrap               grey dashed line, labelled in place

[research file: eb_drec/prl/two_column_letter/figstyle.py]
    """
    import matplotlib as mpl
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator

    INK, BLUE, VERM, GREY, SHADE = '#1b1b1b', '#0072B2', '#D55E00', '#7a7a7a', '#eef0f3'
    COLUMN = 3.375          # PRL column width in inches
    SCHEMES = [('grow_C', BLUE, 's', r'$\mathcal{C}$'), ('grow_G', VERM, '^', r'$\mathcal{G}$')]

    RC = {
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'legend.fontsize': 7.5, 'axes.linewidth': .6, 'lines.linewidth': 1.1, 'lines.markersize': 4.2,
        'lines.markeredgewidth': .9, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True,
        'ytick.right': True, 'xtick.major.size': 3.2, 'ytick.major.size': 3.2, 'xtick.minor.size': 1.8,
        'ytick.minor.size': 1.8, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.minor.width': .5,
        'ytick.minor.width': .5, 'legend.frameon': False, 'legend.handlelength': 2.2, 'legend.handletextpad': .5,
        'legend.borderaxespad': .4, 'legend.labelspacing': .3, 'axes.labelpad': 2.5, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'savefig.dpi': 300,
    }


    def apply():
        mpl.rcParams.update(RC)


    def finish(ax, ylabel=None, xlabel=None, yminor=2):
        """Minor y ticks, label padding, and the panel frame drawn above any shading."""
        ax.yaxis.set_minor_locator(AutoMinorLocator(yminor))
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        for s in ax.spines.values():
            s.set_zorder(5)
        if ylabel:
            ax.set_ylabel(ylabel)
        if xlabel:
            ax.set_xlabel(xlabel)


    def panel(ax, tag, x=.035, y=.955, size=9):
        ax.text(x, y, tag, transform=ax.transAxes, fontsize=size, va='top', ha='left', fontweight='bold')


    def bootstrap(ax, y, x, text='bootstrap', dy=0, ha='right', size=7):
        ax.axhline(y, color=GREY, ls=(0, (4, 2.5)), lw=.75, zorder=1)
        ax.annotate(text, (x, y), xytext=(0, 2.0 + dy), textcoords='offset points', ha=ha, va='bottom',
                    color='#555555', fontsize=size, zorder=6)


    def h_state(**kw):
        return Line2D([], [], color=INK, marker='o', **kw)


    def scheme_pair(filled):
        """Tuple handle showing both schemes, open (T_rec, unprojected) or filled (T_proj, projected)."""
        ls = '-' if filled else ':'
        hs = []
        for _, c, m, _l in SCHEMES:
            hs.append(Line2D([], [], color=c, ls=ls, marker=m, mfc=c if filled else 'white'))
        return tuple(hs)


    TUPLE = {tuple: HandlerTuple(ndivide=None, pad=.6)}
    return namespace(locals(), globals())


@section
def make_figs_v2():
    """Rebuild the five vector plot assets used by main_v2.tex.

From Claude_Research run
.venv/bin/python -B fuzzy_sphere/eb_drec/full_modular/figs/make_figs_v2.py
The model A curves use the original run files. The diagonal comparison
uses the same rounded data as the accompanying OPE grid.

[research file: eb_drec/full_modular/figs/make_figs_v2.py]
    """
    import csv
    from pathlib import Path
    import json
    import sys

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    FM = Path(fuzzy.work_file('eb_drec/full_modular/figs/make_figs_v2.py')).resolve().parents[1]
    ROOT = FM.parent
    LETTER = ROOT / "prl" / "two_column_letter"
    DEST = LETTER / "export_2026-12-02"
    sys.path.insert(0, str(LETTER))
    S = globals()['figstyle']()   # was: import figstyle as S

    ED = (8, 10, 12, 14)
    MPS = {16: 1600, 18: 2000}
    NS = ED + tuple(MPS)
    SCHEMES = S.SCHEMES + [("F", "#009E73", "p", r"$\mathcal{F}$")]
    SHIFT = {"grow_C": -.22, "grow_G": 0., "F": .22}
    BOUNDS = (7.4, 18.6)


    def read(path):
        return json.loads(path.read_text())


    def collect():
        """Use the same state definitions and bond dimensions as the tables."""
        h, sel, rec, gaps = {}, {}, {}, {}
        for n in ED:
            # ED levels are sorted by energy. Select the Ising scalar and spin-two
            # sectors explicitly. The scale cancels in the Ward comparison.
            nev = {8: 100000, 10: 100, 12: 160, 14: 60}[n]
            with np.load(ROOT / f"data/kbar_N{n}_nev{nev}.npz") as lev:
                E, L, Z, P = (lev[k] for k in ("E", "L", "z2", "P"))
                def energies(l, z):
                    return np.sort(E[(L == l) & (Z == z) & (P == 1)])
                e0, ee = energies(0, 1)[:2]
                es, et = energies(0, -1)[0], energies(2, 1)[0]
                gaps[n, "H"] = dict(s=3*(es-e0)/(et-e0), e=3*(ee-e0)/(et-e0))
            run = read(FM / f"data/fm_N{n}_p1e-14.json")
            for key in "CGF":
                gaps[n, key] = run[key if key != "F" else f"F{n // 2 - 1}"]["gaps"]
            base = read(ROOT / f"data/ope_gs_N{n}_xz.json")
            dep = read(ROOT / f"data/ope_desc_N{n}.json")
            h[n] = base["H"]
            ref = read(ROOT / f"open_items/audit_C_alpha_scan_N{n}.json")["gens"]["hemi"]
            sel[n] = {k: abs(ref["K_primary_" + k]) for k in ("f_ssT", "f_eeT")}
            for key, *_ in S.SCHEMES:
                rec[n, key] = (base[key], dep[key]["old"], dep[key]["hemi"])
            fm = run[f"F{n // 2 - 1}"]
            p = read(FM / f"data/fm_desc_A_N{n}.json")["F_p1e-14"]
            rec[n, "F"] = (fm["ope"], p["old"], p["hemi"])
        for n, chi in MPS.items():
            href = read(ROOT / f"examples/ising_variants/dmrg/A_N{n}_chi{chi}_H.json")
            h[n], gaps[n, "H"] = href["ope_H"], href["Delta_H"]
            ref = read(FM / f"data/h_eps_desc_N{n}_chi{chi}.json")
            sel[n] = {k: abs(ref[k + "_sel"]) for k in ("f_ssT", "f_eeT")}
            angle = read(ROOT / f"data/hdmrg_desc_N{n}_chi{chi}.json")["phi"]
            x2 = np.cos(angle)*ref["me_ex2T"] + np.sin(angle)*ref["me_ex2d2e"]
            np.testing.assert_allclose(sel[n]["f_eeT"], abs(np.sqrt(15/8)*x2/ref["me_0x0e"]), atol=1e-12, rtol=0)
            base = read(ROOT / f"data/kbar_mps_N{n}_chi2400_ope_ope.json")
            dep = read(ROOT / f"data/ope_mps_desc_N{n}_chi2400.json")
            for key, *_ in S.SCHEMES:
                rec[n, key] = (base[key], base[key], dep[key]["hemi"])
            run = read(FM / f"data/fm_mps_N{n}_chi2400.json")
            for key in "CGF":
                gaps[n, key] = run[key]["gaps"]
            fm = run["F"]
            rec[n, "F"] = (fm["old"], fm["old"], fm["hemi"])
        return h, sel, rec, gaps


    def scheme_legend(ax, **kwargs):
        handles = [S.h_state(label=r"$H$ eigenstates")]
        handles += [Line2D([], [], color=c, marker=m, label="Scheme " + label)
                    for _, c, m, label in SCHEMES]
        ax.legend(handles=handles, **kwargs)


    def single_panel():
        fig, ax = plt.subplots(figsize=(S.COLUMN, 2.46))
        fig.subplots_adjust(left=.165, right=.965, top=.965, bottom=.168)
        return fig, ax


    def size_plot(bounds=BOUNDS):
        fig, ax = single_panel()
        ax.axvspan(15, bounds[1], color=S.SHADE, zorder=0, lw=0)
        ax.set(xlim=bounds, xticks=NS, xlabel=r"$N$")
        return fig, ax


    def draw_series(ax, sizes, rec, field, both, *, open_shift=SHIFT):
        handles = {}
        for key, color, marker, _ in SCHEMES:
            for idx in ((1, 2) if both else (0,)):
                y = [abs(rec[n, key][idx][field]) for n in sizes]
                x = np.array(sizes) + (open_shift if idx == 1 else SHIFT)[key]
                line, = ax.plot(x, y, color=color, ls=":" if idx == 1 else "-", lw=.95, zorder=2)
                points, = ax.plot(x, y, color=color, marker=marker, ls="none",
                                  mfc="white" if idx == 1 else color, ms=3.7, mew=.8, zorder=3)
                handles[key, idx] = (line, points)
        return handles


    def save(fig, name):
        fig.align_ylabels()
        target = DEST / f"fig_{name}_v2.pdf"
        fig.savefig(target, metadata={"CreationDate": None})
        plt.close(fig)
        print(target)


    def compare(ax, rows):
        bounds = (.91, 1.49)
        ax.plot(bounds, bounds, '--', lw=.85, color=S.GREY, zorder=1)
        for name, color, marker, label in SCHEMES:
            key = name[-1]
            x, y = [], []
            for row in rows:
                ising = (row['model'].startswith('Ising') and row['coefficient']=='sse'
                         and row['probe']=='z' and int(row['N']) in (10,12,14,16,18))
                vector = row['model']=='O3' and row['coefficient']=='phiphit'
                if ising or vector:
                    x.append(float(row['H']))
                    y.append(float(row[key]))
            assert len(x)==26
            ax.plot(x,y,ls='none',marker=marker,color=color,ms={'C':4.1,'G':3.8,'F':2.8}[key],
                    mfc=color if key=='F' else 'none', mew=.7, label=label)
        ax.legend(loc="lower right", ncol=3, columnspacing=.85, handlelength=1.0)
        ax.set(xlim=bounds, ylim=bounds, xticks=np.arange(1,1.5,.1), yticks=np.arange(1,1.5,.1))
        S.finish(ax,r'$|f_{\rm rec}|$',r'$|f_H|$')
        for x,y,label,tx,ty in [
                (.957,.957,r'$O(3),\ n^\phi$',.997,1.18),
                (1.042,1.052,r'Ising, $n^z$',1.21,1.070),
                (1.394,1.395,r'$O(3),\ n^t$',1.225,1.395)]:
            ax.annotate(label,xy=(x,y),xytext=(tx,ty),ha='center',va='center',fontsize=7.75,
                        arrowprops=dict(arrowstyle='-',color='.4',lw=.6,shrinkB=5))


    def verify_and_save_curves(h,sel,rec,gaps,rows):
        """Check the plot data against the table grid and archive unrounded values."""
        grid = {(int(r['N']), r['coefficient'],r['probe'],r['rec_state']):r
                for r in rows if r['model']=='IsingA'}
        def check(n, coef, probe, proj, key, value):
            row=grid[n,coef,probe,'projected' if proj else 'unprojected']
            x=row[key]
            tol=0.500001*10**(-len(x.split('.')[1]))
            if abs(float(x)-abs(value))>tol:
                raise ValueError((row,key,value))
        records=[]
        for n in NS:
            for coef, probe in [('sse','z'), ('ssT','z'), ('eeT','x')]:
                check(n,coef,probe,False,'H',h[n]['f_'+coef])
            check(n,'ssT','z',True,'H',sel[n]['f_ssT'])
            check(n,'eeT','x',True,'H',sel[n]['f_eeT'])
            records.append((n,'H',abs(h[n]['f_sse']),abs(h[n]['f_ssT']),sel[n]['f_ssT'],
                            abs(h[n]['f_eeT']),sel[n]['f_eeT'],'',''))
            for key,*_ in SCHEMES:
                base,raw,proj=rec[n,key]
                check(n,'sse','z',False,key[-1],base['f_sse'])
                for k,probe in [('ssT','z'),('eeT','x')]:
                    check(n,k,probe,False,key[-1],raw['f_'+k])
                    check(n,k,probe,True,key[-1],proj['f_'+k])
                records.append((n,key[-1],abs(base['f_sse']),abs(raw['f_ssT']),
                                abs(proj['f_ssT']),abs(raw['f_eeT']),abs(proj['f_eeT']),
                                raw['w_d2e'] if n in ED else '',proj['w_d2e'] if n in ED else ''))
        with (DEST/'data_v2'/'ising_curves.csv').open('w',newline='') as out:
            writer=csv.writer(out,lineterminator='\n')
            writer.writerow(['N','states','sse','ssT','ssT_selected_or_projected','eeT',
                             'eeT_selected_or_projected','w_d2e','w_d2e_projected'])
            writer.writerows(records)
        with (DEST/'data_v2'/'ising_ward.csv').open('w',newline='') as out:
            writer=csv.writer(out,lineterminator='\n')
            writer.writerow(['N','states','Delta_sigma','Delta_epsilon','OPE_ratio','gap_ratio',
                             'OPE_ratio_before'])
            for n,key,_,ss_before,ssT,ee_before,eeT,_,_ in records:
                g = gaps[n,key]
                writer.writerow([n,key,g['s'],g['e'],ssT/eeT,g['s']/g['e'],ss_before/ee_before])


    def main():
        S.apply()
        h, sel, rec, gaps = collect()
        with (DEST/'data_v2'/'ope_3d.csv').open() as src:
            rows = list(csv.DictReader(src))
        verify_and_save_curves(h,sel,rec,gaps,rows)
        if "--even-only" in sys.argv:
            draw_even(h, sel, rec)
            return
        fig, a = size_plot()
        a.plot(NS, [abs(h[n]["f_sse"]) for n in NS], "-o", color=S.INK, zorder=4)
        draw_series(a, NS, rec, "f_sse", False)
        S.bootstrap(a, 1.0519, 18.45)
        a.set_ylim(.993, 1.061)
        S.finish(a, r"$|f_{\sigma\sigma\epsilon}(N)|$")
        scheme_legend(a, loc="lower right", bbox_to_anchor=(1, .11), ncol=2, columnspacing=.8,handlelength=1.45)
        for x, label in [(11.25, "ED"), (16.8, "DMRG")]:
            a.text(x, .996, label, color="#555555", fontsize=7, ha="center", va="bottom")
        save(fig, "ope")

        fig, comparison = single_panel()
        compare(comparison, rows)
        save(fig, "comparison")

        draw_odd_stress(h, sel, rec)

        # The overlap series contains only the four ED sizes.
        fig, b = single_panel()
        b.set(xlim=(ED[0]-.68, ED[-1]+.68), xticks=ED, xlabel=r"$N$")
        handles = draw_series(b, ED, rec, "w_d2e", True,
                              open_shift={"grow_C": -.45, "grow_G": 0., "F": .45})
        b.set_ylim(0, .152)
        S.finish(b, r"$|\langle\partial^2\epsilon_H|T\rangle|^2$")
        stress_legend(b, handles, y=.841, x_offset=.17)
        save(fig, "overlap")

        draw_even(h, sel, rec)


    def stress_legend(ax, handles, eigenstate=None, selected=None, *, y=.097, x_offset=0.):
        """Use the plotted line and marker pairs for both states of every scheme."""
        opts = dict(loc="center", borderpad=0, borderaxespad=0, labelspacing=.48,
                    handlelength=2.55, fontsize=8)
        for x, (key, _, _, label) in zip((.255, .403, .551), SCHEMES):
            x += x_offset
            ax.text(x, y+.106, label, transform=ax.transAxes, ha="center", va="center", fontsize=8.5)
            pair = [handles[key, i] for i in (1, 2)]
            column = ax.legend(pair, ["", ""], bbox_to_anchor=(x, y),
                               handletextpad=0, **opts)
            if eigenstate is not None or key != SCHEMES[-1][0]:
                ax.add_artist(column)
        for row, label in zip((y+.043, y-.042), (r"$|T_{\rm rec}\rangle$", r"$|T_{\rm proj}\rangle$")):
            ax.text(.15+x_offset, row, label, transform=ax.transAxes, ha="right", va="center", fontsize=8)
        if eigenstate is not None:
            ax.legend([eigenstate, selected], [r"$|T_H\rangle$", r"$|T_{\rm sel}\rangle$"],
                      bbox_to_anchor=(.826, y), **opts)


    def draw_odd_stress(h, sel, rec):
        fig, a = size_plot(bounds=(7.26, 18.74))
        eigenstate, = a.plot(NS, [abs(h[n]["f_ssT"]) for n in NS], "-o", color=S.INK, zorder=4)
        selected, = a.plot(NS, [sel[n]["f_ssT"] for n in NS], ls=(0, (5, 1.6, 1, 1.6)),
                           marker="D", color=S.INK, ms=3.4, zorder=4)
        # Separate the nearly coincident open and filled squares at N=8.
        handles = draw_series(a, NS, rec, "f_ssT", True,
                              open_shift={"grow_C": -.48, "grow_G": 0., "F": .48})
        S.bootstrap(a, .3261, 18.45)
        a.set_ylim(.128, .395)
        for x, label in [(11.25, "ED"), (16.8, "DMRG")]:
            a.text(x, .387, label, color="#555555", fontsize=7, ha="center", va="top")
        S.finish(a, r"$|f_{\sigma\sigma T}(N)|$")
        stress_legend(a, handles, eigenstate, selected)
        save(fig, "T")


    def draw_even(h, sel, rec):
        fig, a = size_plot(bounds=(7.26, 18.74))
        eigenstate, = a.plot(NS, [abs(h[n]["f_eeT"]) for n in NS], "-o", color=S.INK, zorder=4)
        selected, = a.plot(NS, [sel[n]["f_eeT"] for n in NS], ls=(0, (5, 1.6, 1, 1.6)),
                           marker="D", color=S.INK, ms=3.4, zorder=4)
        handles = draw_series(a, NS, rec, "f_eeT", True,
                              open_shift={"grow_C": -.48, "grow_G": 0., "F": .48})
        S.bootstrap(a, .8892, 18.45)
        a.set_ylim(.77, 2.20)
        for x, label in [(11.25, "ED"), (16.8, "DMRG")]:
            a.text(x, .796, label, color="#555555", fontsize=7, ha="center", va="bottom")
        S.finish(a, r"$|f_{\epsilon\epsilon T}(N)|$")
        stress_legend(a, handles, eigenstate, selected, y=.832, x_offset=.014)
        save(fig, "even")

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


@section
def ising_density_control():
    """Reproduce the direct density-state comparison for the four Ising models.

[research file: eb_drec/full_modular/figs/ising_density_control.py]
    """
    import ast
    import csv
    import json
    from pathlib import Path

    import numpy as np

    FM = Path(fuzzy.work_file('eb_drec/full_modular/figs/ising_density_control.py')).resolve().parents[1]
    ROOT = FM.parent
    OUT = ROOT / "prl/two_column_letter/export_2026-12-02/data_v2"


    def compare(model, labels, grid):
        chi = 2400 if model == "A" else 2000
        source = ("kbar_mps_N18_chi2400_dipF" if model == "A"
                  else f"mps_{model}_N18_chi2000_F")
        with np.load(FM / "data" / f"{source}.npz") as d:
            gram, z, c = d["G0"], d["R_z0"], d["C"]
            scalar = (d["L"] == 0) & (d["P"] == 1)
            even = scalar & (d["z2"] == 1)
            odd = scalar & (d["z2"] == -1)
            caps = {i: d[f"kbar{i}"] for i in (7, 8, 9, 10)}
            assert int(d["N"]) == 18 and int(d["chi"]) == chi
        basis = np.eye(len(gram))
        vac, x0, z0, zz = (basis[labels.index(key)] for key in
                           (None, ("1b", "x", 0), ("1b", "z", 0), ("2b", "z", 0, "z", 0, 0)))

        def normalize(u):
            return u / np.sqrt(u @ gram @ u)

        def direct(u):
            epsilon = normalize(u - vac * (vac @ gram @ u))
            sigma = normalize(z0)
            return abs((sigma @ z @ epsilon) / (vac @ z @ sigma))

        x = vac @ gram @ x0
        x2 = x0 @ gram @ x0
        z2 = z0 @ gram @ z0
        z4 = zz @ gram @ zz
        z2x = zz @ gram @ x0
        fx = abs(z2x - z2*x) / (z2*np.sqrt(x2 - x*x))
        fzz = np.sqrt(z4/z2**2 - 1)
        np.testing.assert_allclose([fx, fzz], [direct(x0), direct(zz)], rtol=2e-6)

        # Repeat the diagonalizations in exactly the same trial space.
        h = 2/18
        u = np.array([2*h, h, 0.])
        s = np.sqrt(1-u*u)
        v = np.pi*(1-u)**2/(2*s)
        operators = {}
        for name, curvature in (("C", u), ("G", u*u/s)):
            w = np.linalg.solve([v, 2*np.pi*s, 2*np.pi*curvature], [1., 0., 0.])
            operators[name] = sum(wi*caps[i] for wi, i in zip(w, (7, 8, 9)))
        operators["F"] = (caps[10]-caps[8])*np.sqrt(1-h*h)/(2*np.pi*h)
        m = {i: caps[9-i]*np.sqrt(1-(i*h)**2) for i in (-1, 0, 1, 2)}
        np.testing.assert_allclose(operators["G"]-operators["F"],
            (m[2]-3*m[1]+3*m[0]-m[-1])/(2*np.pi*h), atol=1e-11, rtol=0)

        href = ROOT / "examples/ising_variants/dmrg" / f"{model}_N18_chi2000_H.json"
        estimates = {"H": abs(json.loads(href.read_text())["ope_H"]["f_sse"])}
        for key, op in operators.items():
            # c maps the orthonormal coordinates of op back to the raw basis.
            def states(block):
                return c[:, block] @ np.linalg.eigh(op[np.ix_(block, block)])[1]
            vacuum, epsilon = states(even)[:, :2].T
            sigma = states(odd)[:, 0]
            estimates[key] = abs((sigma @ z @ epsilon)/(vacuum @ z @ sigma))
        for key, f in estimates.items():
            np.testing.assert_allclose(f, float(grid[key]), rtol=0, atol=5.001e-5)
        return dict(model=model, N=18, chi=chi, X=x, X2=x2, Z2=z2, Z4=z4,
                    Z2X=z2x, direct_x=fx, direct_zz=fzz, **estimates)


    def main():
        labels = [ast.literal_eval(key) for key in
                  json.loads((ROOT / "data/rawlabels_N8_xz.json").read_text())]
        with (OUT / "ope_3d.csv").open() as stream:
            grid = {r["model"]: r for r in csv.DictReader(stream)
                    if r["N"] == "18" and r["coefficient"] == "sse" and r["probe"] == "z"}
        rows = [compare(name, labels, grid["Ising"+name]) for name in ("A", "B", "V2", "MV")]
        for row in rows:
            print(row["model"], *(f"{100*(row[k]/row['H']-1):+.2f}"
                                  for k in ("direct_x", "direct_zz", "C", "G", "F")))
        with (OUT / "ising_density_control.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def _run():
        main()

    def cli(argv):
        sys.argv = list(argv)
        _run()
    return namespace(locals(), globals())


STEPS = {'make_figs_v2': make_figs_v2,
         'ising_density_control': ising_density_control}
REPORT = []

if __name__ == '__main__':
    fuzzy.cli(__file__, STEPS, REPORT)
