# Entanglement bootstrap on the fuzzy sphere: structure constants from the ground state

Code and data for the paper titled *Structure constants in conformal field theories from entanglement bootstrap*,
[arXiv:2612.29315](https://arxiv.org/abs/2612.29315).

The method rebuilds the dilatation operator of a CFT from the rotation-averaged modular Hamiltonians
K = −log ρ of polar caps of a single ground state on the fuzzy sphere. Two schemes, C and G, combine three caps
with geometric weights; scheme F uses the full modular Hamiltonian K_A − K_Ā. Low-lying states come from density
modes acting on the ground state. OPE coefficients then follow from matrix elements between these reconstructed
states, and every estimate is compared with the eigenstates of the microscopic Hamiltonian H.

## Citation

If you use this code or data, please cite

> J. Naskar, *Structure constants in conformal field theories from entanglement bootstrap*,
> [arXiv:2612.29315](https://arxiv.org/abs/2612.29315) [hep-th].

```bibtex
@article{Naskar:2612.29315,
    author = "Naskar, Joydeep",
    title = "{Structure constants in conformal field theories from entanglement bootstrap}",
    eprint = "2612.29315",
    archivePrefix = "arXiv",
    primaryClass = "hep-th",
    month = "12",
    year = "2026"
}
```

## Layout

Three shared files hold the code that every model uses. Each model has one Python file and one JSON file.

| file | contents |
|---|---|
| `fuzzy.py` | fuzzy-sphere engine: Wigner symbols, pseudopotentials, Fock bases, fast operator builders, the Ising spectrum, the O(N) family (`onmodel`), the Z₂ twist model (`twist`); also the data store and the command line |
| `bootstrap.py` | cap modular Hamiltonians and schemes C, G (`drec`), ground-state trial space (`gs_scale`), OPE estimators (`ope_gs`, `ope_mixing`), scheme F (`fm_drec`) |
| `dmrg.py` | the TeNPy model of the fuzzy sphere (`dmrg_twist`), caps as MPS bonds (`mps_drec`, `mps_dipole`), Hamiltonian-side DMRG (`hdmrg_ope`), the O(N)-general DMRG reconstruction (`mps_on`) and its scheme-F analysis (`fm_on_mps`) |
| `ising.py`, `ising.json` | 3d Ising, Hamiltonians A, B, V2 and MV; ED to N = 14, DMRG at N = 16 and 18 |
| `o2.py`, `o2.json` | 3d O(2) Wilson–Fisher |
| `o3.py`, `o3.json` | 3d O(3) Wilson–Fisher |
| `free_scalar.py`, `free_scalar.json` | 3d free complex scalar, the exact control |
| `potts.py`, `potts.json` | 3d three-state Potts transition |
| `yang_lee.py`, `yang_lee.json` | 3d Yang–Lee, transition-matrix construction |
| `five_d.py`, `five_d.json` | fuzzy four-sphere: 5d free scalar at I = 2, orbital-cut control, two-cap test at I = 3, 5d Yang–Lee |
| `figures.py`, `figures.json` | the five figures and the `data_v2` tables of the draft |

Each file is made of sections. A section is one research script, kept verbatim apart from three mechanical
changes. Imports of other scripts become calls to their sections. Paths built from `__file__` point into `work/`.
A few calls that started another Python process now run the target section, and each such change is marked
`# was:` in the code. The docstring of every section names the research file it came from.

## Running a step

```bash
python ising.py                    # lists the steps
python ising.py ope_gs 8           # = python -B ope_gs.py 8 in the original folder
EB_SAVE=1 python potts.py pdrec 10 # environment switches work as before
```

A step takes exactly the arguments of the research script it came from; each step's docstring gives the usage.
Before a step runs, every stored file is written into `work/`, a git-ignored mirror of the research tree, so the
scripts read and write the paths they always used. After the step, the text files (`.json .csv .txt .md .tex`) it
created or changed are folded back into the JSON file that holds them, or into the JSON file of the model that ran.
Large binaries (ED vectors, MPS states, `.npz` caches) stay in `work/` and are rebuilt by the steps that make them.
A few small `.npz` files that tables are computed from, such as the reduced matrices of the long DMRG runs, are stored
byte for byte. So are the two pickled I = 3 Hamiltonians in `five_d.json`.

`git diff` on a JSON file after a step therefore shows exactly what a rerun changed.

## What each file reproduces

| model file | in the Letter | main steps |
|---|---|---|
| `ising.py` | Secs. V–VI, Figs. 1–5, App. A, B, C.1 | `ope_gs`, `ope_desc`, `ope_mixing`, `fm_drec`, `fm_desc_model`, `mps_drec`, `hdmrg_ope`, `run_model` (models B, V2, MV), `fm_mps`, `make_tables`, `manuscript_rows` |
| `o2.py` | App. C.2 | `o2_drec`, `o2_analyze`, `o2_tproj`, `fm_o2`, `fm_o2_desc`, `mps_on o2wf ...`, `o2_tables` |
| `o3.py` | App. C.3 | `o3_drec`, `o3_tproj`, `o3_tsel`, `fm_o3`, `o3_mps`, `o3_mps_analyze`, `make_tables` |
| `free_scalar.py` | App. C.4 | `exact`, `hspec`, `drec3`, `analyze3`, `admix`, `fm_free`, `make_tables` |
| `potts.py` | App. C.5 | `pdrec`, `offline`, `fm_potts`, `potts_mps`, `potts_mps_analyze`, `fm_potts_mps_analyse`, controls, `make_tables` |
| `yang_lee.py` | App. E.1–E.2 | `yl_drec`, `yl_scan`, `yl_ope`, `yl_ope_analyze`, `yl_basis_cutcheck`, `yl_n14`, `yl14_analyze` |
| `five_d.py` | App. D, E.3 | `s4_drec`, `s4_ope_full`, `s4_desc`, `s4_drec_fibre`, `soft_single`, `soft_runs`, `s1_gate`, `s2_rough`, `s4_yl`, `make_s4_tables_v2` |
| `figures.py` | Figs. 1–5, `data_v2` | `make_figs_v2`, `ising_density_control` |

`make_figs_v2` reads one ED archive that is too large to store. Rebuild it first.

```bash
python ising.py run_drec 8 100000
```

```bash
python figures.py make_figs_v2
```

The five PDFs are written to `work/eb_drec/prl/two_column_letter/export_2026-12-02/`.

## Environments

The DMRG steps and anything that imports numba need TeNPy 0.10 and numba. Everything runs in such an
environment; `requirements.txt` lists the versions used. The ED-only steps were run with numpy 2.0 and scipy 1.13
in the original work, the DMRG steps with numpy 1.25 and scipy 1.16. The docstring at the top of each model file
calls the second the quantum environment and the first the venv, and says which one produced its stored numbers. The
two give results that differ at about 10⁻⁷ for the floored cap spectra, and eigenvector signs may differ. OPE
magnitudes, fidelities and dimensions are unaffected; signed overlaps are a phase convention.

Memory is the limit, not CPU. Ising ED at N = 14 needs 3.5–7 GB, DMRG at bond dimension 2000–2400 needs 3–5 GB,
and the 5d three-density OPE step needs 4.4 GB.

## Checks made on this package

Each step below was rerun from the package and compared with the stored output of the original scripts.

| step | env | result |
|---|---|---|
| `ising run_drec 8 100000` | numpy 2 | archive bit-identical |
| `ising ope_gs 8`, `ope_desc 8`, `ope_mixing 8`, `audit_C_alpha_scan 8` | numpy 1.25 | identical |
| `ising fm_drec 8 1e-10,1e-14,1e-18`, `fm_desc_model A 8` | numpy 2 | identical numbers |
| `o2 o2_drec 8 even`, then `fm_o2 8` | numpy 1.25 | arrays within 6·10⁻¹⁰, OPE estimates within 3·10⁻¹¹ (relative) |
| `o3 o3_drec 6 30`, then `fm_o3 6` | numpy 1.25 | within 6·10⁻¹⁰; scheme F identical |
| `free_scalar hspec 8`, `drec3 8`, `analyze3 8 std --json` | numpy 1.25 | within 4·10⁻¹² |
| `free_scalar fm_free 9 1e-10,1e-14` | numpy 1.25 | within 10⁻⁹ |
| `potts pdrec 8` | numpy 1.25 | identical |
| `potts fm_potts 8 1e-10,1e-14` | numpy 1.25 | within 10⁻⁹ |
| `potts potts_mps_analyze 13 2000 1e-10`, `fm_potts_mps_analyse 13 2000` | numpy 1.25 | identical |
| `yang_lee yl_ope_analyze` | numpy 2 | identical |
| `yang_lee yl_ope 8 9.7668` | numpy 2 | \|C\| within 5·10⁻⁹; reconstructed signs flipped (phase convention) |
| `five_d make_s4_tables_v2` | numpy 2 | the four `.tex` tables identical |
| `S4_THREE=1 S4_SUFFIX=_hx5.454 five_d s4_ope_full` | numpy 2 | within 6·10⁻¹² |
| `figures make_figs_v2`, `ising_density_control` | numpy 2 | five PDFs byte-identical, CSV files identical |

In the comparisons above, only residuals at the roundoff level (10⁻¹³ to 10⁻²⁰) differ by more than the quoted
tolerance. The long DMRG runs, the N = 14 ED runs and the I = 3 DMRG were not rerun; their outputs are stored.
