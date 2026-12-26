# QMA-completeness of uniform XXZ chains and dilute repulsive Fermi-Hubbard chains

**Peiwei Wu** and **Qian Peng** (corresponding author, [zxcipo753@gmail.com](mailto:zxcipo753@gmail.com))  
Preprint · December 26, 2026

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/qma-completeness-uniform-1d-xxz-hubbard-chains)

We study the **total ground energy** of an explicitly listed open chain of $N$ sites. The input contains rational vector fields and rational thresholds $a<b$. Deciding between energy at most $a$ and energy at least $b$ is QMA-complete with an inverse-polynomial promise gap for the following two families. Fixed real couplings are polynomial-time computable, and fields use Pauli units and Euclidean norms.

## Fixed repulsion with only magnetic fields

In the spin-$1/2$ Fermi-Hubbard chain the hopping is one and the repulsion $U>0$ is fixed independently of $N$. The only site-dependent terms are magnetic fields. For any fixed rational $0<\eta\le1$, Theorem 2 allows the restriction

$$
\max_x\lVert b_x\rVert_2\le N^{-1+\eta}.
$$

The input specifies the particle number $2\le m\le N$. Spin is unrestricted. The hard instances have $m/N\to0$. No programmable scalar potential is available.

Section 7 derives the exchange at fixed $U$. In spatial order, hopping onto an occupied site contracts a spin singlet. The cumulative current across a cut controls this amplitude. A lower bound separates competing states, and a trial state extends the singlet amplitude over nearby relative positions to attain the exchange energy. A staggered magnetic field supplies the confinement. For **half filling**, Corollary 1 instead uses $U=N^C$ with a sufficiently large fixed $C$.

## Uniform XXZ exchange

Every bond is $XX+YY+sZZ$. For any fixed real anisotropy $s$ as above and any fixed integer $d_0\ge4(1+|s|)$, Theorem 1 gives the field bound $4d_0+2$. For $s\ge-1$ and fixed rational $0<\eta\le2$, it also permits

$$
\max_j\lVert h_j+2(1+s)e_z\rVert_2\le N^{-2+\eta}.
$$

The center is zero at $s=-1$, $-2e_z$ for XY exchange, and $-4e_z$ at $s=1$. Section 2 uses a steeper spatial profile for $s<-1$ to control attractive clusters. In this range the result gives a constant field bound.

## Relation to the companion paper

[Peng and Wu, *QMA-completeness of uniform Heisenberg chains with vanishing field perturbations*](https://doi.org/10.5281/zenodo.25645967) proves the two isotropic cases and the intermediate uniform XY problem with polynomial fields. Its ferromagnet corresponds to $s=-1$ after alternating $Z$ conjugation. Sections 3–5 reproduce that construction, including the occupation encoding adapted from [Gharibian, Karaiskos and Rudolph](https://arxiv.org/abs/2612.40049). The new reductions are the extension to anisotropic XXZ, including the sharper field restriction for XY, and the dilute magnetic-only comparison at fixed repulsion.

Section 6.1 gives explicit polynomial penalties for the [eight-state hardness theorem](https://doi.org/10.26421/QIC13.9-10-1), following [Section 7.2, footnote 3 of Gharibian, Karaiskos and Rudolph](https://arxiv.org/pdf/2612.40049#page=26). For a history with $T$ configurations, each projection loss is at most $1/(8T)$.

## Reproducing the finite checks

The script uses Python 3 and SymPy. The tested environment used Python 3.13.5, SymPy 1.14.0 and gmpy2 2.3.2. The optional gmpy2 package accelerates the largest rational sums. The script reads no data files and makes no network requests. Use a virtual environment so the isolated interpreter can find the dependencies.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install sympy==1.14.0
python3 -I -B -W error verify.py
~~~

A successful run prints 27 lines beginning with `PASS` and ends with `All finite checks passed.`

| Calculation | What the script checks |
| --- | --- |
| Spin reduction | The doublet Gram matrix and squared oriented volume, 392 frame cases, five mediators, the dimer, fourth-order terms and the shared-terminal correction. It checks 64 moment nodes and 16,384 readout nodes. |
| XXZ profiles | Short-chain extensions and adjacent minors, bit-string energies and logical sectors on 13 and 17 sites, plus scalar sums, rounding and decision thresholds at 139,297 sites for both profiles. |
| Fermion signs | The outgoing collision map, ideal contact Gram matrix and half-filled hopping square at two, three and four particles. The test spaces for the outgoing map need only be invariant. |
| Spatial and magnetic calculations | Exact wells and trial extensions at 79 and 137 sites, a symbolic staggered identity, a four-site two-particle congruence and selected inequalities in the final error estimates. |

Section 9 distinguishes these finite assertions from the analytic estimates for all lengths. The script does not diagonalize the large many-body Hamiltonians, implement the complete reduction or certify QMA soundness.

## Building the paper

Run the following command in the repository root with [Tectonic](https://tectonic-typesetting.github.io/) installed. The tested build used Tectonic 0.17.0. The bibliography and figure are included in the source.

~~~sh
tectonic main.tex
~~~

## License

The [license file](LICENSE) gives CC BY 4.0 for the manuscript, LaTeX source and documentation, and MIT for the verification script. The spin-chain proofs and tests adapt material from the [Heisenberg companion](https://github.com/zxcipo753/qma-completeness-uniform-1d-heisenberg-vanishing-fields). The XXZ profiles, Hubbard calculations and verification scope are described above.
