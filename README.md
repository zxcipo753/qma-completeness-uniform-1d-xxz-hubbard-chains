# QMA-completeness of uniform XXZ chains and dilute repulsive Fermi-Hubbard chains

**Peiwei Wu** and **Qian Peng** (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au))
First release · December 26, 2026

[Manuscript source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff) · [First release on Zenodo](https://doi.org/10.5281/zenodo.25646851)

The input explicitly lists rational vector fields on an open chain of $N$ sites and rational energy thresholds $a<b$. The promise concerns **total ground energy**. All fixed real couplings are polynomial-time computable. Field norms are Euclidean, in Pauli units. The reductions are deterministic and polynomial in the bit model for fixed parameters.

## Dilute repulsive Fermi-Hubbard chains

Hopping is one, the repulsion $U>0$ is fixed, and the input specifies the particle count $2\le m\le N$. There is no spin constraint or programmable chemical potential. Theorem 2 proves QMA-completeness with the following simultaneous restrictions for fixed rational exponents.

| Quantity | Restriction |
| --- | --- |
| Magnetic fields | $\max_x\lVert b_x\rVert_2\le N^{-\nu}$ for $0\le\nu<3/2$ |
| Promise gap | $b-a\ge N^{-\xi}$ for $\xi>2\nu$ |
| Number of particles | $m\le N^\delta$ for any $\delta>0$ |
| Field support | $b_x=0$ for $x>N^\omega$ for any $\omega>2\nu/3$ |

For example, fields of norm at most $1/N$ can be confined to the first $\lfloor N^{3/4}\rfloor$ sites for any fixed gap exponent above two. The hard family has $m/N\to0$ with growing $m$. At constant $m$ the whole sector has polynomial dimension. Corollary 1 treats half filling separately with growing repulsion $U=N^C$.

Section 7 bounds the outgoing singlet amplitude using the current across a cut and matches its energy gain with a trial state spread over relative positions. An oscillating magnetic field confines the electrons. A prefix determinant computes the leading error on ordered spins and supplies a longitudinal correction in each well. On an appended interval with no fields the occupied orbitals decay geometrically. Section 8 uses this decay to choose the physical length while keeping unit hopping at the interface.

## Uniform XXZ bonds

Every bond is $XX+YY+sZZ$. Theorem 1 gives QMA-completeness for any fixed rational field cap strictly above $2(1+s)$ when $s\ge-1$ or $2\sqrt{s^2-1}$ when $s<-1$. For $s\ge-1$ one may also require

$$
\max_j\lVert h_j+2(1+s)e_z\rVert_2\le N^{-2+\eta},
\qquad 0<\eta\le2
$$

for any fixed rational $\eta$. The center is zero at $s=-1$, $-2e_z$ at XY exchange and $-4e_z$ at $s=1$. The promise gap is inverse polynomial. These are sufficient parameter ranges. The reductions give no matching necessity bounds.

## Relation to earlier work

[Peng and Wu](https://doi.org/10.5281/zenodo.25645967) prove the two isotropic cases and the intermediate XY result with polynomial fields. Sections 3–5 reproduce the spin reductions, including the occupation encoding adapted from [Gharibian, Karaiskos and Rudolph](https://arxiv.org/abs/2612.40049). Section 6.1 accounts for the history length in the [eight-state source theorem](https://doi.org/10.26421/QIC13.9-10-1). For $T$ configurations the three projection losses are each at most $1/(8T)$.

## Source revision and first release

The [archived first release](https://doi.org/10.5281/zenodo.25646851) of December 26, 2026 proves the Hubbard field bound $N^{-1+\eta}$ with $0<\eta\le1$ and dilution $m/N\to0$. Its PDF describes that result. This source revision adds the long-period field, the ordered-spin correction, the field-free interval, the joint bounds above and the sharper constant for strong XXZ attraction. The stronger statements belong to this revision. This directory contains the source for the revised paper. A corresponding PDF has yet to be built.

## Reproducing the finite checks

Python 3 and SymPy suffice. The checks use exact arithmetic, read no data files and make no network requests. The optional gmpy2 package accelerates large rational sums.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install sympy==1.14.0
python3 -I -B -W error verify.py
~~~

The script checks spin gadgets and profiles, including fourth-order terms with a shared terminal, then fermionic signs, spatial identities, magnetic congruences, ordered probabilities and the field-free interface. A successful run ends with "All finite checks passed." Section 9 distinguishes these tests from the analytic separation, energy comparisons and complexity proof. The script does not implement the entire reduction.

## Building the paper

The bibliography and figure are included in the source. With [Tectonic](https://tectonic-typesetting.github.io/) installed, run the following in the repository root.

~~~sh
tectonic main.tex
~~~

## License

The [license file](LICENSE) gives CC BY 4.0 for the manuscript, LaTeX source and documentation, and MIT for the verification script. The spin proofs and tests adapt material from the [Heisenberg companion](https://github.com/zxcipo753/qma-completeness-uniform-1d-heisenberg-vanishing-fields).
