# Exact certificate for the saved synthetic C2 run

For every unordered pair, let

\[
L_{ij}=\operatorname{TLB}_2^{C_2^2}(\mathbb X_i,\mathbb X_j),
\qquad
U_{ij}=\widehat d_{\mathrm{GW},2}^{C_2}(\mathbb X_i,\mathbb X_j).
\]

`L` is solved globally as a finite linear assignment. `U` is the Haar-averaged
cost evaluated at the raw ordinary uniform coupling returned by the multistart
nonconvex solver over all couplings. The averaged-cost characterization of
equivariant GW makes this a feasible upper bound without averaging the returned
coupling. Hence

\[
L_{ij}\le d_{\mathrm{GW},2}^{C_2}(\mathbb X_i,\mathbb X_j)\le U_{ij}.
\]

## Pairwise brackets

| subset | pairs | exact value certified (`L=U`) | median `L/U` | median relative width |
|---|---:|---:|---:|---:|
| all | 1770 | 137 | 0.884836 | 0.115164 |
| same action | 570 | 107 | 0.990301 | 0.009699 |
| different action | 1200 | 30 | 0.860095 | 0.139905 |

- Lower-bound violations above tolerance: 0.
- Maximum numerical `L-U`: 7.248e-14.
- A reported local value is globally certified pairwise whenever `L=U`
  (within the stated numerical tolerance).

## Classification certificates

For class `c`, sort all eligible pairwise distances to references in that
class.  The mean of the `k` smallest lower bounds is a lower bound on the exact
`k`-neighbour class score, and the mean of the `k` smallest feasible upper
bounds is an upper bound.  Therefore

\[
U_{i,c}<\min_{c'\ne c}L_{i,c'}
\quad\Longrightarrow\quad
c\text{ is the exact-distance prediction}.
\]

| evaluation | protocol | upper-score accuracy | lower-score accuracy | certified correct | minimum certificate margin |
|---|---|---:|---:|---:|---:|
| base-excluded | genuine 1-NN | 1.000 | 1.000 | 60/60 | 0.021285 |
| base-excluded | saved 3-nearest/class mean | 1.000 | 1.000 | 60/60 | 0.020988 |
| held-out-family | genuine 1-NN | 1.000 | 1.000 | 60/60 | 0.012460 |
| held-out-family | saved 3-nearest/class mean | 1.000 | 1.000 | 60/60 | 0.012113 |

The `k=1` rows are genuine 1-NN. The `k=3` rows reproduce the saved protocol:
average the three closest eligible references within each action class, then
choose the smallest class mean. Only the decisions counted as certified are
guaranteed for the unknown globally optimal `C2-GW` distances. Other decisions
remain observations from the saved local upper bounds. Pairwise global
optimality is claimed only for intervals whose endpoints agree within the
stated tolerance.
