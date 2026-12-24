# UnigraphCheck

Check whether a **typed network** is *unigraphical* — i.e. whether it is the
unique graph (up to isomorphism) realising its degree/type constraints. In the
self-assembly setting this answers whether a given set of typed building blocks
assembles into a **single** target structure rather than a mixture.

Given a graph whose vertices carry type labels (and, optionally, a binding
matrix), the tool reports one of:

- **unigraphical** — the design self-assembles uniquely;
- **not unigraphical** — an alternative assembly exists;
- **unknown** — the degree-sequence pruning is inconclusive at this specificity
  and numerical methods are required.

In the case where numerical tools are required, the file ***numerical_unigraphicality.py*** can be used, which implements linear programming to determine unigraphicality. Additionally, the numerical tool can handle cases where not all nodes are at capacity.

## How it works

In the language of the paper, a system is described by a **design set**
`D = (N, C, O)`: the component vector `N` (how many copies of each type), the
capacity vector `C` (degree of each type), and the binding matrix `O`. This tool
takes a realised typed graph — `N` and `C` are read off the graph, and `O` is
either supplied or inferred — and asks whether `D` admits a unique network
(`|F| = 1`, self-assembly).

The check uses two regimes, selected automatically from the design set's
*specificity* `psi ∈ [0, 1]` (`psi = 0`: any node may connect to any other;
`psi = 1`: each binding site accepts only one type):

- **Fully specific limit (`psi == 1`)** — decided exactly via the *biregular
  decomposition* of the "O-graph": each regular/biregular sub-block must itself
  be a unigraph, and the O-graph must decompose into a forest of orientable
  arborescences.
- **Non-specific (`psi == 0`)** — decided exactly. The degree sequence must be
  a unigraph (Borri, A., Calamoneri, T., & Petreschi, R. (2011)), and every swap
  of two same-degree vertices must yield a labelling equivalent to the original
  under some automorphism.
- **Semi-specific (`0 < psi < 1`)** — two tests are combined. The swap test,
  restricted to swaps that respect the binding matrix `O`, is a *necessary*
  condition: if it fails, the result is `not unigraphical`. The non-specific
  relaxation (ignoring `O`) is a *sufficient* condition: if it passes, the result
  is `unigraphical`. Otherwise the result is `unknown`, and one can turn to
  `numerical_unigraphicality.py`, which can handle any network.

## Requirements

- Python ≥ 3.9
- [NumPy](https://numpy.org/) and [NetworkX](https://networkx.org/)
- [pynauty](https://pynauty.readthedocs.io/), which wraps the C library
  [`nauty`](https://pallini.di.uniroma1.it/)
- [scipy](https://scipy.org)

## Usage

```bash
python unigraphicality.py --edges edges.txt --types X.txt [--binding O.txt]

python numerical_unigraphicality.py --edges edges.txt --types X.txt [--binding O.txt] [--capacity c.txt]
```

## Input formats

All inputs are plain whitespace-separated integer text files
(`numpy.loadtxt`-readable).

| File | Shape | Meaning |
|------|-------|---------|
| `edges` | `(E, 2)` | One undirected edge per row, as a pair of 0-based vertex indices. |
| `X` (types) | `(N, M)` | One-hot type matrix: row `i` is the type of vertex `i`; exactly one `1` per row across `M` types. |
| `O` (binding, optional) | `(M, M)` | `O[i, j]` = number of type-`j` neighbours a type-`i` vertex may bind. Inferred from the graph when omitted. |
| `C` (capacity, optional) | `(M, )` | `C[i]` = capacity of vertex type `i` |

**Requirements / assumptions:**

- Every vertex of a given type must have the same degree when using the standard tool (the design must be
  "at capacity"); otherwise the tool raises an error. Vertices of the same type need not have the same degree when using the numerical tool.
- Vertex indices in `edges` must lie in `[0, N-1]`.

## Output

`unigraphicality.py` - Prints a sentence reporting the specificity `psi` and whether the graph is
unigraphical, not unigraphical, or requires numerical methods.

`numerical_unigraphicality.py` - Prints a sentence reporting whether the system is unigraphical.

## Citation

If you use this code, please cite:

> J. van der Kolk, C. Glover, A.-L. Barabási, "Design Principles for
> Reproducible Networks" (2026).

```bibtex
@article{vanderkolk2026networkdesign,
  title   = {Design Principles for Reproducible Networks},
  author  = {van der Kolk, Jasper and Glover, Cory and Barab{\'a}si, Albert-L{\'a}szl{\'o}},
  year    = {2026}
}
```

## Note on preparation

The unigraphicality algorithm and its implementation were written by the
authors. Anthropic's Claude was used for the final tidying of this release
(renaming, docstrings, input validation, the command-line wrapper, and the
packaging/documentation files) and to help identify and fix errors in the code.
