"""Check whether a typed network is unigraphical (self-assembles uniquely).

Given a typed graph -- a graph whose vertices carry a type label -- this module
decides whether the graph is *unigraphical*: whether it is the unique graph (up
to isomorphism) realising its degree/type constraints. In the self-assembly
setting this is equivalent to asking whether the corresponding set of typed
building blocks self-assembles into a single target structure.

Two regimes are handled:

* High-specificity designs (``psi == 1``) are decided exactly via the
  biregular decomposition of the "O-graph" and a check that each connected
  component can be oriented as an arborescence (:class:`BiregularDecomposition`).
* Lower-specificity designs are decided via a swap check plus the Kleitman-type
  degree-sequence pruning of :class:`Unigraphs`. For intermediate specificity
  the pruning result may be inconclusive, in which case the answer is
  :attr:`Result.UNKNOWN` and numerical methods are required.

Inputs (see :func:`main`):
    * ``edges``: an ``(E, 2)`` integer array / whitespace file of edges.
    * ``X``: an ``(N, M)`` one-hot type matrix; row ``i`` is the type of vertex ``i``.
    * ``O`` (optional): an ``(M, M)`` integer binding matrix. If omitted it is
      inferred from the graph.

Run as a script::

    python unigraphicality.py --edges edges.txt --types X.txt [--binding O.txt]

Reference:
    J. van der Kolk, C. Glover, A.-L. Barabasi, "Design Principles for
    Reproducible Networks" (2026). See SI III for the unigraphicality
    procedure. Code and data: https://github.com/Barabasi-Lab/NetworkDesign
"""

import argparse
from enum import Enum
from itertools import combinations

import networkx as nx
import numpy as np
import pynauty as pn


class Result(Enum):
    """Outcome of a unigraphicality check."""

    YES = "unigraphical"
    NO = "not unigraphical"
    UNKNOWN = "unknown (requires numerical methods)"


class BiregularDecomposition:
    """Decide unigraphicality of a high-specificity design via its O-graph.

    The design set is unigraphical iff every diagonal (regular) subgraph
    ``S_ii`` and every off-diagonal (biregular) subgraph ``S_ij`` is itself a
    unigraph, and the resulting O-graph decomposes into a forest of
    arborescences (:meth:`check_arborescenceness`).

    Parameters
    ----------
    O : numpy.ndarray
        Square ``(T, T)`` integer O-matrix; ``O[i, j]`` is the number of type-``j``
        neighbours of a type-``i`` vertex.
    n : numpy.ndarray
        Copy number (count) of each type.
    types : nympy.ndarray
        Type labels, indexed consistently with ``O`` and ``n``.
    """

    def __init__(self, O, n, types):
        self.O = O
        self.n = n
        self.types = types
        self.G = self.construct_O_graph()

    # --- Regular unigraph families (subgraph S_ii on n vertices, degree k) ---

    def check_Kn(self, k, n):
        """Complete graph K_n."""
        return n == k + 1

    def check_On(self, k, n):
        """Empty graph O_n."""
        return k == 0

    def check_mK2(self, k, n):
        """Perfect matching / ladder-rung graph mK2."""
        return k == 1 and n % 2 == 0

    def check_cmK2(self, k, n):
        """Cocktail-party graph (complement of mK2)."""
        return n == k + 2 and n % 2 == 0

    def check_C5(self, k, n):
        """Five-cycle C5."""
        return n == 5 and k == 2

    # --- Biregular unigraph families (subgraph S_ij, degrees ka/kb, sizes na/nb) ---

    def check_Knanb(self, ka, kb, na, nb):
        """Complete bipartite graph K_{na,nb}."""
        return na == kb and nb == ka

    def check_Oanb(self, ka, kb, na, nb):
        """Empty bipartite graph O_{na,nb}."""
        return ka == 0 and kb == 0

    def check_mK1ka(self, ka, kb, na, nb):
        """Disjoint union of stars K_{1,ka}."""
        return kb == 1 or ka == 1

    def check_compK1ka(self, ka, kb, na, nb):
        """Complement of a disjoint union of stars."""
        return na == kb + 1 or nb == ka + 1

    def is_regular_unigraph(self, k, n):
        """True iff the regular graph with degree ``k`` on ``n`` vertices is a unigraph."""
        return (
            self.check_Kn(k, n)
            or self.check_On(k, n)
            or self.check_mK2(k, n)
            or self.check_cmK2(k, n)
            or self.check_C5(k, n)
        )

    def is_biregular_unigraph(self, ka, kb, na, nb):
        """True iff the biregular bipartite graph with the given parameters is a unigraph."""
        return (
            self.check_Knanb(ka, kb, na, nb)
            or self.check_Oanb(ka, kb, na, nb)
            or self.check_mK1ka(ka, kb, na, nb)
            or self.check_compK1ka(ka, kb, na, nb)
        )

    def construct_O_graph(self):
        """Build the O-graph, or return ``None`` if the design is not unigraphical.

        Each type is a node. A regular/biregular subgraph that is not itself a
        unigraph immediately rules out unigraphicality (returns ``None``).
        Non-trivial subgraphs contribute directed edges (or self-loops) whose
        orientation encodes the copy-number ordering.
        """
        G = nx.DiGraph()
        G.add_nodes_from(self.types)
        for i in range(len(self.types)):
            for j in range(i + 1):
                if i == j:  # diagonal block S_ii is regular
                    if not self.is_regular_unigraph(self.O[i, i], self.n[i]):
                        return None  # a non-unigraph block => not unigraphical
                    # Complete/empty regular blocks contribute no edge.
                    if self.check_Kn(self.O[i, i], self.n[i]) or self.check_On(self.O[i, i], self.n[i]):
                        continue
                    # Otherwise the block is a non-trivial regular unigraph: add a self-loop.
                    G.add_edge(self.types[i], self.types[i])
                else:  # off-diagonal block S_ij is biregular
                    if not self.is_biregular_unigraph(self.O[i, j], self.O[j, i], self.n[i], self.n[j]):
                        return None  # a non-unigraph block => not unigraphical
                    # Complete/empty biregular blocks contribute no edge.
                    if self.check_Knanb(self.O[i, j], self.O[j, i], self.n[i], self.n[j]) or self.check_Oanb(
                        self.O[i, j], self.O[j, i], self.n[i], self.n[j]
                    ):
                        continue
                    # Orient the edge by copy number (both directions if equal).
                    if self.n[i] >= self.n[j]:
                        G.add_edge(self.types[j], self.types[i])
                    if self.n[i] <= self.n[j]:
                        G.add_edge(self.types[i], self.types[j])
        return G

    def is_arborescent(self, g):
        """True iff component ``g`` can be oriented as an arborescence.

        The underlying undirected graph must be a tree; bidirected (undirected)
        edges are contracted, the result must be an arborescence, and there may
        be at most one self-loop, which must sit on the root (the type with the
        smallest copy number).
        """
        gnosl = g.copy()
        gnosl.remove_edges_from(nx.selfloop_edges(gnosl))

        # An arborescence's underlying undirected graph is a tree.
        if not nx.is_tree(gnosl.to_undirected()):
            return False

        # Contract bidirected (undirected) edges, represented here as pairs of
        # opposing directed edges.
        cont = True
        while cont:
            cont = False
            for u, v in list(gnosl.edges()):
                if gnosl.has_edge(v, u) and v != u:
                    nx.identified_nodes(gnosl, u, v, self_loops=False, copy=False)
                    cont = True
                    break

        if not nx.is_arborescence(gnosl):
            return False

        # At most one self-loop, and it must be on the root (smallest copy number).
        slnodes = list(nx.nodes_with_selfloops(g))
        if len(slnodes) == 0:
            return True
        if len(slnodes) > 1:
            return False
        gtypes = np.array(list(g.nodes()))
        gns = self.n[np.isin(self.types, gtypes)]
        return bool(gns[gtypes == slnodes[0]] == np.min(gns))

    def check_arborescenceness(self):
        """True iff the whole O-graph is a forest of orientable arborescences."""
        for c in nx.weakly_connected_components(self.G):
            if len(c) > 1 and not self.is_arborescent(self.G.subgraph(c)):
                return False
        return True


class Unigraphs:
    """Decide whether a degree sequence is unigraphical via Kleitman-style pruning.

    Parameters
    ----------
    d : numpy.ndarray
        Distinct degrees, sorted in decreasing order.
    m : numpy.ndarray
        Multiplicities of the corresponding degrees.

    Notes
    -----
    :meth:`pruning` consumes the sequence, so defensive copies of ``d`` and
    ``m`` are taken to keep the caller's arrays intact.
    
    This function is based on the algorithm presented in: 
    Borri, A., Calamoneri, T., & Petreschi, R. (2011). 
    Recognition of Unigraphs through Superposition of Graphs. 
    Journal of Graph Algorithms and Applications, 15(3), 323–343. 
    https://doi.org/10.7155/jgaa.00229
    """

    def __init__(self, d, m):
        self.imax = 0
        self.imin = d.size - 1
        self.n = np.sum(m)
        self.d = np.array(d, copy=True)
        self.m = np.array(m, copy=True)

    def pruning(self):
        """Repeatedly strip forced structure; return True iff the sequence is unigraphical."""
        while self.n > 0:
            if self.imax == self.imin and (self.condK2() or self.condK2bar() or self.condC5()):
                self.n = 0

            elif self.imax == self.imin - 1 and (
                self.condU2() or self.condU3() or self.condU2bar() or self.condU3bar()
            ):
                self.n = 0

            elif self.condU():
                for i in range(self.imax + 1, self.imin + 1):
                    self.d[i] = self.d[i] - self.m[self.imax]
                self.n -= self.m[self.imax]
                self.imax += 1

            elif self.condI():
                self.n -= self.m[self.imin]
                self.imin -= 1

            elif self.imax == self.imin:
                return False

            elif self.condS3() or self.condS3Ibar() or self.condS4bar() or self.condS4I():
                for i in range(self.imax + 1, self.imin - 1):
                    self.d[i] -= self.m[self.imax]
                self.n -= self.m[self.imax] + self.m[self.imin] + self.m[self.imin - 1]
                self.imax += 1
                self.imin -= 2

            elif self.condS3bar() or self.condS3I() or self.condS4() or self.condS4Ibar():
                for i in range(self.imax + 2, self.imin):
                    self.d[i] -= self.m[self.imax] + self.m[self.imax + 1]
                self.n -= self.m[self.imax] + self.m[self.imax + 1] + self.m[self.imin]
                self.imax += 2
                self.imin -= 1

            elif self.m[self.imax] <= self.m[self.imin]:
                check1, x1 = self.condS2()
                check2, x2 = self.condS2Ibar()
                if check1 or check2:
                    x = x1 if check1 else x2
                    for i in range(self.imax + x, self.imin):
                        self.d[i] -= np.sum(self.m[self.imax:self.imax + x])
                    self.n -= np.sum(self.m[self.imax:self.imax + x]) + self.m[self.imin]
                    self.imax += x
                    self.imin -= 1
                else:
                    return False

            elif self.m[self.imax] > self.m[self.imin]:
                check1, x1 = self.condS2I()
                check2, x2 = self.condS2bar()
                if check1 or check2:
                    x = x1 if check1 else x2
                    for i in range(self.imax + 1, self.imin - x + 1):
                        self.d[i] -= self.m[self.imax]
                    self.n -= self.m[self.imax] + np.sum(self.m[self.imin - x + 1:self.imin + 1])
                    self.imax += 1
                    self.imin -= x
                else:
                    return False

        return True

    # --- Terminal conditions (single remaining degree class) ---

    def condK2(self):
        """Remaining class is a matching mK2."""
        return self.d[self.imax] == 1 and self.m[self.imax] % 2 == 0 and self.m[self.imax] >= 4

    def condK2bar(self):
        """Remaining class is the complement of a matching."""
        return self.d[self.imax] == self.m[self.imax] - 2 and self.m[self.imax] % 2 == 0 and self.m[self.imax] >= 4

    def condC5(self):
        """Remaining class is the five-cycle C5."""
        return self.d[self.imax] == 2 and self.m[self.imax] == 5

    # --- Terminal conditions (two remaining degree classes) ---

    def condU2(self):
        return (
            self.m[self.imax] == 1
            and self.d[self.imin] == 1
            and self.n >= 5
            and self.d[self.imax] <= self.n - 3
            and self.d[self.imax] >= 2
        )

    def condU3(self):
        return (
            self.m[self.imax] == 1
            and self.d[self.imin] == 2
            and self.d[self.imax] == self.n - 2
            and self.n >= 6
            and self.n % 2 == 0
        )

    def condU2bar(self):
        return (
            self.m[self.imin] == 1
            and self.d[self.imin] >= 2
            and self.d[self.imin] <= self.n - 3
            and self.d[self.imin] % 2 == 0
            and self.d[self.imax] == self.n - 2
            and self.n >= 5
        )

    def condU3bar(self):
        return (
            self.m[self.imin] == 1
            and self.d[self.imin] == 1
            and self.d[self.imax] == self.n - 3
            and self.m[self.imax] % 2 == 1
            and self.n % 2 == 0
            and self.n >= 6
        )

    # --- Forced-vertex conditions ---

    def condU(self):
        """A universal vertex (degree n-1) is forced."""
        return self.d[self.imax] == self.n - 1

    def condI(self):
        """An isolated vertex (degree 0) is forced."""
        return self.d[self.imin] == 0

    # --- Auxiliary balance conditions ---

    def condalpha(self):
        return self.d[self.imin] * self.m[self.imin] + self.d[self.imin - 1] * self.m[self.imin - 1] == self.m[
            self.imax
        ] * (self.d[self.imax] - self.n + self.m[self.imin] + self.m[self.imin - 1] + 1)

    def condbeta(self):
        return self.d[self.imin] * self.m[self.imin] == self.m[self.imax] * (
            self.d[self.imax] - self.n + self.m[self.imin] + 1
        ) + self.m[self.imax + 1] * (self.d[self.imax + 1] - self.n + self.m[self.imin] + 1)

    # --- S3 / S4 splitting conditions ---

    def condS3(self):
        p = (self.m[self.imin] - self.m[self.imax] + self.d[self.imin - 1]) / (self.m[self.imax])
        q1 = self.d[self.imin - 1]
        q2 = self.m[self.imax] - self.d[self.imin - 1]
        return self.condalpha() and self.m[self.imin - 1] == 1 and self.d[self.imin] == 1 and p >= 1 and q1 >= 2 and q2 >= 1

    def condS3bar(self):
        p = self.m[self.imax] - self.d[self.imin]
        q1 = self.m[self.imin] * (self.m[self.imax] - self.d[self.imin] + 1) - self.m[self.imax]
        q2 = self.m[self.imax] - self.m[self.imin] * (self.m[self.imax] - self.d[self.imin])
        return self.condbeta() and self.m[self.imax] > 1 and self.d[self.imin] >= self.m[self.imin] and p >= 1 and q1 >= 2 and q2 >= 1

    def condS3I(self):
        p = self.d[self.imin] - 1
        q1 = self.m[self.imin] * (self.m[self.imax] - self.d[self.imin] + 1) - self.m[self.imax]
        q2 = self.m[self.imax + 1] - self.m[self.imin] * (self.d[self.imin] - 1)
        return self.condbeta() and self.m[self.imax] == 1 and self.m[self.imax + 1] > self.m[self.imin] and p >= 1 and q1 >= 2 and q2 >= 1

    def condS3Ibar(self):
        p = (self.m[self.imin - 1] - self.d[self.imin]) / self.m[self.imax]
        q1 = self.m[self.imax] - self.d[self.imin]
        q2 = self.d[self.imin]
        return self.condalpha() and self.m[self.imin - 1] > 1 and self.d[self.imin - 1] < self.m[self.imin - 1] and p >= 1 and q1 >= 2 and q2 >= 1

    def condS4(self):
        p = (self.m[self.imin] - self.m[self.imax + 1] + 1) / (self.m[self.imax + 1])
        q = self.m[self.imax + 1] - 2
        return self.condbeta() and self.m[self.imax] == 1 and self.m[self.imax + 1] < self.m[self.imin] and p >= 1 and q >= 1

    def condS4bar(self):
        p = self.m[self.imax] - self.d[self.imin - 1] - 1
        q = self.m[self.imin - 1] - 2
        return self.condalpha() and self.m[self.imin - 1] > 1 and self.d[self.imin - 1] >= self.m[self.imin - 1] and p >= 1 and q >= 1

    def condS4I(self):
        p = self.d[self.imin] - 1
        q = self.m[self.imin] - 2
        return self.condalpha() and self.m[self.imin - 1] == 1 and self.d[self.imin] > 1 and p >= 1 and q >= 1

    def condS4Ibar(self):
        p = (self.m[self.imin] - self.d[self.imin]) / (self.d[self.imin] + 1)
        q = self.d[self.imin] - 1
        return self.condbeta() and self.m[self.imax] > 1 and self.d[self.imin] < self.m[self.imin] and p >= 1 and q >= 1

    # --- S2 splitting conditions (return (matched, x)) ---

    def condS2(self):
        for x in range(1, self.m.size + 1):
            if np.sum(self.m[0:x] * (self.d[0:x] - self.n + self.m[self.imin] + 1)) > self.m[self.imin]:
                return False, x
            check = True
            for i in range(x):
                if self.d[i] - self.n + self.m[self.imin] + 1 < 1:
                    check = False
                    break
                if self.m[i] < 1:
                    check = False
                    break
            if (
                self.m[self.imax] <= self.m[self.imin]
                and self.m[self.imin] == np.sum(self.m[0:x] * (self.d[0:x] - self.n + self.m[self.imin] + 1))
                and self.d[self.imin] == 1
                and check
            ):
                return True, x
            if not (self.m[self.imax] <= self.m[self.imin] and self.d[self.imin] == 1 and check):
                return False, x

    def condS2bar(self):
        for x in range(1, self.m.size + 1):
            if np.sum(self.m[self.imin - x + 1:self.imin + 1] * (self.m[self.imax] - self.d[self.imin - x + 1:self.imin + 1])) > self.m[self.imax]:
                return False, x
            check = True
            for i in range(x):
                if self.m[self.imax] - self.d[self.imin - i] < 1:
                    check = False
                    break
                if self.m[self.imin - i] < 1:
                    check = False
                    break
            if (
                self.m[self.imax] >= self.m[self.imin]
                and self.d[self.imax] == self.n - 2
                and self.m[self.imax] == np.sum(self.m[self.imin - x + 1:self.imin + 1] * (self.m[self.imax] - self.d[self.imin - x + 1:self.imin + 1]))
                and check
            ):
                return True, x
            if not (self.m[self.imax] >= self.m[self.imin] and self.d[self.imax] == self.n - 2 and check):
                return False, x

    def condS2I(self):
        for x in range(1, self.m.size + 1):
            if np.sum(self.m[:x] * (self.n - 1 - self.d[:x])) > self.m[self.imin]:
                return False, x
            check = True
            for i in range(x):
                if self.d[self.imin - x + i + 1] < 1:
                    check = False
                    break
                if self.m[self.imin - x + i + 1] < 1:
                    check = False
                    break
            if (
                self.m[self.imax] >= self.m[self.imin]
                and self.d[self.imax] == self.n - np.sum(self.m[self.imin - x + 1:self.imin + 1])
                and self.m[self.imin] == np.sum(self.m[:x] * (self.n - 1 - self.d[:x]))
                and check
            ):
                return True, x
            if not (self.m[self.imax] >= self.m[self.imin] and self.d[self.imax] == self.n - np.sum(self.m[self.imin - x + 1:self.imin + 1])):
                return False, x

    def condS2Ibar(self):
        for x in range(1, self.m.size + 1):
            if np.sum(self.m[0:x] * (self.n - 1 - self.d[0:x])) > self.m[self.imin]:
                return False, x
            check = True
            for i in range(x):
                if self.n - 1 - self.d[x - i - 1] < 1:
                    check = False
                    break
                if self.m[x - i - 1] < 1:
                    check = False
                    break
            if (
                self.m[self.imax] <= self.m[self.imin]
                and self.d[self.imin] == np.sum(self.m[0:x] - 1)
                and self.m[self.imin] == np.sum(self.m[0:x] * (self.n - 1 - self.d[0:x]))
                and check
            ):
                return True, x
            if not (self.m[self.imax] <= self.m[self.imin] and self.d[self.imin] == np.sum(self.m[0:x] - 1) and check):
                return False, x


def check_respects_O(g, node, O, unique_types, types):
    """True iff ``node``'s neighbourhood does not exceed the O-matrix bounds."""
    Oinew = np.zeros(unique_types.size)
    for v in g.neighbors(node):
        Oinew[np.argwhere(types[v] == unique_types)[0][0]] += 1
    return not np.any(Oinew > O[np.argwhere(types[node] == unique_types)[0][0], :])


def nx_to_pn(G):
    """Convert a labelled NetworkX graph to a coloured pynauty graph."""
    types = nx.get_node_attributes(G, "label")
    unique_types = np.unique(list(types.values()))
    # pynauty needs vertices 0..n-1; map node ids to positions so that the
    # colouring and the adjacency refer to the same vertices
    idx = {v: i for i, v in enumerate(G.nodes())}
    vertex_coloring = [{idx[v] for v in G if types[v] == t} for t in unique_types]
    adjacency_dict = {idx[v]: [idx[u] for u in G.neighbors(v)] for v in G}

    return pn.Graph(
        number_of_vertices=G.number_of_nodes(),
        adjacency_dict=adjacency_dict,
        vertex_coloring=vertex_coloring,
    )


def check_possible_swaps(g, O, c):
    """True iff every O-respecting type swap yields an isomorphic graph.

    A failing swap (producing a non-isomorphic graph that still respects the
    binding matrix) certifies that the graph is *not* unigraphical.
    """
    types = nx.get_node_attributes(g, "label")
    unique_types = np.unique(list(types.values()))
    class_to_vs = {t: [] for t in unique_types}
    for v in g:
        class_to_vs[types[v]].append(v)

    typepairs = []
    for c1 in np.unique(c):
        typelist = unique_types[c == c1]
        typepairs += list(combinations(typelist, 2))
    nodepairs = []
    for typepair in typepairs:
        nodepairs += [[v, u] for v in class_to_vs[typepair[0]] for u in class_to_vs[typepair[1]]]

    for pair in nodepairs:
        gnew = g.copy()
        gnew.nodes[pair[0]]["label"] = g.nodes[pair[1]]["label"]
        gnew.nodes[pair[1]]["label"] = g.nodes[pair[0]]["label"]

        if c[unique_types == gnew.nodes[pair[0]]["label"]][0] == 0:
            continue

        typesnew = nx.get_node_attributes(gnew, "label")
        if not np.all(
            [check_respects_O(gnew, pair[0], O, unique_types, typesnew), check_respects_O(gnew, pair[1], O, unique_types, typesnew)]
            + [check_respects_O(gnew, v, O, unique_types, typesnew) for v in gnew.neighbors(pair[0])]
            + [check_respects_O(gnew, v, O, unique_types, typesnew) for v in gnew.neighbors(pair[1])]
        ):
            continue

        if not pn.isomorphic(nx_to_pn(g), nx_to_pn(gnew)):
            return False

    return True


def get_dm(G):
    """Return distinct degrees and their multiplicities. d is in decreasing order, m follows the ordering of d"""
    ds = [G.degree(v) for v in G]
    d, m = np.unique(ds, return_counts=True)
    return d[::-1], m[::-1]


def get_N(G):
    """Return the unique type labels and their copy numbers."""
    types = nx.get_node_attributes(G, "label")
    unique_types, n = np.unique(list(types.values()), return_counts=True)
    return unique_types, n


def get_C(G):
    """Return (n_violating_classes, degrees_by_type, capacity_vector).

    A type "violates" capacity if its vertices do not all share the same degree;
    ``capacity_vector[t]`` is the (representative) degree of type ``t``.
    """
    degrees = dict(G.degree())
    node_types = nx.get_node_attributes(G, "label")
    unique_types = np.unique(list(node_types.values()))
    types_degrees = {}
    for v in G:
        types_degrees[node_types[v]] = []
    for v in G:
        types_degrees[node_types[v]].append(degrees[v])
    violating_classes = 0
    for t in types_degrees:
        if np.unique(types_degrees[t]).size != 1:
            violating_classes += 1
    cvector = np.zeros(len(types_degrees), dtype=int)
    for key in types_degrees:
        cvector[np.argwhere(key == unique_types)[0][0]] = types_degrees[key][0]
    return violating_classes, types_degrees, cvector


def get_O(g):
    """Infer the O-matrix from the graph.

    Returns (n_violating_types, O_dict, O_matrix). A type "violates" if its
    vertices do not all have the same neighbourhood type profile.
    """
    node_types = nx.get_node_attributes(g, "label")
    unique_types, n = np.unique(list(node_types.values()), return_counts=True)
    type_to_nbtypes = {t: [] for t in unique_types}
    O = {v: {u: 0 for u in unique_types} for v in unique_types}

    for v in g:
        type_to_nbtypes[node_types[v]].append([])
        for vn in [b for _, b in g.edges(v)]:
            type_to_nbtypes[node_types[v]][-1].append(node_types[vn])

    violating_O = {t: 0 for t in unique_types}
    for t in unique_types:
        for i in range(len(type_to_nbtypes[t])):
            uniquebs, counts = np.unique(type_to_nbtypes[t][i], return_counts=True)
            for j, count in zip(uniquebs, counts):
                if O[t][j] < count:
                    O[t][j] = count
            if i < len(type_to_nbtypes[t]) - 1:
                if not np.array_equal(np.sort(type_to_nbtypes[t][i]), np.sort(type_to_nbtypes[t][i + 1])):
                    violating_O[t] = 1

    n_violating_types = np.sum(list(violating_O.values()))
    Omatrix = np.zeros((len(O), len(O)), dtype=int)
    for l, key1 in enumerate(O):
        for mcol, key2 in enumerate(O[key1]):
            Omatrix[l, mcol] = O[key1][key2]
    return n_violating_types, O, Omatrix


def check_unigraphicality(g, O, n, c, psi):
    """Return a :class:`Result` for the typed graph ``g``.

    Parameters
    ----------
    g : networkx.Graph
        The typed graph, with a ``"label"`` attribute on each node.
    O : numpy.ndarray
        The O/binding matrix.
    n : numpy.ndarray
        Copy number of each type.
    c : numpy.ndarray
        Capacity (representative degree) of each type.
    psi : float
        Specificity in ``[0, 1]``; ``1`` selects the exact biregular route.
    """
    if psi == 1:
        types = np.arange(n.size)
        bireg = BiregularDecomposition(O, n, types)
        if bireg.G is None or not bireg.check_arborescenceness():
            return Result.NO
        return Result.YES

    if not check_possible_swaps(g, O, c):
        return Result.NO

    d, m = get_dm(g)
    if not Unigraphs(d, m).pruning():
        # Degree sequence not unigraphical: decisive only without binding rules.
        return Result.NO if psi == 0 else Result.UNKNOWN

    if psi == 0:
        return Result.YES

    # Semi-specific: the O-respecting swap check above is only necessary.
    # Check the non-specific relaxation (ignore O), which is sufficient.
    O_relaxed = np.repeat(c[:, None], c.size, axis=1)
    if check_possible_swaps(g, O_relaxed, c):
        return Result.YES
    return Result.UNKNOWN


def load_g(edges, X):
    """Build a typed graph from an edge array and a one-hot type matrix ``X``."""
    N, M = X.shape
    g = nx.Graph()
    g.add_nodes_from(np.arange(N))
    g.add_edges_from(edges)
    g.remove_edges_from(nx.selfloop_edges(g))
    typing = {i: t for i, t in enumerate(np.argmax(X, axis=-1))}
    nx.set_node_attributes(g, typing, "label")
    
    return N, M, g


def _validate_inputs(edges, X, O):
    """Raise ValueError on malformed inputs."""
    edges = np.atleast_2d(edges)
    if edges.size and edges.shape[1] != 2:
        raise ValueError(f"edges must have shape (E, 2); got {edges.shape}.")
    if X.ndim != 2:
        raise ValueError(f"type matrix X must be 2-D (N, M); got shape {X.shape}.")
    if not np.array_equal(np.sum(X, axis=1), np.ones(X.shape[0], dtype=X.dtype)):
        raise ValueError("type matrix X must be one-hot: each row must sum to exactly 1.")
    N = X.shape[0]
    if edges.size and (edges.min() < 0 or edges.max() >= N):
        raise ValueError(f"edge endpoints must be vertex indices in [0, {N - 1}].")
    if O is not None:
        M = X.shape[1]
        if O.shape != (M, M):
            raise ValueError(f"binding matrix O must have shape ({M}, {M}); got {O.shape}.")


def run(edges, X, O=None):
    """Core entry point operating on arrays. Returns (Result, psi).

    Raises
    ------
    ValueError
        If inputs are malformed, or if not all vertices of a type share the same
        degree (the design is not at capacity).
    """
    _validate_inputs(edges, X, O)
    N, M, g = load_g(edges, X)

    _, N_array = get_N(g)
    violating_classes, _, C_array = get_C(g)
    if violating_classes != 0:
        raise ValueError("Not all vertices of a type share the same degree (design is not at capacity).")

    O_array = O if O is not None else get_O(g)[2]
    row_O = np.sum(O_array, axis=1)

    # Reported specificity psi_s = 1 - (sum_t O_st - C_s) / (C_s * (M - 1)),
    # averaged over nodes. Where the denominator is 0 -- a capacity-0
    # (isolated) type, or a single-type design (M = 1) -- set frac = 0 so that
    # psi_s = 1.
    denom = C_array * (M - 1)
    frac = np.divide(
        row_O - C_array,
        denom,
        out=np.zeros(denom.shape, dtype=float),
        where=denom != 0,
    )
    psi = 1 / N * np.sum(N_array * (1 - frac))

    # Route on an exact, integer criterion rather than the continuous psi:
    # comparing the float psi to 1 is fragile -- rounding can make a genuinely
    # fully specific design evaluate to 0.999... and be misrouted. A design is
    # fully specific (route 1) when every type's binding options exactly meet
    # its capacity, and non-specific (route 0) when every type may bind any
    # partner up to capacity; anything else is semi-specific (route 0.5).
    if np.all(row_O == C_array):
        route = 1
    elif np.all(O_array == C_array[:,None]):
        route = 0
    else:
        route = 0.5

    return check_unigraphicality(g, O_array, N_array, C_array, route), psi


def main(fname_edges, fname_X, fname_O=None):
    """File-based entry point. Returns a human-readable summary string."""
    edges = np.loadtxt(fname_edges).astype(int)
    X = np.loadtxt(fname_X).astype(int)
    O = np.loadtxt(fname_O).astype(int) if fname_O is not None else None

    # loadtxt collapses single-row / single-column files to fewer dimensions,
    # so restore the expected 2-D shapes:
    #   * one edge -> (2,)    reshaped to (1, 2)
    #   * one type -> (N,)    reshaped to (N, 1)   (single type, M = 1)
    #   * 1x1 O    -> scalar  coerced  to (1, 1)
    if edges.ndim == 1:
        edges = edges.reshape(-1, 2)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if O is not None:
        O = np.atleast_2d(O)

    result, psi = run(edges, X, O)

    if result is Result.YES:
        return f"This graph has specificity {psi:.3f} and is unigraphical"
    if result is Result.NO:
        return f"This graph has specificity {psi:.3f} and is not unigraphical"
    return f"This graph has specificity {psi:.3f} and requires numerical methods to determine unigraphicality"


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Check whether a typed network is unigraphical (self-assembles uniquely).",
    )
    parser.add_argument("--edges", required=True, help="Whitespace-separated edge list file, shape (E, 2).")
    parser.add_argument("--types", required=True, help="One-hot type matrix file X, shape (N, M).")
    parser.add_argument("--binding", default=None, help="Optional binding matrix file O, shape (M, M). Inferred if omitted.")
    return parser.parse_args(argv)


def _cli(argv=None):
    """Console-script entry point: parse arguments, run, and print the result."""
    args = _parse_args(argv)
    try:
        print(main(args.edges, args.types, args.binding))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}")


if __name__ == "__main__":
    _cli()
