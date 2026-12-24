"""Check whether a typed network is unigraphical (self-assembles uniquely) using linear programming.

Given a typed graph -- a graph whose vertices carry a type label -- this module
decides whether the graph is *unigraphical*: whether it is the unique graph (up
to isomorphism) realising its degree/type constraints. In the self-assembly
setting this is equivalent to asking whether the corresponding set of typed
building blocks self-assembles into a single target structure.

This numerical approach works for all design sets regardless of specificity.

Inputs (see :func:`main`):
    * ``edges``: an ``(E, 2)`` integer array / whitespace file of edges.
    * ``X``: an ``(N, M)`` one-hot type matrix; row ``i`` is the type of vertex ``i``.
    * ``O`` (optional): an ``(M, M)`` integer binding matrix. If omitted it is
      inferred from the graph.
    * ``capacity`` (optional): an ``(M,)`` integer vector of per-type degree

Run as a script::

    python numerical_unigraphicality.py --edges edges.txt --types X.txt [--binding O.txt] [--capacity capacity.txt]

Reference:
    J. van der Kolk, C. Glover, A.-L. Barabasi, "Design Principles for
    Reproducible Networks" (2026). See SI III for the unigraphicality
    procedure. Code and data: https://github.com/Barabasi-Lab/NetworkDesign
"""

import argparse

import networkx as nx
import numpy as np
from scipy.optimize import LinearConstraint, milp


def find_optimal_edge_count(X, O, capacity, old_sol=None, initial_graph=None, solution=True, disp=False, ret_edges=False):
    """
    Using linear programming, find the optimal number of edges in a microcanonical ensemble graph
    given the node features X, the edge features O, and the capacity constraints.

    Parameters
    ----------
    X (ndarray): Label matrix
    O (ndarray): Binding matrix
    capacity (ndarray): Capacity vector
    old_sol (ndarray, optional): Previous solution to exclude.
    initial_graph (networkx.Graph, optional): Initial graph to start the optimization from.
    solution (bool): If True, return the solution vector, otherwise return the number of edges.
    disp (bool): If True, display the optimization process.
    ret_edges (bool): If True, return the edges of the optimal graph.

    Returns
    -------
    int or ndarray: The optimal number of edges in the microcanonical ensemble graph.
    """
    # Get number of nodes and possible edges
    if initial_graph is None:
        initial_graph = nx.Graph()
        N = X.shape[0]    
        initial_graph.add_nodes_from(np.arange(N))
    nodes = list(initial_graph.nodes())
    N = len(nodes)
    pos_edges = N*(N-1) // 2
    

    # Create the constraint matrix
    capacity_constraints = np.zeros((N,pos_edges))
    O_constraints = np.zeros((O.shape[0]*N,pos_edges))
    idx_i, idx_j = np.triu_indices(N,k=1,m=N)
    for i in range(N):
        for j in range(len(idx_i)):
            if idx_i[j] == i or idx_j[j] == i:
                capacity_constraints[i,j] = 1
                for k in range(O.shape[0]):
                    if idx_i[j] == i:
                        O_constraints[i*O.shape[0]+k,j] = X[nodes[idx_j[j]],k]
                    else:
                        O_constraints[i*O.shape[0]+k,j] = X[nodes[idx_i[j]],k]
    constraint_mat = np.vstack([capacity_constraints, O_constraints])
    # Remove constraints that refer to existing edges
    edges = np.array(list(initial_graph.edges()))
    edges_idx = []
    for e1, e2 in edges:
        # Get index of nodes in node list
        idx_e1 = nodes.index(e1)
        idx_e2 = nodes.index(e2)
        # Find (e1,e2) in idx_i and idx_j
        edges_idx.append(int(np.where((idx_i == idx_e1) & (idx_j == idx_e2))[0][0]))
    # Remove columns associated with existing edges
    constraint_mat = np.delete(constraint_mat, edges_idx, axis=1)

    # Add constraint to ensure the new solution differs from old_sol
    if old_sol is not None:
        b_u = np.hstack((X[nodes,:]@capacity - np.array([initial_graph.degree[i] for i in nodes]),(X[nodes,:]@O - nx.adjacency_matrix(initial_graph).todense()@X[nodes,:]).flatten()))
  # Ensure at least one difference
        for sol in old_sol:
            diff_constraint = np.ones((1, pos_edges))
            diff_constraint[0, :] = sol
            constraint_mat = np.vstack([constraint_mat, diff_constraint])
            # edge_constraint = np.ones((1, pos_edges))
            # edge_constraint[0, :] = np.ones((1, pos_edges))
            # constraint_mat = np.vstack([constraint_mat, edge_constraint])
            b_l = np.hstack([np.zeros(constraint_mat.shape[0] - 1), [0]]) #, [np.sum(sol)]])
            b_u0 = b_u
            b_u = np.hstack([b_u0, [np.sum(sol)-1]]) #, [np.sum(sol)]])
              # Upper bound allows overlap
    else:
        b_l = np.zeros(constraint_mat.shape[0])
        b_u = np.hstack((X[nodes,:]@capacity - np.array([initial_graph.degree[i] for i in nodes]),(X[nodes,:]@O - nx.adjacency_matrix(initial_graph).todense()@X[nodes,:]).flatten()))
    # Create the solution coefficients
    c = -np.ones(pos_edges - len(edges_idx))
    integrality = np.ones_like(c)
    # Create the linear constraint
    constraints = LinearConstraint(constraint_mat, b_l, b_u)
    # Solve the linear programming problem
    res = milp(c=c, constraints=constraints, integrality=integrality, bounds=(0,1), options={'disp':disp, 'time_limit': 120})
    if res.success:
        res.x = np.round(res.x)   # solver values such as 0.9999999 must count as 1
        if solution:
            if ret_edges:
                added_edges = []
                for i in range(len(nodes)):
                    for j in range(i+1, len(nodes)):
                        added_edges.append((nodes[i], nodes[j]))
                added_edges = np.array([e for e in added_edges if e not in initial_graph.edges()])
                return res.x, added_edges[np.round(res.x).astype(int) == 1,:]
            return res.x
        else:
            if ret_edges:
                added_edges = []
                for i in range(len(nodes)):
                    for j in range(i+1, len(nodes)):
                        added_edges.append((nodes[i], nodes[j]))
                added_edges = np.array([e for e in added_edges if e not in initial_graph.edges()])
                return -int(round(res.fun)), added_edges[np.round(res.x).astype(int) == 1,:]
            return -int(round(res.fun))
    else:
        if solution:
            if ret_edges:
                return None, None
            return None
        if ret_edges:
            return None, None
        return None


def self_assembly(X,O,capacity,initial_graph = None,target = None):
    """
    Determine whether network can self-assemble.
    
    Parameters:
        X (ndarray): Matrix of node labels.
        O (ndarray): Binding matrix.
        capacity (ndarray): Capacity vector.
        initial_graph (networkx.Graph): Initial graph.
    Returns:
        bool: True if the network can self-assemble, False otherwise.
    """
    if initial_graph is None:
        initial_graph = nx.Graph()
        initial_graph.add_nodes_from(np.arange(X.shape[0]))

    sol, edges = find_optimal_edge_count(X, O, capacity, initial_graph=initial_graph, solution=True, ret_edges=True)
    if sol is None:
        return False
    solutions = [sol]
    edge_lists = [edges]
    # Check whether another solution exists
    new_sol = True
    labels = {i: np.argmax(X[i]) for i in range(len(X))}
    while new_sol is not None:
        new_sol, new_edges = find_optimal_edge_count(X, O, capacity, old_sol=solutions, initial_graph=initial_graph, solution=True, ret_edges=True)
        # Check whether new_sol has right amount of edges
        if len(new_edges) < len(edge_lists[0]):
            break

        g = nx.Graph()
        g.add_nodes_from(initial_graph.nodes())
        g.add_edges_from(new_edges)
        nx.set_node_attributes(g,labels,"label")
        # Check whether isomorphic
        for i in range(len(edge_lists)):
            h = nx.Graph()
            h.add_nodes_from(initial_graph.nodes())
            h.add_edges_from(edge_lists[i])
            nx.set_node_attributes(h,labels,"label")
            if not nx.vf2pp_is_isomorphic(g,h,node_label="label"):
                return False
        solutions.append(new_sol)
        edge_lists.append(new_edges)
    if target is not None:
        if sorted(list(target.edges()) != sorted(list(edge_lists[0]))):
            return False
    return True


def extract_O(g,X):
    """
    Extract binding matrix from network G and label matrix X.

    Parameters:
        g (networkx) - Graph
        X (ndarray) - label matrix

    Returns:
        O (ndarray) - binding matrix
    """
    # Get number of particle types
    particle_num = X.shape[1]
    labels = X.argmax(axis=1)

    # Initialize binding matrix
    O = np.zeros((particle_num,particle_num))

    # Iterate through each node and its neighbors
    for node in sorted(g.nodes):
        # Get node label
        node_label = labels[node]
        # Get neighbor labels
        if g.degree(node) == 0:
            continue
        neighbor_labels = labels[list(g.neighbors(node))]
        # Count neighbor labels
        counts = np.bincount(neighbor_labels, minlength=particle_num)
        # Update O matrix
        O[node_label] = np.maximum(O[node_label], counts)

    return O


def extract_deg_cap(g,X):
    """
    Extract per-type degree capacity from network G and label matrix X.

    Parameters:
        g (networkx) - Graph
        X (ndarray) - label matrix

    Returns:
        deg_cap (ndarray) - per-type maximum observed degree, shape (M, 1)
    """
    # Get number of particle types
    particle_num = X.shape[1]
    labels = X.argmax(axis=1)

    # Initialize binding matrix
    deg_cap = np.zeros((particle_num,1))

    # Iterate through each node and its neighbors
    for node in sorted(g.nodes):
        # Get node label
        node_label = labels[node]
        # Get degree
        deg = g.degree[node]
        # Update O matrix
        deg_cap[node_label,0] = np.maximum(deg_cap[node_label,0], deg)

    return deg_cap


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check whether a typed network is unigraphical (self-assembles uniquely) using linear programming.')
    parser.add_argument('--edges', type=str, required=True, help='Path to the edge list file.')
    parser.add_argument('--types', type=str, required=True, help='Path to the type matrix file.')
    parser.add_argument('--binding', type=str, default=None, help='Path to the binding matrix file (optional).')
    parser.add_argument('--capacity', type=str, default=None, help='Path to the capacity vector file (optional).')
    args = parser.parse_args()

    # Load types
    X = np.loadtxt(args.types, dtype=float).astype(int)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # Load edges
    edges = np.loadtxt(args.edges, dtype=int)
    if edges.ndim == 1:
        edges = edges.reshape(-1, 2)
    g = nx.Graph()
    g.add_nodes_from(np.arange(X.shape[0]))
    g.add_edges_from(edges)
    

    # Load or extract binding matrix
    if args.binding is not None:
        O = np.loadtxt(args.binding, dtype=float).astype(int)
        O = np.atleast_2d(O)
    else:
        O = extract_O(g, X)

    # Extract degree capacity
    if args.capacity is not None:
        capacity = np.loadtxt(args.capacity, dtype=float).astype(int).reshape(-1)
    else:   
        capacity = extract_deg_cap(g, X).reshape(-1)

    # Check self-assembly
    can_self_assemble = self_assembly(X, O, capacity)
    print(f"{'True - The system is unigraphical.' if can_self_assemble else 'False - The system is not unigraphical.'}")