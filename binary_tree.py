from lattice_functions import *
from Node import Node

# Event Labels
DEPOSITION = 0
DIFFUSION = 1

@njit
def site_rates(i, j, lattice, neighbor_list, dep_rate, diff_rate):
    """
    Compute the 5 event rates (1 deposition + 4 diffusion) on a site from the current lattice state,
    as well as the location of the events
    In the processes array, 0 represents a deposition event while 1 represents a diffusion events

    Args:
        i (int): row index of site
        j (int): column index of site
        lattice (np.ndarray): lattice array
        neighbor_list (np.ndarray): neighbor array
        dep_rate (float): deposition rate
        diff_rate (float): diffusion rate

    Returns:
        np.ndarray: rates of the lattice site
        np.ndarray: location of the event site
        np.ndarray: type of event
    """

    rates = np.zeros(5, dtype=np.float64)
    locations = np.zeros((5, 2, 2), dtype=np.int64)
    processes = np.zeros(5, dtype=np.int64)

    processes[0] = DEPOSITION
    for p in range(1, 5):
        processes[p] = DIFFUSION

    # For deposition
    if lattice[i, j] == 0:
        rates[0] = dep_rate
        locations[0][0] = (i, j)
        locations[0][1] = (i, j)

    # For diffusion
    else:
        for k in range(4):
            ni = neighbor_list[i, j, k, 0]
            nj = neighbor_list[i, j, k, 1]
            if lattice[ni, nj] == 0:
                rates[k + 1] = diff_rate
                locations[k + 1][0] = (i, j)
                locations[k + 1][1] = (ni, nj)

    return rates, locations, processes

@njit
def build_node_lists(lattice, neighbor_list, dep_rate, diff_rate, L):
    """
    Construct the arrays of values necessary to build nodes for the tree

    Args:
         lattice (np.ndarray): lattice array
         neighbor_list (np.ndarray): neighbor array
         L (int): number of lattice sites per side
         dep_rate (float): deposition rate
         diff_rate (float): diffusion rate

    Returns:
        np.ndarray: array of all types of events
        np.ndarray: array of all locations of events
        np.ndarray: array of all rates of events
    """

    events = np.empty((L**2)*5, dtype=np.int64)
    locations = np.empty(((L**2)*5, 2, 2), dtype=np.int64)
    rates = np.empty((L**2)*5, dtype=np.float64)

    for i in range(L):
        for j in range(L):
            r, l, e = site_rates(i, j, lattice, neighbor_list, dep_rate, diff_rate)

            # Extract values from each site
            for k in range(5):
                events[5*(i*L + j) + k] = e[k]
                locations[5*(i*L + j) + k] = l[k]
                rates[5*(i*L + j) + k] = r[k]

    return events, locations, rates

def subtree_sums(node):
    """
    Find the subtree sums of the right and left subnodes of a node

    Args:
        node (Node): a chosen node

    Returns:
        float: left subtree sum
        float: right subtree sum
    """

    if node.left is not None and node.right is not None:
        return node.left.subtree_sum, node.right.subtree_sum
    elif node.left is not None and node.right is None:
        return node.left.subtree_sum, 0.0
    elif node.left is None and node.right is not None:
        return 0.0, node.right.subtree_sum
    else:
        return 0.0, 0.0

def build_nodes(low, high, nodes):
    """
    Build a balanced binary tree over nodes from index low to high using recursion

    Args:
        low (int): starting index
        high (int): ending index
        nodes (list): list of nodes

    Returns:
        Node/None: root Node of binary tree or None if index range is empty
    """

    if low >= high:
        return None

    middle = (low + high)//2

    node = nodes[middle]

    # Build branches
    node.left = build_nodes(low, middle, nodes)
    node.right = build_nodes(middle + 1, high, nodes)

    # Set parents for child nodes
    if node.left is not None:
        node.left.parent = node
    if node.right is not None:
        node.right.parent = node

    # Calculate subtree sums
    left_sum, right_sum = subtree_sums(node)
    node.subtree_sum = left_sum + node.rate + right_sum

    return node


def build_tree(events, locations, rates):
    """
    Build a binary tree from an ordered list of events and their rates

    Args:
        events (np.ndarray): array of all events
        locations (np.ndarray): array of tuples containing site of event and destination of event
        rates (np.ndarray): array of corresponding rates

    Returns:
        Node: root node of tree
        list: list of all nodes
    """

    nodes = []

    for e, l, r in zip(events, locations, rates):
        nodes.append(Node(e, l, r))

    low = 0
    high = len(nodes)

    root = build_nodes(low, high, nodes)

    return root, nodes

def select_node(node, x):
    """
    Select a node in the binary tree based on a given x

    Args:
        node (Node): node to examine (start with root of tree)
        x (float): random number from 0 to the total sum of all possible events

    Returns:
        Node: the node containing the process that was selected
    """

    c_left, c_right = subtree_sums(node)

    if c_left < x <= c_left + node.rate:
        chosen_node = node
    elif x <= c_left:
        chosen_node = select_node(node.left, x)
    else:
        x -= c_left + node.rate
        chosen_node = select_node(node.right, x)

    return chosen_node

def update_rate(node, new_rate):
    """
    Walk up the tree to update subtree sums as a rate changes

    Args:
        node (Node): node to change rate of
        new_rate (float): new rate of node
    """

    rate_diff = new_rate - node.rate
    node.rate = new_rate
    n = node

    while n is not None:
        n.subtree_sum += rate_diff
        n = n.parent

def update_tree(node, nodes, lattice, neighbor_list, L, dep_rate, diff_rate):
    """
    Update the binary tree after an event

    Args:
        node (Node): node containing event
        nodes (list): list of nodes
        lattice (np.ndarray): lattice array
        neighbor_list (np.ndarray): list of neighbors
        L (int): sites per side of lattice
        dep_rate (float): deposition rate
        diff_rate (float): diffusion rate
    """

    i, j = int(node.location[0][0]), int(node.location[0][1])
    di, dj = int(node.location[1][0]), int(node.location[1][1])
    affected = [(i, j)]

    # Append neighbors of first lattice site to affected list
    for k in range(4):
        ni = int(neighbor_list[i, j, k, 0])
        nj = int(neighbor_list[i, j, k, 1])
        affected.append((ni, nj))

    # If process is diffusion, second lattice site also affected, append that site and neighbors
    if node.process == DIFFUSION:
        affected.append((di, dj))
        for k in range(4):
            dni = int(neighbor_list[di, dj, k, 0])
            dnj = int(neighbor_list[di, dj, k, 1])
            affected.append((dni, dnj))

    # Update affected site rates
    for (i, j) in affected:
        new_rates, locations, processes = site_rates(i, j, lattice, neighbor_list, dep_rate, diff_rate)
        for k in range(5):
            update_rate(nodes[5*(i*L + j) + k], new_rates[k])


