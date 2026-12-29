"""Construct a short network, ranking additional links by detour saved per km."""
import json
import sys
import numpy as np


def design(city):
    p = np.asarray(city['peaks'])
    n = len(p)
    length = np.linalg.norm(p[:, None] - p, axis=2)
    edges = []
    joined = np.zeros(n, bool)
    joined[0] = True
    for _ in range(n - 1):
        candidates = np.where(joined[:, None] & ~joined, length, np.inf)
        i, j = np.unravel_index(candidates.argmin(), candidates.shape)
        edges.append([int(i), int(j)])
        joined[j] = True
    d = np.full_like(length, np.inf)
    np.fill_diagonal(d, 0)
    for i, j in edges:
        d[i,j] = d[j,i] = length[i,j]
    for k in range(n):
        d = np.minimum(d, d[:, k, None] + d[k])
    scale = np.maximum(length, 0.01)
    while (d / scale).sum() > 1.38 * n * (n-1):
        a, b = np.where(np.triu(d > 1.18 * length, 1))
        if not len(a):
            break
        route = d[a,:,None] + length[a,b,None,None] + d[b,None,:]
        gains = (np.maximum(d - route, 0) / scale).sum((1,2))
        k = np.argmax(gains / length[a,b])
        edges.append([int(a[k]), int(b[k])])
        d = np.minimum(d, np.minimum(route[k], route[k].T))
    import networkx as nx
    from scipy.spatial import cKDTree
    graph = nx.Graph(edges)
    # Close vulnerable routes, preferring links protecting several bridges.
    for _ in range(n):
        bridges = sorted(nx.bridges(graph))
        if not bridges:
            break
        saved = np.zeros_like(length)
        for i,j in bridges:
            graph.remove_edge(i,j)
            side = np.zeros(n,bool)
            side[list(nx.node_connected_component(graph,i))] = True
            saved += (side[:,None] != side) * length[i,j]
            graph.add_edge(i,j)
        if saved.max() < .01:
            break
        for i,j in graph.edges:
            saved[i,j] = saved[j,i] = 0
        i,j = np.unravel_index((saved / scale).argmax(), saved.shape)
        if i == j:
            break
        graph.add_edge(i,j)
        edges.append([int(i),int(j)])
    pop = np.asarray(city['people'])
    weight = pop[:,2]
    total = weight.sum()
    target = np.clip(weight[weight>2000].sum()/total + .06,.56,.76)
    points = list(p)
    def samples(a,b):
        return np.linspace(a,b,2+int(np.linalg.norm(a-b)*10))
    cloud = np.vstack([samples(p[i],p[j]) for i,j in edges])
    need = cKDTree(cloud).query(pop[:,:2])[0] > .996
    # Track attachment candidates along each segment, including interior points.
    tree = cKDTree(pop[:,:2])
    for _ in range(550):
        if weight[need].sum() <= total*(1-target):
            break
        idx = np.flatnonzero(need)
        idx = idx[np.argsort(-weight[idx],kind='stable')[:58]]
        spans = [np.linspace(points[i],points[j],2+int(np.linalg.norm(points[i]-points[j])*2)) for i,j in edges]
        owner = np.repeat(np.arange(len(edges)),list(map(len,spans)))
        sites = np.vstack(spans)
        dist,start = cKDTree(sites).query(pop[idx,:2])
        best = -1
        for k,slot,km in zip(idx,start,dist):
            base = sites[slot]
            for trim in (0.0,0.86):
                dest = pop[k,:2] + (base-pop[k,:2])*(trim/km)
                line = samples(base,dest)
                covered = np.unique(np.concatenate(tree.query_ball_point(line,.996)).astype(int))
                gain = weight[covered[need[covered]]].sum()/(km-trim+.50)
                if gain > best:
                    best,choice = gain,(slot,dest,covered)
        slot,dest,covered = choice
        need[covered] = False
        edge = int(owner[slot])
        i,j = edges[edge]
        origin = sites[slot]
        if np.array_equal(origin,points[i]):
            root = i
        elif np.array_equal(origin,points[j]):
            root = j
        else:
            root = len(points)
            points.append(origin)
            edges[edge] = [i,root]
            edges.append([root,j])
        edges.append([root,len(points)])
        points.append(dest)
    return dict(nodes=np.array(points).tolist(), peaks=list(range(n)), links=edges)


if __name__ == '__main__':
    with open(sys.argv[1]) as source, open(sys.argv[2], 'w') as out:
        json.dump(design(json.load(source)), out)


