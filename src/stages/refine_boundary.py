
import logging

from utils.log_util import make_logger
from typing import Dict, Any
import numpy as np
import igl
from collections import deque, defaultdict
from src.utils.io_util import write_face_color_ply
import numpy as np
from collections import Counter
from collections import deque

import trimesh

from pathlib import Path
from src.utils.geom_util import mesh_to_triangle_soup

def smooth_face_labels(F, labels, iters=1):
    """
    F: (m,3) faces
    labels: (m,) int, face labels
    iters: number of iterations
    return: new_labels
    """
    # face adjacency (share edge)
    adj = [[] for _ in range(len(F))]
    edge2faces = {}
    for fi, (a,b,c) in enumerate(F):
        for e in [(a,b),(b,c),(c,a)]:
            e = tuple(sorted(e))
            if e not in edge2faces:
                edge2faces[e] = []
            edge2faces[e].append(fi)
    for e,flist in edge2faces.items():
        if len(flist)==2:
            f1,f2=flist
            adj[f1].append(f2)
            adj[f2].append(f1)

    new_labels = labels.copy()
    for t in range(iters):
        tmp = new_labels.copy()
        for fi in range(len(F)):
            neigh = adj[fi]
            if not neigh: continue
            # neighbors + self
            labs = [new_labels[n] for n in neigh] + [new_labels[fi]]
            # majority label
            most_common, count = Counter(labs).most_common(1)[0]
            tmp[fi] = most_common
        new_labels = tmp
    return new_labels



def _face_adjacency_with_edges(F):
    """face adjacency + shared edge (vertex pair)"""
    edge2faces = defaultdict(list)
    for fi, (a,b,c) in enumerate(F):
        for e in [(a,b),(b,c),(c,a)]:
            edge2faces[tuple(sorted(e))].append(fi)
    adj = [[] for _ in range(len(F))]
    shared = [[] for _ in range(len(F))]  # same order as adj rows
    for (i,j), flist in edge2faces.items():
        if len(flist)==2:
            f1,f2 = flist
            adj[f1].append(f2); shared[f1].append((i,j))
            adj[f2].append(f1); shared[f2].append((i,j))
    return adj, shared

def _component_sizes_per_face(F, labels):
    """Per-label connected component size (face-adjacent, same label) → component size for each face"""
    M = len(F)
    adj, _ = _face_adjacency_with_edges(F)
    sizes = np.zeros(M, dtype=np.int32)
    vis = np.zeros(M, dtype=bool)
    for i in range(M):
        if vis[i]: continue
        lab = labels[i]
        q = deque([i]); vis[i]=True; comp=[i]
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not vis[v] and labels[v]==lab:
                    vis[v]=True; q.append(v); comp.append(v)
        sizes[comp] = len(comp)
    return sizes

def _edge_dirs(V, tri):
    """tri=(a,b,c). return unit direction vectors for edges: (ab, bc, ca)."""
    a,b,c = tri
    ab = V[b]-V[a]; bc = V[c]-V[b]; ca = V[a]-V[c]
    def unit(x): 
        n = np.linalg.norm(x); 
        return x/(n+1e-12)
    return unit(ab), unit(bc), unit(ca)

def _internal_angles(V, tri):
    """Interior angles [rad] at vertices (a,b,c)."""
    a,b,c = tri
    va = V[a]; vb = V[b]; vc = V[c]
    def ang(p, q, r):  # angle at q of triangle p-q-r
        u = p - q; v = r - q
        u = u/(np.linalg.norm(u)+1e-12); v = v/(np.linalg.norm(v)+1e-12)
        c = np.clip(np.dot(u, v), -1.0, 1.0)
        return np.arccos(c)
    A = ang(vb, va, vc)
    B = ang(vc, vb, va)
    C = ang(va, vc, vb)
    return A,B,C  # at (a,b,c)

def _edge_angle(u, v):
    """Angle [rad] between two direction vectors (origin-independent)."""
    c = np.clip(np.dot(u, v), -1.0, 1.0)
    return np.arccos(c)

def repaint_small_components(V, F, face_labels, min_cluster=3):
    """
    Clear small components to -1, then fill from the boundary inward using edge-angle rules.
    Rules:
      - 3 labeled edges: if a majority label (2+) exists, use it; otherwise use the label of the edge opposite the largest interior angle
      - 2 labeled edges: if both match, adopt that label; otherwise compare angles with the remaining edge (preserve the one closer to π as a boundary)
      - 1 labeled edge: use that label
      - 0 labeled edges: defer
    Returns: new_labels, removed_mask
    """
    M = F.shape[0]
    labels = face_labels.astype(np.int32).copy()

    # 1) Clear small components
    comp_sizes = _component_sizes_per_face(F, labels)
    removed = (comp_sizes < min_cluster)
    if not np.any(removed):
        return labels, removed

    new_labels = labels.copy()
    new_labels[removed] = -1

    # edge → faces mapping (to retrieve neighbor face labels)
    edge2faces = defaultdict(list)
    for fi,(a,b,c) in enumerate(F):
        for e in (tuple(sorted((a,b))),
                  tuple(sorted((b,c))),
                  tuple(sorted((c,a)))):
            edge2faces[e].append(fi)

    # Helper: for each edge of face f, return neighbor face label (or -1 if none)
    def neighbor_labels_for_edges(f):
        a,b,c = F[f]
        edges = [(a,b),(b,c),(c,a)]
        labs = []
        for (i,j) in edges:
            flist = edge2faces[tuple(sorted((i,j)))]
            # nbr = flist[0] if flist[1]==f else flist[1] if len(flist)==2 else None
            nbr = None
            if len(flist) == 2:
                nbr = flist[0] if flist[1] == f else flist[1]
            elif len(flist) == 1:
                nbr = None
            elif len(flist) > 2:
                # Non-manifold edge: pick any face other than self (conservative fallback)
                for x in flist:
                    if x != f:
                        nbr = x
                        break
            lab = new_labels[nbr] if (nbr is not None and new_labels[nbr] >= 0) else -1
            labs.append(lab)
        return edges, np.array(labs, dtype=int)

    # Frontier: empty faces that have at least one labeled neighbor
    frontier = deque([f for f in np.where(removed)[0]
                      if np.any(neighbor_labels_for_edges(f)[1] >= 0)])
    in_frontier = np.zeros(M, dtype=bool)
    in_frontier[frontier] = True

    changed = True
    while frontier or changed:
        changed = False
        qsz = len(frontier)
        for _ in range(qsz):
            f = frontier.popleft(); in_frontier[f] = False
            if new_labels[f] >= 0:  # already filled, skip
                continue

            tri = F[f]
            edges, labs = neighbor_labels_for_edges(f)
            k = int(np.sum(labs >= 0))

            if k == 0:
                # no labeled neighbor yet — defer
                continue

            # edge direction vectors
            u_ab, u_bc, u_ca = _edge_dirs(V, tri)
            edge_dirs = [u_ab, u_bc, u_ca]

            chosen = None

            if k == 3:
                # majority label first
                vals, cnts = np.unique(labs, return_counts=True)
                if np.max(cnts) >= 2:
                    chosen = int(vals[np.argmax(cnts)])
                else:
                    # pick the edge opposite the vertex with the largest interior angle
                    A,B,C = _internal_angles(V, tri)  # at (a,b,c)
                    idx = int(np.argmax([A,B,C]))     # 0->a,1->b,2->c
                    # opposite edge of idx: (b,c),(c,a),(a,b)
                    opp_edge_idx = [1,2,0][idx]       # 0:ab,1:bc,2:ca
                    chosen = int(labs[opp_edge_idx])

            elif k == 2:
                # two labeled edges
                labelled_idx = np.where(labs >= 0)[0]
                l1_idx, l2_idx = int(labelled_idx[0]), int(labelled_idx[1])
                l1, l2 = int(labs[l1_idx]), int(labs[l2_idx])
                if l1 == l2:
                    chosen = l1
                else:
                    # compare angles with the remaining (unlabeled) edge
                    other_idx = [0,1,2]
                    other_idx.remove(l1_idx); other_idx.remove(l2_idx)
                    other_idx = other_idx[0]
                    ang1 = _edge_angle(edge_dirs[other_idx], edge_dirs[l1_idx])
                    ang2 = _edge_angle(edge_dirs[other_idx], edge_dirs[l2_idx])
                    # the side closer to π (larger angle) is treated as the boundary edge to preserve
                    # → adopt the label from the sharper (smaller angle) side
                    chosen = l2 if ang1 > ang2 else l1

            elif k == 1:
                chosen = int(labs[np.argmax(labs)])  # the only labeled edge

            if chosen is not None and chosen >= 0:
                new_labels[f] = chosen
                changed = True
                # this face may have made surrounding void faces reachable — add them to frontier
                a,b,c = F[f]
                for (i,j) in ((a,b),(b,c),(c,a)):
                    flist = edge2faces[tuple(sorted((i,j)))]
                    for nbr in flist:
                        if nbr != f and new_labels[nbr] < 0 and not in_frontier[nbr]:
                            # add if at least one labeled neighbor exists
                            _, nbr_labs = neighbor_labels_for_edges(nbr)
                            if np.any(nbr_labs >= 0):
                                frontier.append(nbr); in_frontier[nbr] = True

        # If the frontier is empty but unfilled faces remain,
        # re-add those that now have labeled neighbors and retry
        if not frontier:
            pending = np.where(new_labels < 0)[0]
            for f in pending:
                _, labs = neighbor_labels_for_edges(f)
                if np.any(labs >= 0) and not in_frontier[f]:
                    frontier.append(f); in_frontier[f] = True

        # Terminate if nothing changed and frontier is empty
        if not changed and not frontier:
            break

    # If any -1 faces remain (completely isolated), fill with the global majority label
    if np.any(new_labels < 0):
        base = labels[labels >= 0]
        majority = int(np.argmax(np.bincount(base))) if base.size else 0
        new_labels[new_labels < 0] = majority

    return new_labels.astype(face_labels.dtype), (comp_sizes < min_cluster)



def _detect_boundary_edges(F, labels):
    """
    F: (m,3) faces
    labels: (m,) int, per-face labels
    return: list of boundary edges (unordered pairs of vertex indices)
    """
    # edge → list of incident face indices
    edge_faces = defaultdict(list)
    for fidx, (a,b,c) in enumerate(F):
        for e in [(a,b),(b,c),(c,a)]:
            e_sorted = tuple(sorted(e))
            edge_faces[e_sorted].append(fidx)
    boundary_edges = []
    for e, flist in edge_faces.items():
        if len(flist)==2:
            f1,f2 = flist
            if labels[f1] != labels[f2]:
                boundary_edges.append(e)
    return boundary_edges

def _build_vertex_adjacency_from_edges(edges):
    adj = defaultdict(list)
    for a,b in edges:
        adj[a].append(b)
        adj[b].append(a)
    return adj

def _extract_loops_from_edges(boundary_edges):
    """
    boundary_edges: list of (i,j) undirected edges
    return: list of paths (each path is a list of vertex indices)
            - closed loop: path[0] == path[-1]
            - open polyline: path[0] != path[-1]
    """
    adj = _build_vertex_adjacency_from_edges(boundary_edges)
    visited_edges = set()
    all_edges = {frozenset((i, j)) for i, j in boundary_edges}
    paths = []

    while len(visited_edges) < len(all_edges):
        # find an unvisited edge
        start_edge = next(iter(all_edges - visited_edges))
        u, v = tuple(start_edge)

        # prefer starting from an endpoint (degree-1 vertex) if one exists
        if len(adj[u]) == 1:
            start, nxt = u, v
        elif len(adj[v]) == 1:
            start, nxt = v, u
        else:
            # either side works (loop case)
            start, nxt = u, v

        path = [start, nxt]
        visited_edges.add(frozenset((start, nxt)))
        prev, cur = start, nxt

        while True:
            # find next candidate
            neighbors = [x for x in adj[cur] if x != prev]
            if not neighbors:   # no further vertices — open polyline
                break
            nxt = neighbors[0]
            e = frozenset((cur, nxt))
            if e in visited_edges:
                # closed — append start if loop completes
                if nxt == path[0]:
                    path.append(nxt)
                break
            visited_edges.add(e)
            path.append(nxt)
            prev, cur = cur, nxt
            if cur == path[0]:  # loop complete
                break

        paths.append(path)

    return paths

def _smooth_polyline(V, ordered_idx, iters=1, alpha=0.5,
                     project=True, V_orig=None, F=None):
    """
    V: (N,3) vertices array
    ordered_idx: polyline or loop vertex indices (ordered)
    iters: number of iterations
    alpha: smoothing factor
    project: if True, project result back onto the original mesh
    V_orig, F: target mesh for projection
    """
    import numpy as np
    V_new = V.copy()
    n = len(ordered_idx)

    # determine open vs closed
    is_closed = (ordered_idx[0] == ordered_idx[-1])

    for t in range(iters):
        updates = {}

        if is_closed:
            # update all vertices (last == first, so exclude index n-1)
            for j in range(n-1):  # last point equals first, so skip it
                i = ordered_idx[j]
                prev_i = ordered_idx[(j-1) % (n-1)]
                next_i = ordered_idx[(j+1) % (n-1)]
                target = 0.5*(V_new[prev_i] + V_new[next_i])
                updates[i] = V_new[i] + alpha*(target - V_new[i])
        else:
            # update only interior vertices (endpoints fixed)
            for j in range(1, n-1):
                i = ordered_idx[j]
                prev_i = ordered_idx[j-1]
                next_i = ordered_idx[j+1]
                target = 0.5*(V_new[prev_i] + V_new[next_i])
                updates[i] = V_new[i] + alpha*(target - V_new[i])

        # apply updates
        for i, val in updates.items():
            V_new[i] = val

        # project back onto the original mesh if requested
        if project and V_orig is not None and F is not None:
            _, _, C = igl.point_mesh_squared_distance(V_new[ordered_idx], V_orig, F)
            V_new[ordered_idx] = C

    return V_new

def edge_loop_smoothing(V, F, labels, iters=5, alpha=0.5, logger=None):
    # 1) detect boundary edges
    boundary_edges = _detect_boundary_edges(F, labels)
    if logger is not None:
        logger.debug(f"Detected {len(boundary_edges)} boundary edges")

    # 2) extract edge loops
    loops = _extract_loops_from_edges(boundary_edges)
    if logger is not None:
        logger.debug(f"Extracted {len(loops)} loops")

    # 3) apply smoothing to each loop
    V_after = V.copy()
    for li, loop in enumerate(loops):
        if logger is not None:
            logger.debug(f" Loop {li}: {len(loop)} verts")
        V_after = _smooth_polyline(V_after, loop,
                                    iters=iters, alpha=alpha,
                                    project=True, V_orig=V, F=F)
    return boundary_edges, V_after



def run_boundary_refine(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Params
    min_cluster = params.get("min_cluster", 30)
    iter_label_smooth = params.get("iter_label_smooth", 10)
    iter_edge_smooth = params.get("iter_edge_smooth", 5)
    alpha_edge_smooth = params.get("alpha_edge_smooth", 0.5)
    subdivision_level = params.get("subdivision_level", 2)

    # Log setup
    log_dir = path_dict['log_dir'] / "boundary_refine"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: boundary refinement")

    # Load data
    mesh_path = path_dict['colored_mesh_path']
    label_path = path_dict['colored_mesh_dir'] / "fcol_labels.npy"
    palette_path = path_dict['palette_dir'] / "palette.npy"
    
    V, F, *_ = igl.read_triangle_mesh(mesh_path.as_posix())
    palette = np.load(palette_path) / 255
    labels = np.load(label_path).astype(int)
    fcols = palette[labels]
    write_face_color_ply(log_dir / "0_initial.ply", V, F, fcols)

    ## 0. Decal region removal
    # Make decal point cloud
    decal_path = path_dict['decal_pcd_path']
    with open(path_dict['decal_dir'] / "decal_label.txt", "r") as f:
        decal_color_label = int(f.read().strip())
    decal_pcd = trimesh.load(decal_path, process=False)
    decal_points = np.load(path_dict["decal_dir"] / "decal_points.npy")
    decal_colors = np.load(path_dict["decal_dir"] / "decal_colors.npy")
    # decal_face_idx = np.load(path_dict["decal_dir"] / "decal_face_idx.npy")
    mesh = trimesh.load(path_dict['colored_mesh_path'], process=False)
    _, _, decal_face_idx = mesh.nearest.on_surface(decal_points)
    labels[decal_face_idx] = decal_color_label-1
    fcols = palette[labels]
    write_face_color_ply(log_dir / "0_1_decal_removal.ply", V, F, fcols)

    ## 1. Label smoothing
    labels = smooth_face_labels(F, labels, iters=iter_label_smooth)
    fcols = palette[labels]
    write_face_color_ply(log_dir / "1_smooth.ply", V, F, fcols)
    logger.debug("label smoothing done")

    ## 2. Remove small clusters
    labels, removed_mask = repaint_small_components(V, F, labels, min_cluster=min_cluster)
    fcols = palette[labels]
    write_face_color_ply(log_dir / "2_mincluster.ply", V, F, fcols)
    logger.debug(f"Min cluster removed: {np.sum(removed_mask)}")

    ## 3. Edge loop smoothing
    boundary_edges, V_after = edge_loop_smoothing(V, F, labels, iters=iter_edge_smooth, alpha=alpha_edge_smooth)
    write_face_color_ply(log_dir / "4_final.ply", V_after, F, fcols)
    logger.debug("Edge loop smoothing done")
    # Save edge indices
    edges = np.array(boundary_edges)
    np.save(path_dict['color_boundary_edges_path'], edges)

    # Save result
    write_face_color_ply(path_dict['colored_mesh_refine_path'], V_after, F, fcols)

    return True