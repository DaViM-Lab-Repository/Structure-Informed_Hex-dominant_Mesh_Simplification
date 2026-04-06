'''
Author: Lei Si
Date: 2022-08-22 11:48:04
LastEditTime: 2022-09-09 01:29:04
LastEditors: Lei Si
Description: 
FilePath: \\hexa_dominant_layer_simplification\\meshLoader\\meshCommon.py
YooooHooooo
'''
import numpy as np
from tqdm import tqdm
# gc : https://stackoverflow.com/questions/2473783/is-there-a-way-to-circumvent-python-list-append-becoming-progressively-slower
import gc
from copy import deepcopy
import pandas

Interior_Regular_DEGREE_V = 6
Boundary_Regular_DEGREE_V = 5

# https://github.com/microsoft/pylance-release/issues/3277#issuecomment-1238905167
def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.cross(a, b)

# assume vids are ordered
def convert_to_tri(vids):
    if len(vids) == 3:
        return [vids]
    if len(vids) < 3:
        return []
    out_tri = []
    v0 = vids[0]
    for i in range(1, len(vids) - 1):
        tmp = [v0, vids[i], vids[i + 1]]
        out_tri.append(tmp)
    return out_tri

def convert_bnd_faces_to_tri_faces(mesh, init_step=False):
    ref_tri_faces = []
    for fid in mesh.Faces:
        face = mesh.Faces[fid]
        if init_step and (len(face.neighboring_Cids) != 1):
            continue
        if (not init_step) and (not face.is_boundary):
            continue
        # if init_step:
        #     if len(face.neighboring_Cids) != 1:
        #         continue
        # else:
        #     if face.is_boundary:
        #         continue
        out_tri = convert_to_tri(face.Vids)
        if len(out_tri) == 0:
            continue
        ref_tri_faces.extend(out_tri)
    return ref_tri_faces

# faces to edges 
def face_list_to_edge_list(faces_vids):
    # vertex number is edge number in a face list
    print("converting faces to edges ...")
    edge_dict = {}
    all_edges = []
    faces_eids = []
    for f in tqdm(faces_vids):
        face_eids = []
        f_edges = face_to_edges(f)
        for edge in f_edges:
            edge_key = tuple(edge)
            if edge_key not in edge_dict:
                eid = len(all_edges)
                all_edges.append(edge)
                edge_dict[edge_key] = eid
            else:
                eid = edge_dict[edge_key]
            face_eids.append(eid)
        faces_eids.append(face_eids)
    print("converting faces to edges ... done")
    return all_edges, faces_eids


# split a n-vertices face to n edges
def face_to_edges(face_vids):
    edges = []
    n = len(face_vids)
    vids = face_vids
    for i in range(n):
        v0 = i % n
        v1 = (i + 1) % n
        edge = [vids[v0], vids[v1]]
        edge.sort()
        edges.append(edge)
    return edges


def check_common_elements(list_0, list_2):
    return set(list_0) & set(list_2)


# mixed prodcut can be considered as the volume of a hexa
# all vertex point to v0
# def mixed_product(v0, v1, v2, v3):
#     a = normalize(np.array(v1) - np.array(v0))
#     b = normalize(np.array(v2) - np.array(v0))
#     c = normalize(np.array(v3) - np.array(v0))
#     bc_cross = normalize(cross(b, c))
#     abc_mixed = np.dot(bc_cross, a)
#     return abc_mixed

def mixed_product(v0, v1, v2, v3):
    a = np.array(v1) - np.array(v0)
    b = np.array(v2) - np.array(v0)
    c = np.array(v3) - np.array(v0)
    bc_cross = cross(b, c)
    abc_mixed = np.dot(a, bc_cross)
    return abc_mixed


def normalize(v):
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm


def add_face_cell_orientation(cells):
    # each cell contain face id for the cell
    # add Face Orientation And Cell orientation
    new_cells = []
    for cell in cells:
        new_c = list()
        new_c.append(cell)
        new_c.append([0 for i in range(len(cell))]) # face orientation
        new_c.append(0) # cell orientation
        new_cells.append(new_c)
    return new_cells


def reduce_id_groups(ll):
    l = deepcopy(ll)
    s = set()
    for i in l:
        s.update(i)
    for i in s:
        components = [x for x in l if i in x]
        for j in components:
            l.remove(j)
        new_group = set()
        for c in components:
            new_group.update(c)
        l += [list(new_group)]
    return l


def varify_and_clean_file_data(faces, polys):
    new_faces = []
    for f in faces:
        n = f[0]
        vids = f[1:]
        if n != len(vids):
            print("not match face ----- ")
            print(f)
        new_faces.append(vids)

    new_polys = []
    for p in polys:
        new_p = [p[0][1:], p[1][1:], p[2]]
        for i in range(len(p) - 1):
            if p[i][0] != len(new_p[i]):
                print("not match poly ----")
                print(p)
        new_polys.append(new_p)
    return new_faces, new_polys


def remove_duplicate_faces_and_remapping(faces, polys):
    v_to_f = {}
    for i, face_vids in enumerate(faces):
        for vid in face_vids:
            if vid not in v_to_f:
                v_to_f[vid] = set()
            v_to_f[vid].add(i)
    face_new_id = [-1] * len(faces)
    new_face_list = []
    for i, face_vids in enumerate(faces):
        # marked faces
        if face_new_id[i] != -1:
            continue
        new_id = len(new_face_list)
        face_new_id[i] = new_id
        new_face_list.append(face_vids)
        # search faces
        vid = face_vids[0]
        fids = v_to_f[vid]
        for fid in fids:
            if set(face_vids) == set(faces[fid]):
                face_new_id[fid] = new_id
    # remap cells
    new_polys = []
    for poly in polys:
        new_fids = set()
        for fid in poly[0]:
            new_fids.add(face_new_id[fid])
        if len(new_fids) > 3:
            poly[0] = list(new_fids)
            poly[1] = [0] * len(new_fids)
            new_polys.append(poly)
    return new_face_list, new_polys


def find_duplicate_elements(element_list, order_matter=True):
    if order_matter:
        new_list = element_list
    else:
        new_list = [set(x) for x in element_list]
    return len(element_list) - len(np.unique(new_list, axis=0))
    # existing_elements = []
    # duplicate_count = 0
    # for e in element_list:
    #     ee = set(e)
    #     if order_matter:
    #         ee = e
    #     if ee in existing_elements:
    #         duplicate_count += 1
    #     else:
    #         existing_elements.append(ee)
    # return duplicate_count


# polys without number of elements in the row begining
def remove_unused_elements(vertices, faces, polys):
    face_usage_map = [0] * len(faces)
    for p in polys:
        for fid in p[0]:
            face_usage_map[fid] = 1
    if all(face_usage_map):
        new_faces = faces
        new_poly = polys
    else:
        new_faces = []
        face_id_map = [-1] * len(faces)
        for i, usage in enumerate(face_usage_map):
            if not usage:
                continue
            face_id_map[i] = len(new_faces)
            new_faces.append(faces[i])
        # reindex
        new_poly = []
        for p in polys:
            new_fids = []
            for fid in p[0]:
                new_fids.append(face_id_map[fid])
            poly = [new_fids, p[1], p[2]]
            new_poly.append(poly)
    # vertex
    vertex_usage_map = [0] * len(vertices)
    for f in new_faces:
        for v in f:
            vertex_usage_map[v] = 1
    if all(vertex_usage_map):
        new_v = vertices
        new_f = new_faces
    else:
        new_v = []
        vert_id_map = [-1] * len(vertices)
        for i, usage in enumerate(vert_id_map):
            if not usage:
                continue
            vert_id_map[i] = len(new_v)
            new_v.append(vertices[i])
        # reindex
        new_f = []
        for fvids in new_faces:
            new_vids = []
            for vid in fvids:
                new_vids.append(vert_id_map[vid])
            new_f.append(new_vids)
    return new_v, new_f, new_poly


def save_mesh_data(file_path, mesh, iteration=0):
    print(f"save iter {iteration} data into {file_path}")
    mesh_data = mesh.get_mesh_statistic_dict()
    # mesh_data["iter"] = iteration
    # print(mesh_data)
    df = pandas.DataFrame(data=mesh_data, index=[iteration])
    if iteration == 0:
        df.to_csv(file_path, mode="w", index=True)
    else:
        df.to_csv(file_path, mode="a", index=True, header=False)


def is_face_close(face_vids, face_edge_vids_dict):
    vert_degree = {vid: set() for vid in face_vids}
    for eid in face_edge_vids_dict:
        edge_vids = face_edge_vids_dict[eid]
        for vid in edge_vids:
            vert_degree[vid].update(edge_vids)
    for vid in vert_degree:
        vert_degree[vid].remove(vid)
        n = len(vert_degree[vid])
        if n != 2:
            return False
    return True


# for internal, the ideal degree is 6
# for bnd, the ideal degree is the degree of vertex itself
# and for collapsed vertex, the ideal degree is the max(v1d, v2d)
# if degree of collapsed vertex <= max()
# return 0
def get_vertex_degree_gap(degree, ideal_degree, is_bnd):
    if is_bnd:
        if degree <= ideal_degree:
            return 0
        return abs(degree - ideal_degree)
    else:
        # ideal_degree = Interior_Regular_DEGREE_V
        return abs(degree - Interior_Regular_DEGREE_V)


def sort_dict(data):
    sorted_data = sorted(data.items(), key=lambda x: x[1], reverse=True)
    return sorted_data


def augment_to_parallel_edges(parallel_eids, mesh,
                              edge_scope, cell_scope,
                              no_neighbor_edge=False):
    # complete parallel edges
    candidate_parallel_mesh_edges = list(parallel_eids)
    all_parallel_mesh_edges = set()
    while candidate_parallel_mesh_edges:
        eid = candidate_parallel_mesh_edges.pop()
        if eid in all_parallel_mesh_edges:
            continue
        if eid not in edge_scope:
            continue
        edge = mesh.Edges[eid]
        # in each parallel group
        # no parallel edge should neighbor with each other
        if no_neighbor_edge and check_common_elements(edge.neighboring_Eids, all_parallel_mesh_edges):
            continue
        all_parallel_mesh_edges.add(eid)
        # in scope cell and eids
        in_scope_cids = check_common_elements(edge.neighboring_Cids, cell_scope)
        edge_neighbor_cell_eids = set()
        for cid in in_scope_cids:
            cell = mesh.Cells[cid]
            edge_neighbor_cell_eids.update(cell.Eids)
        valid_parallel_eids = check_common_elements(edge_neighbor_cell_eids, edge.parallels)
        valid_parallel_eids_clean = check_common_elements(valid_parallel_eids, mesh.Edges)
        if valid_parallel_eids_clean != valid_parallel_eids:
            print(f"some edge in valid_parallel_eids is not in mesh.Edges : "
                  f"{valid_parallel_eids.difference(valid_parallel_eids_clean)}")
        # valid_parallel_eids = check_common_elements(valid_parallel_eids, edge_scope)
        candidate_parallel_mesh_edges.extend(valid_parallel_eids_clean)
    return all_parallel_mesh_edges


def check_valid_corners(vert_map, corner):
    # skip corner if contain more than 2 vid in the vert map
    # it means the corner has an edge that is merged
    # skip those corners
    tmp = check_common_elements(vert_map.keys(), corner)
    new_vid_set = set()
    for tmp_v in tmp:
        new_vid_set.add(vert_map[tmp_v])
    # if all vert in tmp are mapped to same new vid
    # those two edge is merged to same place
    if len(new_vid_set) == 1:
        return []
    return corner


# def create_new_dict():
#     all_statistic_dict = {
#         "Mesh Path": "",
#         "iter" : "",
#         "vertex num": 0,
#         "edge num": 0,
#         "face num": 0,
#         "cell num": 0,
#         "hexa cell num": 0,
#         "non hexa cell num": 0,
#         "hexa ratio": 0,
#         "max poly face num": 0,
#         "Max Scaled Jacobian": 0,
#         "Min Scaled Jacobian": 0,
#         "Average Scaled Jacobian": 0,
#         "Inverted Hex": 0,
#         # single
#         "single collapse vertex num": 0,
#         "single collapse edge num": 0,
#         "single collapse face num": 0,
#         "single collapse cell num": 0,
#         "single collapse hexa cell num": 0,
#         "single collapse non hexa cell num": 0,
#         "single collapse hexa ratio": 0,
#         "single collapse max poly face num": 0,
#         "single collapse Max Scaled Jacobian": 0,
#         "single collapse Min Scaled Jacobian": 0,
#         "single collapse Average Scaled Jacobian": 0,
#         "single collapse Inverted Hex": 0,
#         "single collapse time": 0,
#         # local
#         "local collapse vertex num": 0,
#         "local collapse edge num": 0,
#         "local collapse face num": 0,
#         "local collapse cell num": 0,
#         "local collapse hexa cell num": 0,
#         "local collapse non hexa cell num": 0,
#         "local collapse hexa ratio": 0,
#         "local collapse max poly face num": 0,
#         "local collapse Max Scaled Jacobian": 0,
#         "local collapse Min Scaled Jacobian": 0,
#         "local collapse Average Scaled Jacobian": 0,
#         "local collapse Inverted Hex": 0,
#         "local collapse time": 0,
#         # sheet
#         "sheet collapse vertex num": 0,
#         "sheet collapse edge num": 0,
#         "sheet collapse face num": 0,
#         "sheet collapse cell num": 0,
#         "sheet collapse hexa cell num": 0,
#         "sheet collapse non hexa cell num": 0,
#         "sheet collapse hexa ratio": 0,
#         "sheet collapse max poly face num": 0,
#         "sheet collapse Max Scaled Jacobian": 0,
#         "sheet collapse Min Scaled Jacobian": 0,
#         "sheet collapse Average Scaled Jacobian": 0,
#         "sheet collapse Inverted Hex": 0,
#         "sheet collapse time": 0,
#         # refine
#         "refine vertex num": 0,
#         "refine edge num": 0,
#         "refine face num": 0,
#         "refine cell num": 0,
#         "refine hexa cell num": 0,
#         "refine non hexa cell num": 0,
#         "refine hexa ratio": 0,
#         "refine max poly face num": 0,
#         "refine Max Scaled Jacobian": 0,
#         "refine Min Scaled Jacobian": 0,
#         "refine Average Scaled Jacobian": 0,
#         "refine Inverted Hex": 0,
#         "refine time": 0,
#         # smooth
#         "smooth vertex num": 0,
#         "smooth edge num": 0,
#         "smooth face num": 0,
#         "smooth cell num": 0,
#         "smooth hexa cell num": 0,
#         "smooth non hexa cell num": 0,
#         "smooth hexa ratio": 0,
#         "smooth max poly face num": 0,
#         "smooth Max Scaled Jacobian": 0,
#         "smooth Min Scaled Jacobian": 0,
#         "smooth Average Scaled Jacobian": 0,
#         "smooth Inverted Hex": 0,
#         "smooth time": 0,
#     }
#     return all_statistic_dict

def create_new_dict():
    all_statistic_dict = {
        "Mesh Path": "",
        "iter" : "",
        "step" : "",
        "vertex num": 0,
        "edge num": 0,
        "face num": 0,
        "cell num": 0,
        "hexa cell num": 0,
        "non hexa cell num": 0,
        "hexa ratio": 0,
        "max poly face num": 0,
        "Max Scaled Jacobian": 0,
        "Min Scaled Jacobian": 0,
        "Average Scaled Jacobian": 0,
        "Inverted Hex": 0,
        "time": 0
    }
    return all_statistic_dict
