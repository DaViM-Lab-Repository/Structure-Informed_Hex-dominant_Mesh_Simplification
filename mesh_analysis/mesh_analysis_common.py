'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-16 23:27:56
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-16 23:27:56
FilePath: mesh_analysis/mesh_analysis_common.py
'''
import numpy as np


def check_angle_between_two_edges(mesh, eids):
    if len(eids) < 2:
        return False, 0
    eid_1 = eids[0]
    edge_1 = mesh.Edges[eid_1]
    eid_2 = eids[1]
    edge_2 = mesh.Edges[eid_2]
    a = set(edge_1.Vids).intersection(set(edge_2.Vids)).pop()
    b = edge_1.Vids[0] if edge_1.Vids[0] != a else edge_1.Vids[1]
    c = edge_2.Vids[0] if edge_2.Vids[0] != a else edge_2.Vids[1]
    res = check_angle_3_points_vid(mesh, a, b, c)
    return True, res


def check_angle_3_points_vid(mesh, vid_a, vid_b, vid_c):
    a_xyz = np.array(mesh.Vertices[vid_a].xyz())
    b_xyz = np.array(mesh.Vertices[vid_b].xyz())
    c_xyz = np.array(mesh.Vertices[vid_c].xyz())
    return check_angle_3_points_xyz(a_xyz, b_xyz, c_xyz)


def check_angle_3_points_xyz(a_xyz, b_xyz, c_xyz):
    ab = b_xyz - a_xyz
    ab_norm = np.linalg.norm(ab)
    if ab_norm == 0:
        return 0
    ab = ab / ab_norm
    ac = c_xyz - a_xyz
    ac_norm = np.linalg.norm(ac)
    if ac_norm == 0:
        return 0
    ac = ac / ac_norm

    cos_angle = np.dot(ab, ac)
    return abs(cos_angle)


def get_face_tri_corner(mesh, vid, fid):
    face = mesh.Faces[fid]
    a = vid
    a_i = face.Vids.index(a)

    b_i = (a_i + 1) % len(face.Vids)
    b = face.Vids[b_i]

    c_i = (a_i - 1) % len(face.Vids)
    c = face.Vids[c_i]

    return a, b, c


def get_mesh_all_vertex_cos(mesh):
    all_cos_res = {}
    for vid in mesh.Vertices:
        all_cos_res[vid] = get_mesh_vertex_cos(mesh, vid)
    return all_cos_res


def get_mesh_vertex_cos(mesh, vid):
    cos_values = []
    vert = mesh.Vertices[vid]
    for fid in vert.neighboring_Fids:
        cos_res = get_mesh_vertex_cos_in_face(mesh, vid, fid)
        cos_values.append(cos_res)
    return cos_values


def get_mesh_vertex_cos_in_face(mesh, vid, fid):
    a, b, c = get_face_tri_corner(mesh, vid, fid)
    cos_res = check_angle_3_points_vid(mesh, a, b, c)
    return cos_res


def get_mesh_all_face_corner(mesh):
    all_cos_res = {}
    for fid in mesh.Faces:
        face = mesh.Faces[fid]
        face_vid_cos = {}
        for vid in face.Vids:
            face_vid_cos[vid] = get_mesh_vertex_cos_in_face(mesh, vid, fid)
        all_cos_res[fid] = face_vid_cos
    return all_cos_res
