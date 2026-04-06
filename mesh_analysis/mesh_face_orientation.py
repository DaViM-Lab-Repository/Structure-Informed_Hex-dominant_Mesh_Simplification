# from scipy.spatial import ConvexHull
import numpy as np
from mesh_structure.mesh_common import cross
from copy import deepcopy

def signed_volume(a, b, c, d):
    """
    Calculate the signed volume of a tetrahedron given its four vertices.

    Parameters:
    - a, b, c, d: numpy arrays representing the coordinates of the vertices

    Returns:
    - signed_volume: float representing the signed volume of the tetrahedron
    """
    return (1 / 6) * np.dot(np.cross(b - a, c - a), d - a)


class MeshFaceOrientation:
    def __init__(self, mesh, make_mesh_copy=True):
        self.deep_copy_flag = make_mesh_copy
        if self.deep_copy_flag:
            self.mesh = deepcopy(mesh)
        else:
            self.mesh = mesh
        self.convex_hex = set()
        self.degree_threshold = 30 # 30 check line 247 as well
        self.sharp_feature_updated = False

    def update_all_face_orientations(self):
        if self.mesh.cell_f_ori_sym:
            return
        # print("updating all hex face orientations ...")
        for cid in self.mesh.Cells:
            self.update_cell_face_orientation(cid)
        self.mesh.cell_f_ori_sym = True
        # print("updating all hex face orientations ... done")

    # signed volume approach
    def update_cell_face_orientation(self, cid):
        cell = self.mesh.Cells[cid]
        # print(cell.faceOrientations)
        # [0, 0, 0, 0]
        # if not cell.is_hexa():
        #     return False
        self.symmetry_cell_face_orientation(cid)
        signed_volume_sum = self.calculate_cell_signed_volume(cid)
        # wish faces point inward
        if signed_volume_sum < 0:
            cell.faceOrientations = [1 if x == 0 else 0 for x in cell.faceOrientations]

    # ----------------------------------------------------------------------------------------------
    def calculate_cell_signed_volume(self, cid):
        cell = self.mesh.Cells[cid]
        # if not cell.is_hexa():
        #     return 0
        cell_vert_xyz = []
        for vid in cell.Vids:
            vert = self.mesh.Vertices[vid]
            cell_vert_xyz.append(np.array(vert.xyz()))
        cell_center = np.mean(cell_vert_xyz, axis=0)
        signed_volume_sum = 0
        for i, fid in enumerate(cell.Fids):
            signed_volume_sum += self.calculate_signed_volume_face(fid, cell.faceOrientations[i],
                                                                   cell_center, cell.Vids, cell_vert_xyz)
        return signed_volume_sum

    # positive means orientation is ccw
    # negative means orientation is cw
    # face is point inward of the cell
    def calculate_signed_volume_face(self, fid, face_orientation, cell_center, cell_vids, vert_xyz):
        face = self.mesh.Faces[fid]
        face_vids = list(face.Vids)
        if face_orientation:
            face_vids.reverse()
        sum_signed_volume = 0
        for i, vid in enumerate(face_vids):
            a_i = cell_vids.index(face_vids[i])
            b_i = cell_vids.index(face_vids[(i + 1) % len(face_vids)])
            c_i = cell_vids.index(face_vids[(i - 1) % len(face_vids)])
            a = vert_xyz[a_i]
            b = vert_xyz[b_i]
            c = vert_xyz[c_i]
            sum_signed_volume += signed_volume(a, b,
                                               c, cell_center)
        return sum_signed_volume

    # ----------------------------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------
    # 1 - face normal point outside
    # 0 - face normal point inside
    def symmetry_cell_face_orientation(self, cid):
        cell = self.mesh.Cells[cid]
        face_orientations = [0] * len(cell.Fids)
        # symmetry to first face
        f_0 = -1
        for f in cell.Fids:
            face_0 = self.mesh.Faces[f]
            cell_nfids = set(cell.Fids).intersection(set(face_0.neighboring_Fids))
            if len(cell_nfids) != 0:
                f_0 = f
                break
        if f_0 == -1:
            print(f"cell {cid} does not update face orientation !!!")
            cell.faceOrientations = face_orientations
            return

        # next fid for bottom face and verification
        f_1 = 0
        for fid in cell_nfids:
            f_1 = fid
            if self.symmetry_two_face_orientations(f_0, 0, fid, 0) == 1:
                nf_index = list(cell.Fids).index(fid)
                face_orientations[nf_index] = 1
        # check and symmetry bottom face
        face_1 = self.mesh.Faces[f_1]
        nf1_index = list(cell.Fids).index(f_1)
        cell_nfids_1 = set(cell.Fids).intersection(face_1.neighboring_Fids)
        for fid in cell_nfids_1:
            nf_index = list(cell.Fids).index(fid)
            if self.symmetry_two_face_orientations(f_1, face_orientations[nf1_index],
                                                   fid, face_orientations[nf_index]) == 1:
                # if fid in cell_nfids:
                #     print(f"a face {fid} is symmetrized but been updated again ...")
                face_orientations[nf_index] = 1
        cell.faceOrientations = face_orientations

    # 0 means no change
    # 1 means reverse f_1
    # -1 not valid
    def symmetry_two_face_orientations(self, f_0, orientation_0, f_1, orientation_1):
        face_0 = self.mesh.Faces[f_0]
        face_1 = self.mesh.Faces[f_1]
        if f_1 not in face_0.neighboring_Fids:
            return -1
        eid = set(face_1.Eids).intersection(face_0.Eids)
        # if len(eid) > 1:
        #     print(f"a cell contain face sharing {eid} edges ...")
        eid = eid.pop()
        e_vids = self.mesh.Edges[eid].Vids
        # face 0 vid order
        v_index_face_0 = []
        # face vids 0 list
        face_0_vids = list(face_0.Vids)
        if orientation_0:
            face_0_vids.reverse()
        # face 1 vid order
        v_index_face_1 = []
        # face vids 1 list
        face_1_vids = list(face_1.Vids)
        for vid in e_vids:
            if vid not in face_1_vids:
                print(f"face {f_1} has edge {eid} but no {vid} in the face ....")
                print(f"edge {eid} vids : {self.mesh.Edges[eid].Vids} ....")
                print(f"face {f_1} vids : {face_1_vids} ....")
            if vid not in face_0_vids:
                print(f"face {f_0} is not neighbor to edge {eid} ....")
        if orientation_1:
            face_1_vids.reverse()
        for vid in e_vids:
            v_index_face_0.append(list(face_0_vids).index(vid))
            v_index_face_1.append(list(face_1_vids).index(vid))
        # direction
        # contiue direction of face 0
        d0 = face_direction_code(face_0_vids, v_index_face_0)
        # contiue direction of face 0
        d1 = face_direction_code(face_1_vids, v_index_face_1)
        if d0 < 0 or d1 < 0:
            print(f"face {f_0} or face {f_1} contain edges that could not be symmetrized")
            return -1
        # two neighboring faces have different direction
        if d0 is not d1:
            return 0
        return 1

    def detect_sharp_vertex(self, force_update=False):
        if (not force_update) and self.sharp_feature_updated:
            return

        self.sharp_feature_updated = True
        self.detect_sharp_edges()

        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid]
            vert.is_sharp = False

            all_bnd_eids = set()
            sharp_bnd_eids = set()

            for eid in vert.neighboring_Eids:
                edge = self.mesh.Edges[eid]
                if not edge.is_boundary:
                    continue
                #
                all_bnd_eids.add(eid)
                if edge.is_sharp:
                    sharp_bnd_eids.add(eid)
                    vert.is_sharp = True

            if sharp_bnd_eids:
                vert.sharp_vertex_moveable_eids = sharp_bnd_eids
            # else:
            #     vert.sharp_vertex_moveable_eids = all_bnd_eids

    def detect_sharp_edges(self):
        for eid in self.mesh.Edges:
            edge = self.mesh.Edges[eid]
            edge.is_sharp = False
            if not edge.is_boundary:
                continue
            #
            if self.is_edge_at_sharp_feature(eid):
                edge.is_sharp = True

    def is_edge_at_sharp_feature(self, eid, degree_threshold=30):
        if not self.mesh.cell_f_ori_sym:
            self.update_all_face_orientations()
        edge = self.mesh.Edges[eid]

        if not edge.is_boundary:
            return False

        # bnd faces
        bnd_fids = set()
        for fid in edge.neighboring_Fids:
            face = self.mesh.Faces[fid]
            if not face.is_boundary:
                continue
            bnd_fids.add(fid)
        if len(bnd_fids) != 2:
            print(f"bnd edge {eid} contains {len(bnd_fids)} bnd faces")
            # non-manifold consider as not sharp
            return False

        # face angle
        bnd_fids = list(bnd_fids)
        f_1 = bnd_fids[0]
        f_1_normal = self.face_normal_on_edge(eid, f_1)
        f_2 = bnd_fids[1]
        f_2_normal = self.face_normal_on_edge(eid, f_2)
        cos_angle = np.dot(f_1_normal, f_2_normal)

        cos_angle = max(min(cos_angle, 1.0), -1.0)

        # Cosine of 30 degrees
        self.degree_threshold = degree_threshold
        # self.degree_threshold = 30
        cos_threshold = abs(np.cos(np.radians(degree_threshold)))
        return cos_threshold > cos_angle

    def face_normal_on_edge(self, eid, fid):
        edge = self.mesh.Edges[eid]
        edge_normals = []
        for vid in edge.Vids:
            flag, n = self.face_normal_on_vertex(vid, fid)
            if not flag:
                continue
            edge_normals.append(n)
        edge_normal = np.mean(np.array(edge_normals), axis=0)
        normal_len = np.linalg.norm(edge_normal)
        if normal_len == 0 or np.isnan(edge_normal).any():
            return np.zeros(3)
        edge_normal = edge_normal / normal_len
        return edge_normal

    def face_normal_on_vertex(self, vid, fid, vid_new_xyz=None):
        a, b, c = self.mesh.convert_face_to_tri(fid, vid)
        if vid_new_xyz is None:
            a_xyz = np.array(self.mesh.Vertices[a].xyz())
        else:
            a_xyz = np.array(vid_new_xyz)
        b_xyz = np.array(self.mesh.Vertices[b].xyz())
        c_xyz = np.array(self.mesh.Vertices[c].xyz())
        ab = b_xyz - a_xyz
        ac = c_xyz - a_xyz
        n = cross(ab, ac)
        if np.linalg.norm(n) == 0:
            return False, n
        n = n / np.linalg.norm(n)
        return True, n

    def bnd_normal_on_vert(self, vid, vid_new_xyz=None):
        vert = self.mesh.Vertices[vid]

        if not vert.is_boundary:
            return True, np.zeros(3)

        vert_normals = []
        for fid in vert.neighboring_Fids:
            face = self.mesh.Faces[fid]
            if not face.is_boundary:
                continue
            flag, n = self.face_normal_on_vertex(vid, fid, vid_new_xyz)
            # print(f"vid {vid} face {fid} normal: {n}")
            if not flag:
                continue
            vert_normals.append(n)

        if len(vert_normals) == 0:
            return False, np.zeros(3)

        vert_normal = np.mean(np.array(vert_normals), axis=0)
        vert_normal_len = np.linalg.norm(vert_normal)

        if vert_normal_len == 0:
            return False, np.zeros(3)

        vert_normal = vert_normal / vert_normal_len

        return True, vert_normal


def face_direction_code(face_vids, v_index):
    d0 = -1
    if (v_index[0] + 1) % len(face_vids) != v_index[1]:
        d0 = 1
    if (v_index[0] - 1) % len(face_vids) != v_index[1]:
        d0 = 2
    return d0
    # ----------------------------------------------------------------------------------------------


