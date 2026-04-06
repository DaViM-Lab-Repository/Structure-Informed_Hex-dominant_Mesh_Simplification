import numpy as np
from mesh_structure.mesh_common import check_common_elements, cross, check_valid_corners
from mesh_optimization.mesh_projection import MeshProjection
from math import sqrt
from copy import deepcopy

class MeshHexQualityValue:
    def __init__(self):
        self.max_jacobian = -2
        self.min_jacobian = 2
        self.average_jacobian = 0
        self.visited_cids = set()
        self.number_of_valid_corner = 0
        #
        self.inverted_hex = set()
        self.collapsed_hex = set()
        self.inverted_cell = set()
        self.collapsed_cell = set()
        # check merged edge usage
        self.has_vert_map = False
        self.vert_xyz = None
        self.vert_map = None
        # scaled jacobian value for each corner
        self.corner_res = {}

class HexaScaledJacobian(MeshProjection, MeshHexQualityValue):
    def __init__(self, mesh, ref_surface_projector, deep_copy_flag=True):
        # self.deep_copy_flag = deep_copy_flag
        MeshProjection.__init__(self, mesh, ref_surface_projector, make_mesh_copy=deep_copy_flag)
        MeshHexQualityValue.__init__(self)
        # should set a very small value
        self.dbl_min = 1e-6

    def mesh_hex_scaled_jacobian(self):
        self.mesh.cell_f_ori_sym = False
        self.update_all_face_orientations()
        self.visited_cids = set()
        self.max_jacobian = -2
        self.min_jacobian = 2
        self.average_jacobian = 0
        self.number_of_valid_corner = 0
        self.inverted_hex = set()
        self.collapsed_hex = set()
        self.corner_res = {}

        for cid in self.mesh.Cells:
            res = self.get_hex_scaled_jacobian(cid)
            if not res:
                continue
            for js in res:
                if js == -2:
                    self.collapsed_hex.add(cid)
                    continue
                if js > self.max_jacobian:
                    self.max_jacobian = js
                if js < self.min_jacobian:
                    self.min_jacobian = js
                if np.isnan(js):
                    continue
                self.average_jacobian += js
                if js <= 0:
                    self.inverted_hex.add(cid)
                self.number_of_valid_corner += 1
        # for vertex not corner is valid, assign -2
        if self.number_of_valid_corner == 0:
            self.average_jacobian = -2
            return
        # update average
        self.average_jacobian = self.average_jacobian / self.number_of_valid_corner

    # for merged edge new position check
    def set_vert_map(self, vert_xyz, vert_map):
        self.vert_xyz = vert_xyz
        self.vert_map = vert_map
        self.has_vert_map = True

    def reset_vert_map(self):
        self.vert_xyz = None
        self.vert_map = None
        self.has_vert_map = False

    # if input is a ring cell
    # create a vmesh for ring cell's background mesh
    # get scaled jacobian value of the vmesh.
    # return min max ave
    def get_hex_scaled_jacobian(self, cid):
        res = []
        # calculate scaled jacobian
        corner_list = self.get_hex_corner_vids(cid)
        if not corner_list:
            return res
        for corner in corner_list:
            corner = self.update_corner_vertex_order(corner, cid)
            if len(corner) != 4:
                # res.append(0)
                return []
            if self.has_vert_map:
                tmp = check_valid_corners(self.vert_map, corner)
                if len(tmp) == 0:
                    continue
                verts_position = self.vids_to_position_with_vert_map(tmp)
            else:
                verts_position = self.vids_to_position(corner)
            js = self.scaled_jacobian_corner(verts_position)
            # for corner dict
            corner_id = len(self.corner_res)
            self.corner_res[corner_id] = {"corner": corner, "sj": js, "cid": cid}
            res.append(js)
        return res

    def get_vid_scaled_jacobin(self, vid):
        vid_sj = []
        for cid in self.corner_res:
            corner = self.corner_res[cid]["corner"]
            if vid != corner[0]:
                continue
            vid_sj.append(self.corner_res[cid]["sj"])
        return vid_sj

    def vids_to_position(self, vids):
        vert_xyz = []
        for vid in vids:
            vert = self.mesh.Vertices[vid]
            vert_xyz.append(np.array(vert.xyz()))
        return vert_xyz

    def vids_to_position_with_vert_map(self, vids):
        if not self.has_vert_map:
            return self.vids_to_position(vids)
        all_vert_xyz = []
        for vid in vids:
            if vid in self.vert_map:
                vert_xyz = np.array(self.vert_xyz[self.vert_map[vid]])
            else:
                vert = self.mesh.Vertices[vid]
                vert_xyz = np.array(vert.xyz())
            all_vert_xyz.append(vert_xyz)
        return all_vert_xyz

    def get_hex_corner_vids(self, cid):
        # [v0 v1 v2 v3], v0 is the corner
        corner_vid_list = []
        cell = self.mesh.Cells[cid]
        if not cell.is_hexa():
            return corner_vid_list
        for vid in cell.Vids:
            corner_vids = [vid]
            vert = self.mesh.Vertices[vid]
            in_hex_edges = check_common_elements(cell.Eids, vert.neighboring_Eids)
            nvids = set()
            for eid in in_hex_edges:
                edge = self.mesh.Edges[eid]
                nvids.update(edge.Vids)
            nvids.remove(vid)
            corner_vids.extend(nvids)
            corner_vid_list.append(corner_vids)

        return corner_vid_list

    def get_cell_center(self, cid):
        vertices = []
        for vid in self.mesh.Cells[cid].Vids:
            vert = self.mesh.Vertices[vid]
            vertices.append(vert.xyz())
        center = np.mean(vertices, axis=0)
        return center

    def update_corner_vertex_order(self, vids, cid):
        cell = self.mesh.Cells[cid]
        face_vids = []
        for i, fid in enumerate(cell.Fids):
            face = self.mesh.Faces[fid]
            if check_common_elements(face.Vids, vids[:3]) == set(vids[:3]):
                face_vids = deepcopy(face.Vids)
                if cell.faceOrientations[i]:
                    face_vids.reverse()
        if len(face_vids) == 0:
            print("invalid first three vids")
            return []
        i = face_vids.index(vids[0])
        vid_1 = face_vids[(i + 1) % len(face_vids)]
        vid_2 = face_vids[(i - 1) % len(face_vids)]
        vids[1] = vid_1
        vids[2] = vid_2
        return vids

    # [v0, v1, v2, v3]
    # v0 -> v1
    # point to
    # v0 -> v2
    def scaled_jacobian_corner(self, _node_pos):
        if len(_node_pos) > 4:
            print("input to many coordinates.")
            return -2

        # J
        node_pos = _node_pos
        xxi = node_pos[1] - node_pos[0]
        xet = node_pos[2] - node_pos[0]
        xze = node_pos[3] - node_pos[0]
        # dot product and cross product
        # in VTK verdict vector.
        # https://github.com/Kitware/VTK/blob/master/ThirdParty/verdict/vtkverdict/VerdictVector.hpp
        # * is cross product
        # % is dot product
        # Jacobi = np.dot(xxi, np.cross(xet, xze))  # this part require vector operators

        Jacobi = np.dot(xxi, cross(xet, xze))

        # calculate squared length for each vector
        len1_sq = np.linalg.norm(xxi) ** 2
        len2_sq = np.linalg.norm(xet) ** 2
        len3_sq = np.linalg.norm(xze) ** 2

        # return a value to see error
        # collapsed element
        if (len1_sq < self.dbl_min
                or len2_sq < self.dbl_min
                or len3_sq < self.dbl_min):
            return -2

        lengths = sqrt(len1_sq * len2_sq * len3_sq)
        if lengths == 0:
            return 0
        norm_jac = Jacobi / lengths
        return norm_jac
