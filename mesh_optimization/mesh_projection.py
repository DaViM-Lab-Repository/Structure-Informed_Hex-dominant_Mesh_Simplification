'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-12 23:33:57
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-12 23:33:58
FilePath: mesh_optimization/mesh_projection.py
'''
import numpy as np
from mesh_optimization.mesh_projection_common import (project_to_edge,
                                                      closest_point_on_triangle_plane)
from mesh_analysis.mesh_analysis_common import check_angle_between_two_edges, get_face_tri_corner
from copy import deepcopy
from mesh_analysis.mesh_face_orientation import MeshFaceOrientation
from mesh_optimization.find_closest_point_on_ref import FindClosedPointOnRef
from mesh_structure.mesh_common import check_common_elements


class MeshProjection(MeshFaceOrientation):
    def __init__(self, mesh, ref_surface_projector, make_mesh_copy=False):
        MeshFaceOrientation.__init__(self, mesh, make_mesh_copy)
        if ref_surface_projector is not None:
            self.ref_surface_projector = ref_surface_projector
        else:
            self.ref_surface_projector = FindClosedPointOnRef(mesh, make_mesh_copy=make_mesh_copy)
        self.detect_sharp_vertex()
        self.vertex_copy = deepcopy(self.mesh.Vertices)

    # return new vert, moveable flag
    # for bnd vert only
    # projection only for keep volum
    # keep sharp feature is smoothing algorithm task
    def project_to_surface(self, vid, new_vertex_coord, eid=None):
        vert = self.mesh.Vertices[vid]
        if not vert.is_boundary:
            if np.nan in new_vertex_coord:
                return self.vertex_copy[vid].xyz(), True
            return new_vertex_coord, True
        # bnd vert
        vert_type = self.check_vertex_movement(vid, eid=None)
        if vert_type == 2:
            # return self.vertex_copy[vid].xyz(), False
            ref_vid = self.ref_surface_projector.find_closed_point_on_ref(self.vertex_copy[vid].xyz())
            if ref_vid == -1:
                return self.vertex_copy[vid].xyz(), False
            xyz = self.ref_surface_projector.ref_mesh.Vertices[ref_vid].xyz()
            return xyz, False
        if vert_type == 1:
            new_vertex_coord, _ = self.project_vert_on_edge_to_ref(vid, new_vertex_coord)
        #
        res, v_normal = self.bnd_normal_on_vert(vid)
        if res:
            Is, Cs = self.ref_surface_projector.find_intersection_on_ref_with_normal(new_vertex_coord, v_normal)
        else:
            Is, Cs = self.ref_surface_projector.find_closed_face_on_ref([new_vertex_coord])
            Cs = Cs
        return Cs, True

    def project_vert_on_edge_to_ref(self, vid, new_vertex_coord):
        min_distance = float('inf')
        closest_point = None
        # move along edges
        all_edges_start_end = []
        for eid in self.mesh.Vertices[vid].sharp_vertex_moveable_eids:
            edge = self.mesh.Edges[eid]
            edge_end = edge.Vids[1] if edge.Vids[0] == vid else edge.Vids[0]
            edge_start = self.vertex_copy[vid].xyz()
            edge_end = self.vertex_copy[edge_end].xyz()
            all_edges_start_end.append((edge_start, edge_end))

        for start_end in all_edges_start_end:
            edge_start = start_end[0]
            edge_end = start_end[1]
            projection, t = project_to_edge(np.array(edge_start), np.array(edge_end), new_vertex_coord)
            distance = np.linalg.norm(new_vertex_coord - projection)
            if distance < min_distance:
                min_distance = distance
                closest_point = projection
        # Is, Cs = self.ref_surface_projector.find_closed_face_on_ref([closest_point])
        return closest_point, True

    def project_to_surface_multi_vids(self, vids, new_vertex_coord, eids=None):
        # Project onto the closest triangle
        min_distance = float('inf')
        closest_point = None

        # vids feature vids or normal vids
        bnd_vids = set()
        feature_vids = set()
        corner_vids = set()
        for vid in vids:
            vert = self.mesh.Vertices[vid]

            # ONLY for bnd
            if not vert.is_boundary:
                continue

            bnd_vids.add(vid)
            # edges related to the vert
            vert_tps = set()
            if eids:
                for eid in eids:
                    edge = self.mesh.Edges[eid]
                    vids_in_edge = check_common_elements(edge.Vids, vids)
                    if len(vids_in_edge) == 0:
                        continue
                    tmp_vert_tp = self.check_vertex_movement(vid, eid=eid)
                    vert_tps.add(tmp_vert_tp)
            if (len(vert_tps) == 0) or (eids is None):
                vert_tp = self.check_vertex_movement(vid, eid=None)
            else:
                vert_tp = max(vert_tps)
            if vert_tp == 2:
                ref_vid = self.ref_surface_projector.find_closed_point_on_ref(self.vertex_copy[vid].xyz())
                if ref_vid == -1:
                    return self.vertex_copy[vid].xyz()
                xyz = self.ref_surface_projector.ref_mesh.Vertices[ref_vid].xyz()
                return xyz

            if vert_tp == 1:
                feature_vids.add(vid)

        if len(bnd_vids) == 0:
            return new_vertex_coord

        if len(feature_vids) != 0:
            bnd_vids = feature_vids

        for vid in bnd_vids:
            cp, mv= self.project_to_surface(vid, new_vertex_coord)
            if not mv:
                distance = 0
            else:
                distance = np.linalg.norm(new_vertex_coord - cp)
            if distance < min_distance:
                min_distance = distance
                closest_point = cp
        return closest_point

    def valid_neighbor_vids(self, vid):
        vert = self.mesh.Vertices[vid]
        valid_vids = set()

        if not vert.is_boundary:
            valid_vids.update(vert.neighboring_Vids)
            if vid in valid_vids:
                valid_vids.remove(vid)
            return valid_vids

        if len(set(vert.sharp_vertex_moveable_eids)) != 0:
            eids = set(vert.sharp_vertex_moveable_eids)
        else:
            eids = set()
            for eid in vert.neighboring_Eids:
                edge = self.mesh.Edges[eid]
                if edge.is_boundary:
                    eids.add(eid)

        for eid in eids:
            edge = self.mesh.Edges[eid]
            valid_vids.update(edge.Vids)

        if len(valid_vids):
            valid_vids.remove(vid)

        return valid_vids

    # valid_neighbor_vids based on its one ring cells and faces (for bnd only)
    def valid_neighbor_vids_one_ring_cells(self, vid):
        vert = self.mesh.Vertices[vid]
        valid_vids = set()

        if not vert.is_boundary:
            # for internal vertex
            # use it one-ring cells
            for cid in vert.neighboring_Cids:
                valid_vids.update(self.mesh.Cells[cid].Vids)
            if vid in valid_vids:
                valid_vids.remove(vid)
            return valid_vids

        if len(set(vert.sharp_vertex_moveable_eids)) == 2:
            eids = set(vert.sharp_vertex_moveable_eids)
        elif len(set(vert.sharp_vertex_moveable_eids)) > 2:
            return valid_vids
        else: # surface bnd vertex, one-ring bnd faces
            eids = set()
            for fid in vert.neighboring_Fids:
                face = self.mesh.Faces[fid]
                if face.is_boundary:
                    eids.update(face.Eids)

        for eid in eids:
            edge = self.mesh.Edges[eid]
            valid_vids.update(edge.Vids)

        if len(valid_vids) and eids:
            valid_vids.remove(vid)

        return valid_vids


    # return
    # 2 is corner
    # 1 is edge
    # 0 is surface
    # get_vid_type_from_ref
    # def check_vertex_movement(self, vid):
    #     vert_xyz = self.mesh.Vertices[vid].xyz()
    #     type_value = self.ref_surface_projector.get_vid_type_from_ref(vert_xyz)
    #     return type_value

    # return
    # 2 is corner
    # 1 is edge
    # 0 is surface
    # def check_vertex_movement(self, vid, eid=None):
    def check_vertex_movement(self, vid, eid):
        vert = self.mesh.Vertices[vid]
        if not vert.is_boundary:
            return 0
        # if not vert.is_sharp:
        if not vert.is_sharp:
            return 0
        # some vert only has one sharp edge with it
        # allow move since accept small feature loss
        if len(vert.sharp_vertex_moveable_eids) < 2:
            return 0
        if len(vert.sharp_vertex_moveable_eids) != 2:
            return 2
        if eid is None:
            return 1
        elif eid in vert.sharp_vertex_moveable_eids:
            return 1
        else:
            return 2