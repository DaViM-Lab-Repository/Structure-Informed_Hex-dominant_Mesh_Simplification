'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-17 11:30:06
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-17 11:30:06
FilePath: mesh_analysis/edge_validation_filer.py
'''
import numpy as np
from mesh_modifier.merge_sandbox import SandboxMerger
from mesh_analysis.parallel_edge_complexity_analysis import ParallelEdgeComplexityAnalysis
from mesh_analysis.mesh_analysis_common import get_mesh_all_vertex_cos, get_mesh_all_face_corner
from mesh_structure.mesh_common import check_common_elements, augment_to_parallel_edges
import math
from mesh_modifier.modifier_common import vmesh_worker, get_sandbox_score
from mesh_analysis.mesh_face_orientation import MeshFaceOrientation

def get_vert_one_ring_cids(mesh, vids):
    cids = set()
    for vid in vids:
        vert = mesh.Vertices[vid]
        cids.update(vert.neighboring_Cids)
    return cids


def get_vert_one_ring_eids(mesh, vids):
    one_ring_eids = set()
    cids = get_vert_one_ring_cids(mesh, vids)
    for cid in cids:
        cell = mesh.Cells[cid]
        one_ring_eids.update(cell.Eids)
    return one_ring_eids


def get_edge_one_ring_cids(mesh, eids):
    cids = set()
    for eid in eids:
        edge = mesh.Edges[eid]
        for vid in edge.Vids:
            vert = mesh.Vertices[vid]
            cids.update(vert.neighboring_Cids)
    return cids


def get_edge_one_ring_edges(mesh, eids):
    one_ring_eids = set()
    cids = get_edge_one_ring_cids(mesh, eids)
    for cid in cids:
        cell = mesh.Cells[cid]
        one_ring_eids.update(cell.Eids)
    return one_ring_eids


def get_edge_two_ring_edges(mesh, eids):
    one_ring_eids = get_edge_one_ring_edges(mesh, eids)
    two_ring_eids = get_edge_one_ring_edges(mesh, one_ring_eids)
    return two_ring_eids


# give a set of edge
# check whether we can accept the input edge or not
class EdgeValidationFiler:
    def __init__(self, mesh, target_edge_len, angle_threshold=30):
        self.mesh = mesh
        # edges that may collapse
        self.collapse_eids = None
        self.edge_validator = EdgeValidationFilerSandbox(mesh, target_edge_len, angle_threshold)
        self.edge_collapse_groups = dict()
        self.edge_collapse_rad_change = dict()
        self.accepted_edges = set()

    def set_collapse_eids(self, collapse_eids):
        self.collapse_eids = collapse_eids

    # the output should as low as possible
    # but invalid value is -100
    def check_edges(self, collapse_eids):
        self.set_collapse_eids(collapse_eids)
        self.accepted_edges = set()
        self.edge_collapse_groups = dict()
        self.edge_collapse_rad_change = dict()
        # res_flag
        res_flag = False
        overall_min_cos = 100
        for eid in self.collapse_eids:
            # edge one ring eids
            one_ring_eids = get_edge_one_ring_edges(self.mesh, [eid])
            collapse_group = {eid}
            # only consider the select parallel edge is not enough for checking the edge
            # in_scop_collapse_eids = check_common_elements(one_ring_eids, self.collapse_eids)
            edge = self.mesh.Edges[eid]

            in_scop_collapse_eids = check_common_elements(one_ring_eids, edge.parallels)
            collapse_group.update(in_scop_collapse_eids)

            res, max_rad_change = self.edge_validator.check_collapse_eids(collapse_group, checking_eids=[eid])
            if res:
                overall_min_cos = min(overall_min_cos, max_rad_change)
                self.accepted_edges.add(eid)
                self.edge_collapse_groups[eid] = collapse_group
                self.edge_collapse_rad_change[eid] = max_rad_change
                res_flag = True
            if not res_flag:
                overall_min_cos = -100
        return self.accepted_edges, overall_min_cos

    # range []
    def get_vmesh_score(self):
        vmesh = SandboxMerger(self.mesh)
        # sheet element info
        eids = self.collapse_eids
        non_hex_cids = set()
        for eid in eids:
            edge = self.mesh.Edges[eid]
            for cc in edge.neighboring_Cids:
                if self.mesh.is_hexa(cc):
                    continue
                non_hex_cids.add(cc)
        box_info = vmesh_worker(vmesh, eids, non_hex_cids, "groups")

        return get_sandbox_score(box_info)

class EdgeValidationFilerSandbox:
    def __init__(self, mesh, target_edge_len, angle_threshold=30):
        self.mesh = mesh
        # angle_threhold
        self.angle_threshold = angle_threshold
        # self.angle_threshold = 90
        self.angle_threshold_cos = np.cos(self.angle_threshold)
        self.angle_threshold_rad = math.radians(self.angle_threshold)
        # edges that are collapse
        self.collapse_eids = []
        self.checking_eids = []
        #
        self.cur_cids = []
        self.vmesh_sandbox = SandboxMerger(self.mesh, target_edge_len=target_edge_len)
        self.vmesh = None

    # the value is the larger the better
    def check_collapse_eids(self, eids, checking_eids=None):
        if checking_eids is None:
            self.checking_eids = set(eids)
        else:
            self.checking_eids = set(checking_eids)
        cids = get_edge_one_ring_cids(self.mesh, eids)

        return self.test_eids_for_cids(cids, self.checking_eids)

    def create_one_ring_vmesh(self, cids):
        self.cur_cids = cids
        self.vmesh = self.vmesh_sandbox.create_sandbox_mesh_cells(cids)
        return self.vmesh

    # output is
    # compare with the angle_threshold_rad
    # if the value become larger
    # collapse operation improved the corner angle
    # if value become smaller
    # it making the corner angle worser
    def test_eids_for_cids(self, cids, eids, create_vmesh=True):
        if create_vmesh:
            mesh = self.create_one_ring_vmesh(cids)

        mapped_eid = set()
        for eid in eids:
            new_e = self.vmesh_sandbox.eid_map[eid]
            mapped_eid.add(new_e)

        one_ring_eids = get_edge_one_ring_edges(self.vmesh, mapped_eid)
        one_ring_cids = get_edge_one_ring_cids(self.vmesh, mapped_eid)

        # an ideal configuration in sandbox may obtain after extend parallel relations
        collapse_eids = augment_to_parallel_edges(mapped_eid, self.vmesh,
                                                  one_ring_eids, one_ring_cids,
                                                  no_neighbor_edge=True)

        self.vmesh_sandbox.merge_eids = collapse_eids
        output_mesh = self.vmesh_sandbox.merge_mesh(map_eid=False, collapsed_to_middle=True)

        # collapse is not accepted
        if output_mesh is None:
            return False, self.angle_threshold_rad

        # check whether we can accept it or not
        accept_flag, max_cos_change = self.accept_edge_after_merge()

        return accept_flag, max_cos_change

    def map_checking_eids_to_vmesh_eids(self):
        vmesh_eids = set()
        for eid in self.checking_eids:
            vmesh_eid = self.vmesh_sandbox.eid_map[eid]
            vmesh_eids.add(vmesh_eid)
        return vmesh_eids

    def map_checking_eid_to_vmesh_in_and_out_vids(self, group_by_edge=False):
        in_vmesh_vids = set()
        out_vmesh_vids = set()
        # group by
        group_by_edge_in_vids = []
        group_by_edge_out_vids = []

        vmesh_eids = self.map_checking_eids_to_vmesh_eids()
        for vmesh_eid in vmesh_eids:
            edge = self.vmesh_sandbox.sandbox_mesh.Edges[vmesh_eid]
            in_vmesh_vids.update(edge.Vids)
            # for group by
            tmp_vids = set(edge.Vids)
            group_by_edge_in_vids.append(tmp_vids)

            tmp_vids = set()
            for vid in edge.Vids:
                out_vid = self.vmesh_sandbox.mesh_merger.vert_id_map[vid]
                if out_vid < 0:
                    continue
                out_vmesh_vids.add(out_vid)
                tmp_vids.add(out_vid)
            group_by_edge_out_vids.append(tmp_vids)
        if group_by_edge:
            return group_by_edge_in_vids, group_by_edge_out_vids
        return in_vmesh_vids, out_vmesh_vids

    # -1 is invalid score
    def accept_edge_after_merge(self):
        # can create new non hex
        # new_non_hex = self.vmesh.get_new_non_hex()
        # if len(new_non_hex) > 0:
        #     return False, 0

        face_keep_close = self.vmesh_sandbox.are_all_face_closed()
        # set() new create loop
        face_loop = self.vmesh_sandbox.track_face_loop()
        # set() new create traversal edge
        traversal_edge = self.vmesh_sandbox.track_traversal_edges()
        if (len(traversal_edge) > 0
                or len(face_loop) > 0
                or not face_keep_close):
            return False, -1

        # avoid to create new non hex
        new_non_hex = self.vmesh_sandbox.get_new_non_hex()
        real_new_non_hex = set()

        mapped_eid = set()
        for eid in self.checking_eids:
            new_e = self.vmesh_sandbox.eid_map[eid]
            mapped_eid.add(new_e)

        for cid in new_non_hex:
            cell = self.vmesh_sandbox.input_mesh.Cells[cid]
            if check_common_elements(cell.Eids, mapped_eid):
                real_new_non_hex.add(cid)
        if len(real_new_non_hex) != 0:
            return False, -1

        # if self.vmesh_sandbox.make_negative_scaled_jacobian():
        #     return False, -1

        # _, out_vids = self.map_checking_eid_to_vmesh_in_and_out_vids()
        # for out_vid in out_vids:
        #     res = self.vmesh_sandbox.merged_mesh_sj.get_vid_scaled_jacobin(out_vid)
        #     if len(res) == 0:
        #         continue
        #     if min(res) < 0:
        #         return False, -1

        res_flag, max_cos = self.topology_consistency_energy()

        if res_flag != 0:
            return False, -1

        # value the lower the better
        # negative value means the new corner closer to 90 than input
        return True, max_cos

    # return is res_flag, score
    # score is the small the better
    # if res_flag != 0
    # means not accept it
    def topology_consistency_energy(self):
        # mapped edge ids
        checking_eids = self.map_checking_eids_to_vmesh_eids()
        edge_groups_before = self.get_edge_group_before(checking_eids)
        edge_groups_after = self.get_edge_group_after()

        # if len(edge_groups_after) > len(edge_groups_before):
        #     return 1, self.angle_threshold_rad

        # max cos
        # the max_cos is the radiu change
        # if value is negative the new corner is more closer to 90
        # so, it means the lower the better
        res_flag, max_cos = self.topology_consistency_energy_vert_cos()

        # vert valence change
        degree_flag = self.topology_consistency_energy_vert_degree()

        if degree_flag:
            res_flag = 0

        # return edge score
        if res_flag != 0:
            return 1, max_cos

        return 0, max_cos

    def get_edge_group_before(self, merge_eids):
        # edge group sandbox
        pa = ParallelEdgeComplexityAnalysis(self.vmesh_sandbox.sandbox_mesh,
                                            ref_surface_projector=None,
                                            target_edge_len=self.vmesh_sandbox.target_edge_len)
        pa.set_hot_edges(hot_edges=merge_eids)

        # since we are using two ring for merging
        in_vid, _ = self.map_checking_eid_to_vmesh_in_and_out_vids()
        # when verify
        # only use checking edge's one ring neighbor for accurate result
        one_ring_eids = get_vert_one_ring_eids(self.vmesh_sandbox.sandbox_mesh, in_vid)

        pa.set_edge_scope(one_ring_eids)
        edge_groups_before = pa.get_all_edge_groups()
        return edge_groups_before

    def get_edge_group_after(self):
        # output mesh
        pa = ParallelEdgeComplexityAnalysis(self.vmesh_sandbox.output_mesh,
                                            ref_surface_projector=None,
                                            target_edge_len=self.vmesh_sandbox.target_edge_len)
        pa.set_hot_edges(hot_edges=set())
        # since we are using two ring for merging
        _, out_vids = self.map_checking_eid_to_vmesh_in_and_out_vids()
        # when verify
        # only use checking edge's one ring neighbor for accurate result
        one_ring_eids = get_vert_one_ring_eids(self.vmesh_sandbox.output_mesh, out_vids)

        pa.set_edge_scope(one_ring_eids)
        edge_groups_after = pa.get_all_edge_groups()
        return edge_groups_after

    # return res_flag, score
    # res_flag should be 0
    # face angle should move closer to 90 degree
    # if face angle become worser than 30 degree
    # not accept it
    # return is 1 - cos() of faces
    def topology_consistency_energy_vert_cos(self):
        # max cos
        max_rad_change = -1
        # for min(1 - cos)
        max_cos = 2
        # for max(1 - cos)
        # max_cos = 0
        change_sum = 0
        face_count = 0

        # orth checking
        in_mesh = self.vmesh_sandbox.sandbox_mesh
        all_cos_res = get_mesh_all_face_corner(in_mesh)

        out_mesh = self.vmesh_sandbox.output_mesh
        all_cos_res_1 = get_mesh_all_face_corner(out_mesh)

        mesh_merger = self.vmesh_sandbox.mesh_merger

        in_vids, _ = self.map_checking_eid_to_vmesh_in_and_out_vids()

        # verify cross before and after
        res_flag = -1
        for vid in in_vids:
            vert = in_mesh.Vertices[vid]

            new_v = mesh_merger.vert_id_map[vid]
            if new_v < 0:
                continue
            # watch dog
            if res_flag < 0:
                res_flag = 0

            # checking faces
            for fid in vert.neighboring_Fids:
                face = in_mesh.Faces[fid]
                if vert.is_boundary and (not face.is_boundary):
                    continue
                new_f = mesh_merger.face_id_map[fid]
                if new_f < 0:
                    continue

                face_count += 1

                # input
                vid_cos = all_cos_res[fid][vid]
                rad_0 = np.arccos(vid_cos)
                # output
                vid_cos_1 = all_cos_res_1[new_f][new_v]
                rad_1 = np.arccos(vid_cos_1)

                rad_change = abs(rad_1 - math.radians(90)) - abs(rad_0 - math.radians(90))

                change_sum += rad_change

                max_rad_change = max(rad_change, max_rad_change)
                out_cos = 1 - vid_cos_1
                # use min reversed cos to represent edges, ranked by the worst face corner
                max_cos = min(max_cos, out_cos)
                # we can also use the max value, ranked by the best face corner
                # max_cos = max(max_cos, out_cos)

                if rad_change > self.angle_threshold_rad:
                    res_flag += 1

        # if face_count == 0:
        #     ave_rad_change = 0
        # else:
        #     ave_rad_change = change_sum / face_count
        # if ave_rad_change > self.angle_threshold_rad:
        #     res_flag += 1

        return res_flag, max_cos


    def topology_consistency_energy_vert_degree(self):
        in_mesh = self.vmesh_sandbox.sandbox_mesh

        # mfo = MeshFaceOrientation(in_mesh, make_mesh_copy=False)
        # mfo.detect_sharp_vertex(force_update=True)

        out_mesh = self.vmesh_sandbox.output_mesh
        mfo_out = MeshFaceOrientation(out_mesh, make_mesh_copy=False)
        mfo_out.detect_sharp_vertex(force_update=True)

        mesh_merger = self.vmesh_sandbox.mesh_merger

        in_vids, out_vids = self.map_checking_eid_to_vmesh_in_and_out_vids(group_by_edge=False)

        for vid in out_vids:
            vert = out_mesh.Vertices[vid]
            # interior always prefer 6 edges with a vert
            if not vert.is_boundary:
                if len(vert.neighboring_Eids) != 6:
                    return False
                continue
            # bnd
            feature_edge_number = 0
            for eid in vert.neighboring_Eids:
                edge = out_mesh.Edges[eid]
                if edge.is_sharp:
                    feature_edge_number += 1

            if (feature_edge_number != 2) and (feature_edge_number != 0):
                return False
        return True




