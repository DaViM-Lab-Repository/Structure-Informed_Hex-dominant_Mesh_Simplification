'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-08-06 10:43:43
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-08-06 10:43:43
FilePath: mesh_analysis/local_edge_analyzer.py
'''
from pandas.core.sample import process_sampling_size

from mesh_modifier.merge_sandbox import SandboxMerger
from mesh_structure.mesh_common import augment_to_parallel_edges, check_common_elements
import numpy as np
from tqdm import tqdm
import math
# import multiprocessing
# from functools import partial
# from mesh_analysis.parallel_edge_complexity_analysis import ParallelEdgeComplexityAnalysis
# from mesh_analysis.mesh_analysis_common import get_mesh_all_vertex_cos, get_mesh_all_face_corner
from mesh_analysis.edge_validation_filer import EdgeValidationFiler
from mesh_analysis.non_hex_analysis import NonHexAnalysis
# from structure_analysis.parallel_entity_ranking import ParallelEntityRanking
# add
# from multiprocessing import freeze_support
# if __name__ == '__main__':
#     freeze_support()  # Add this line
# in all main

# input list
# [[True, rrr, max_rad_change], ...]
def rank_by_elements(lst):
    # Filter out None values and create a list of (index, sublist) tuples
    valid_items = [(i, sublist) for i, sublist in enumerate(lst) if sublist[1] is not None]

    # Sort based on sublist length and return only the indices
    # reverse=False, it's sorting from smallest to largest (ascending order)
    # reverse=True, it's sorting from largest to smallest (ascending order)
    return [i for i, _ in sorted(valid_items, key=lambda x: x[1][2], reverse=True)]


def get_duplicate_ids(id_map_dict):
    new_ids = id_map_dict.values()
    unique, counts = np.unique(list(new_ids), return_counts=True)
    new_list = unique[np.where(counts > 1)]
    new_id_dict = {i: set() for i in new_list}
    dup_ids = []
    for k, v in id_map_dict.items():
        if v == -1:
            continue
        if k == -1:
            continue
        if v in new_list:
            new_id_dict[v].add(k)
    for i in new_id_dict:
        if len(new_id_dict[i]) == 0:
            continue
        dup_ids.append(new_id_dict[i])
    return dup_ids


class LocalEdgeAnalyzer:
    def __init__(self, mesh, target_edge_len=-1):
        self.mesh = mesh
        self.non_hex_cids = self.mesh.get_non_hexa_cell_id_list()
        self.target_edge_len = target_edge_len
        # self.vmesh = SandboxMerger(self.mesh, average_mesh_volume)
        self.cur_non_hex_cids = set()
        # current non hex eids
        self.cur_eids = set()
        self.non_hex_vmesh = None
        self.local_eids = set()
        self.selected_eids = set()
        self.selected_eid_groups = []
        # isolated quad
        self.isolated_quad_fids = set()
        self.find_isolated_quad()
        # edge without quad face
        self.isolated_eids = set()
        self.find_all_local_eids()
        self.local_edge_groups = self.group_local_eids()
        self.single_eid_local_groups = set()
        self.multi_eid_local_groups = []
        self.save_single_local_eid()

    def find_all_local_eids(self):
        self.local_eids = set()
        for eid in self.mesh.Edges:
            edge = self.mesh.Edges[eid]
            only_non_hex = True
            for cid in edge.neighboring_Cids:
                if cid in self.non_hex_cids:
                    continue
                only_non_hex = False
            if not only_non_hex:
                continue
            no_quad_neighbor = True
            # edge does not neighboring quad face that connected with hex
            # isolated_edges
            neighboring_with_quad = False
            for fid in edge.neighboring_Fids:
                if self.mesh.is_quad_face(fid):
                    no_quad_neighbor = False
                    if fid in self.isolated_quad_fids:
                        continue
                    neighboring_with_quad = True
                    break
            if neighboring_with_quad:
                continue

            self.local_eids.add(eid)

            if no_quad_neighbor:
                self.isolated_eids.add(eid)

    def save_single_local_eid(self):
        self.single_eid_local_groups = set()
        self.multi_eid_local_groups = []
        for g in self.local_edge_groups:
            if len(g) == 1:
                self.single_eid_local_groups.add(list(g).pop())
            else:
                self.multi_eid_local_groups.append(g)

    def find_isolated_quad(self):
        self.isolated_quad_fids = set()
        for fid in self.mesh.Faces:
            if not self.mesh.is_quad_face(fid):
                continue
            face = self.mesh.Faces[fid]
            isolated_face = True
            for cid in face.neighboring_Cids:
                if cid not in self.non_hex_cids:
                    isolated_face = False
                    break
            if not isolated_face:
                continue
            self.isolated_quad_fids.add(fid)
    
    def group_local_eids(self):
        # grouping
        edge_groups = []
        visited_eids = set()
        for eid in self.local_eids:
            if eid in visited_eids:
                continue
            visited_eids.add(eid)
            if eid in self.isolated_eids:
                edge_groups.append({eid})
                continue
            # local edge only operate on isolated quads
            # involved cells
            augmented_eids = augment_to_parallel_edges([eid],
                                                       self.mesh,
                                                       self.local_eids,
                                                       self.mesh.Cells,
                                                       no_neighbor_edge=True)
            visited_eids.update(augmented_eids)
            edge_groups.append(augmented_eids)
        return edge_groups

    def get_selected_single_local_eid(self):
        # check single local ranking
        one_ring_eids = set()
        non_hex_cids = set()
        for i in tqdm(self.local_edge_groups, desc='Selecting single local edge part-1'):
            if len(i) != 1:
                continue
            eid = list(i)[0]
            edge = self.mesh.Edges[eid]
            for cid in edge.neighboring_Cids:
                if self.mesh.is_hexa(cid):
                    continue
                cell = self.mesh.Cells[cid]
                non_hex_cids.add(cid)
                one_ring_eids.update(cell.Eids)
        #
        nha = NonHexAnalysis(self.mesh)
        edge_score, edge_collapse_group = nha.calculate_edge_score(one_ring_eids)
        cid_and_ranked_edges = nha.rank_edges_in_given_non_hex_cells(non_hex_cids)

        self.selected_eids = set()
        res = []
        # local edge to edge one ring cells
        for i in tqdm(self.local_edge_groups, desc='Selecting single local edge part-2'):
            if len(i) != 1:
                continue
            eid = list(i)[0]
            # edge that does not have score
            # means the edge should not been collpase
            if eid not in edge_score:
                continue
            # local single edge does not consider parallel relation
            if len(edge_collapse_group[eid]) != 1:
                continue
            # other
            cids = self.mesh.Edges[eid].neighboring_Cids
            good_edge_flag = True
            min_cos = 0
            for cid in cids:
                if cid not in cid_and_ranked_edges:
                    good_edge_flag = False
                    continue
                cid_edge_score = cid_and_ranked_edges[cid]
                for r in cid_edge_score:
                    eid_1 = list(cid_edge_score[r])[0]
                    score = list(cid_edge_score[r])[1]
                    min_cos = min(min_cos, score)
                    if eid_1 != eid:
                        continue
                    # if the edge is the best candidate
                    if r == 0:
                        break
                    # score less than 0.1 means
                    # the degrees change less than 5 degrees
                    rad_1 = np.arccos(1 - min_cos)
                    rad_2 = np.arccos(1 - score)
                    rad_change = rad_1 - rad_2
                    if rad_change > 0.1:
                        good_edge_flag = False
                        break
                if not good_edge_flag:
                    break
            if good_edge_flag:
                # select_eids.add(eid)
                res.append([True, i, edge_score[eid]])
        self.check_selected_local_eid_res(res)
        return self.selected_eids

    # multiple edges
    def get_selected_local_eids_new(self, angle_threshold=30):
        evf = EdgeValidationFiler(self.mesh, target_edge_len=self.target_edge_len, angle_threshold=angle_threshold)

        angle_threshold_rad = math.radians(angle_threshold)

        res = []
        #
        for i in tqdm(self.local_edge_groups, desc='Selecting local edges'):
            if len(i) ==  1:
                continue

            # max_cos should as low as possible
            rrr, max_cos = evf.check_edges(i)

            # box_sc [-inf, x]
            # max_cos the larger the better
            if (len(rrr) > 0) and (max_cos != -100):
                box_sc = evf.get_vmesh_score()
                new_sc = max_cos + box_sc
                if new_sc < 0:
                    continue
                res.append([True, rrr, new_sc])

        self.check_selected_local_eid_res(res)
        return self.selected_eid_groups

    def check_selected_local_eid_res(self, res):
        self.selected_eid_groups = []
        ranks = rank_by_elements(res)
        impact_cids = set()
        impact_eids = set()
        for r in ranks:
            edge_res = res[r]
            if not edge_res[0]:
                continue
            aug_eids = edge_res[1]
            impacting_other_cids = set()
            impacting_other_eids = set()
            for aeid in aug_eids:
                edge = self.mesh.Edges[aeid]
                impacting_other_cids.update(edge.neighboring_Cids)
                impacting_other_eids.update(edge.neighboring_Eids)
                if check_common_elements(impacting_other_cids, impact_cids):
                    impacting_other_cids = set()
                    break
                if check_common_elements(impacting_other_eids, impact_eids):
                    impacting_other_eids = set()
                    break
            if (not impacting_other_cids) or (not impacting_other_eids):
                continue

            impact_cids.update(impacting_other_cids)
            impact_eids.update(impacting_other_eids)

            self.selected_eids.update(aug_eids)
            self.selected_eid_groups.append(aug_eids)


# def create_and_process(shared_obj, non_hex_cids, local_eids, isolated_eids,
#                        isolated_quad_fids, target_edge_len, value):
#     obj = LocalEdgeAnalyzerWorker(shared_obj, non_hex_cids, local_eids,
#                                   isolated_eids, isolated_quad_fids, target_edge_len)
#     return obj.test_local_edges(value)
#
#
# class LocalEdgeAnalyzerWorker:
#     def __init__(self, mesh, non_hex_cids, local_eids, isolated_eids,
#                  isolated_quad_fids, target_edge_len, angle_threshold=30):
#         self.mesh = mesh
#         # self.non_hex_cids = self.mesh.get_non_hexa_cell_id_list()
#         self.non_hex_cids = non_hex_cids
#         self.vmesh_sandbox = SandboxMerger(self.mesh, target_edge_len=target_edge_len)
#         self.cur_non_hex_cids = set()
#         # current non hex eids
#         self.cur_eids = set()
#         self.non_hex_vmesh = None
#         self.local_eids = set(local_eids)
#         self.mapped_local_eids = set()
#         self.isolated_eids = isolated_eids
#         self.isolated_quad_fids = isolated_quad_fids
#         self.visited_eids = set()
#         # angle_threhold
#         self.angle_threshold = angle_threshold
#         self.angle_threshold_cos = np.cos(angle_threshold)
#
#     def create_one_ring_vmesh(self, cids):
#         self.cur_non_hex_cids = cids
#         self.non_hex_vmesh = self.vmesh_sandbox.create_sandbox_mesh_cells(cids)
#         return self.non_hex_vmesh
#
#     def create_single_non_hex_mesh(self, cid):
#         new_mesh = self.vmesh_sandbox.create_sandbox_mesh_cells([cid])
#         return new_mesh
#
#     # eids are the edges that in the parallel local edge group
#     def test_local_edges(self, eids):
#         cids = set()
#
#         for eid in eids:
#             edge = self.mesh.Edges[eid]
#             for vid in edge.Vids:
#                 vert = self.mesh.Vertices[vid]
#                 cids.update(vert.neighboring_Cids)
#
#         mesh = self.create_one_ring_vmesh(cids)
#         aug_eids, case_type = self.test_eids_for_cids(cids, eids, create_vmesh=False)
#         if len(aug_eids) > 0:
#             return [True, aug_eids, case_type]
#         return [False, None, 0]
#
#     def get_edge_group_before(self, merge_eids):
#         # edge group sandbox
#         pa = ParallelEdgeComplexityAnalysis(self.vmesh_sandbox.sandbox_mesh,
#                                             target_edge_len=self.vmesh_sandbox.target_edge_len)
#         pa.set_hot_edges(hot_edges=merge_eids)
#         # edge scope
#         sc = set()
#         for eid in merge_eids:
#             edge = self.vmesh_sandbox.sandbox_mesh.Edges[eid]
#             for e_1 in edge.neighboring_Eids:
#                 edge_1 = self.vmesh_sandbox.sandbox_mesh.Edges[e_1]
#                 # if edge_1.is_boundary:
#                 #     continue
#                 sc.add(e_1)
#         pa.set_edge_scope(sc)
#         edge_groups_before = pa.get_all_edge_groups()
#         return edge_groups_before
#
#     def get_edge_group_after(self, merge_eids):
#         # output mesh
#         pa = ParallelEdgeComplexityAnalysis(self.vmesh_sandbox.output_mesh,
#                                             self.vmesh_sandbox.target_edge_len)
#         pa.set_hot_edges(hot_edges=set())
#         sc = set()
#         for aug_eid in merge_eids:
#             edge_1 = self.vmesh_sandbox.sandbox_mesh.Edges[aug_eid]
#             for vid in edge_1.Vids:
#                 if vid not in self.vmesh_sandbox.mesh_merger.vert_id_map:
#                     continue
#                 new_v = self.vmesh_sandbox.mesh_merger.vert_id_map[vid]
#                 if vid < 0:
#                     continue
#                 new_v = self.vmesh_sandbox.output_mesh.Vertices[new_v]
#                 for out_eid in new_v.neighboring_Eids:
#                     # if self.vmesh_sandbox.output_mesh.Edges[out_eid].is_boundary:
#                     #     continue
#                     sc.add(out_eid)
#         pa.set_edge_scope(sc)
#         edge_groups_after = pa.get_all_edge_groups()
#         return edge_groups_after
#
#     def topology_consistency_energy_parallel(self):
#         # merge_eids = self.vmesh_sandbox.mesh_merger.merge_edge_ids
#         #
#         # edge_groups_before = self.get_edge_group_before(merge_eids)
#         # edge_groups_after = self.get_edge_group_after(merge_eids)
#         #
#         # if len(edge_groups_after) > len(edge_groups_before):
#         #     return 1, self.angle_threshold_cos
#
#         # max cos
#         res_flag, max_cos = self.topology_consistency_energy_vert_cos(sum_cos_flag=True)
#         # max_cos = res_flag + max_cos
#         if res_flag != 0:
#             return 1, max_cos
#
#         return 0, max_cos
#
#     # return score, case_type
#     # score == 0 is accepted
#     def topology_consistency_energy_vert_cos(self, sum_cos_flag=False):
#         # max cos
#         max_cos_change = 0
#         change_sum = 0
#
#         # orth checking
#         in_mesh = self.vmesh_sandbox.sandbox_mesh
#         all_cos_res = get_mesh_all_face_corner(in_mesh)
#
#         out_mesh = self.vmesh_sandbox.output_mesh
#         all_cos_res_1 = get_mesh_all_face_corner(out_mesh)
#
#         mesh_merger = self.vmesh_sandbox.mesh_merger
#
#         # verify cross before and after
#         res_flag = 0
#         for vid in mesh_merger.vert_id_map:
#             # before
#             vid_cos = all_cos_res[vid]
#             new_v = mesh_merger.vert_id_map[vid]
#             if new_v < 0:
#                 continue
#             new_v_cos = all_cos_res_1[new_v]
#
#             max_new_vid_cos = max(np.abs(new_v_cos))
#             cos_change = max_new_vid_cos - max(np.abs(vid_cos))
#             max_cos_change = max(max_cos_change, cos_change)
#
#             if cos_change >= self.angle_threshold_cos:
#                 if sum_cos_flag:
#                     res_flag += 1
#                     change_sum += cos_change
#                 else:
#                     res_flag = 1
#                     break
#         if sum_cos_flag:
#             return res_flag, change_sum
#         else:
#             return res_flag, max_cos_change
#
#     def test_eids_for_cids(self, cids, eids, create_vmesh=True):
#         if create_vmesh:
#             mesh = self.create_one_ring_vmesh(cids)
#
#         for eid in eids:
#             edge = self.mesh.Edges[eid]
#             edge_non_hex = set(edge.neighboring_Cids).intersection(self.non_hex_cids)
#             # analysis edges that only neighboring non-hex
#             if set(edge_non_hex) != set(edge.neighboring_Cids):
#                 return [], 0
#
#         aug_eids = self.augment_edges(eids, self.vmesh_sandbox.sandbox_mesh,
#                                       skip_edges=True, map_eid=True)
#
#         if len(aug_eids) == 0:
#             print("still contain edges that connecting hex in vmesh, need checking it.")
#             return [], 0
#
#         self.vmesh_sandbox.merge_eids = aug_eids
#         output_mesh = self.vmesh_sandbox.merge_mesh(map_eid=False, collapsed_to_middle=True)
#
#         if output_mesh is None:
#             return [], 0
#
#         accept_flag, case_flag = self.accept_edge_after_merge()
#
#         if accept_flag:
#             # remap eids
#             remaped_eids = set()
#             for aug_e in aug_eids:
#                 for i in self.vmesh_sandbox.eid_map:
#                     if aug_e == self.vmesh_sandbox.eid_map[i]:
#                         remaped_eids.add(i)
#             return remaped_eids, case_flag
#
#         return [], 0
#
#     def augment_in_isolated_faces(self, eid):
#         edge = self.mesh.Edges[eid]
#         aug_eids = set()
#         for fid in edge.neighboring_Fids:
#             if fid not in self.isolated_quad_fids:
#                 continue
#             face = self.mesh.Faces[fid]
#             valid_parallel_eids = check_common_elements(face.Eids, edge.parallels)
#             aug_eids.update(valid_parallel_eids)
#         return aug_eids
#
#     # return [] if augmented edges connected with a hex
#     def augment_edges(self, eids, mesh, skip_edges=False, map_eid=False):
#         mapped_eids = set()
#         # mesh = self.vmesh_sandbox.sandbox_mesh
#         if map_eid:
#             for eid in eids:
#                 new_eid = self.vmesh_sandbox.eid_map[eid]
#                 mapped_eids.add(new_eid)
#             # map local edges
#             self.mapped_local_eids = set()
#             for eid in self.local_eids:
#                 if eid not in self.vmesh_sandbox.eid_map:
#                     continue
#                 mapped_eid = self.vmesh_sandbox.eid_map[eid]
#                 self.mapped_local_eids.add(mapped_eid)
#         else:
#             mapped_eids.update(eids)
#             self.mapped_local_eids = self.local_eids
#
#         augmented_eids = augment_to_parallel_edges(mapped_eids,
#                                                    mesh,
#                                                    mesh.Edges,
#                                                    mesh.Cells,
#                                                    no_neighbor_edge=True)
#         augmented_eids = set(augmented_eids).intersection(self.mapped_local_eids)
#         # augmented_eids = augmented_eids.intersection(mapped_eids)
#
#         if skip_edges:
#             # if augmented edge connected to a hex, skip the eids
#             hex_cell_list = mesh.get_hexa_cell_id_list()
#             for eid in augmented_eids:
#                 edge = mesh.Edges[eid]
#                 if set(edge.neighboring_Cids).intersection(hex_cell_list):
#                     return []
#         return augmented_eids
#
#     def accept_edge_after_merge(self):
#         new_non_hex = self.vmesh_sandbox.get_new_non_hex()
#         if len(new_non_hex) > 0:
#             return False, 0
#
#         face_keep_close = self.vmesh_sandbox.are_all_face_closed()
#         # set() new create loop
#         face_loop = self.vmesh_sandbox.track_face_loop()
#         # set() new create traversal edge
#         traversal_edge = self.vmesh_sandbox.track_traversal_edges()
#         if (len(traversal_edge) > 0
#                 or len(face_loop) > 0
#                 or not face_keep_close):
#             return False, 0
#
#         self.vmesh_sandbox.track_scaled_jacobian()
#         if self.vmesh_sandbox.merged_mesh_sj.min_jacobian < 0:
#             return False, 0
#
#         if len(self.vmesh_sandbox.merge_eids) == 1:
#             score, max_cos = self.topology_consistency_energy_vert_cos()
#         else:
#             score, max_cos = self.topology_consistency_energy_parallel()
#
#         if score != 0:
#             return False, 0
#
#         return True, max_cos

