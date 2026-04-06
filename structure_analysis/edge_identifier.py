import numpy as np
from copy import deepcopy

from structure_analysis.sheet_extraction import SheetExtraction
from mesh_modifier.mesh_merger import MeshMerger
from mesh_structure.mesh_common import check_common_elements, get_vertex_degree_gap
from mesh_modifier.merge_sandbox import SandboxMerger

class EdgeIdentifier(SheetExtraction, MeshMerger):
    def __init__(self, mesh, ref_surface_projector, split_sheets=True, build_flag=True):
        SheetExtraction.__init__(self, mesh, split_sheets, build_flag)
        MeshMerger.__init__(self, mesh, ref_surface_projector)
        # self.mesh.mark_all_cell_type()
        self.ranked_edges = []
        self.non_collapsible_local_edges = set()
        self.collapsible_local_edges = set()
        self.mesh.mark_local_eids()
        self.local_edges = self.mesh.type_1_local

    # def find_local_edges(self):
    #     local_eids = []
    #     for eid, e_s_map in self.edge_sheet_map.items():
    #         if len(e_s_map) > 0:
    #             continue
    #         local_eids.append(eid)
    #     return local_eids

    def get_type_1_local_edges(self):
        return self.mesh.type_1_local

    # edge that does not have any other parallel edges
    def identify_collapsible_local_edges(self):
        for eid in self.local_edges:
            if self.is_edge_collapsible(eid):
                self.non_collapsible_local_edges.add(eid)
            elif self.merge_does_not_increase_degree_gap(eid):
                self.collapsible_local_edges.add(eid)
            else:
                self.non_collapsible_local_edges.add(eid)
        # self.collapsible_local_edges = self.local_edges
        return self.non_collapsible_local_edges

    # def edgeValencePrediction(self, eid):
    #     edge = self.hybridMesh.Edges[eid]
    #     vert_0 = self.hybridMesh.Vertices[edge.Vids[0]]
    #     valence_vert_0 = len(vert_0.neighboring_Eids)
    #     vert_1 = self.hybridMesh.Vertices[edge.Vids[1]]
    #     valence_vert_1 = len(vert_1.neighboring_Eids)
    #     mergeable_eid_pairs = self.getMergeableNeighborEidPairsOfEid(eid)
    #     new_valence = valence_vert_1 + valence_vert_0 - len(mergeable_eid_pairs) - 2
    #     return new_valence

    def get_degree_after_merge(self, eid):
        edge = self.mesh.Edges[eid]
        vert_0 = self.mesh.Vertices[edge.Vids[0]]
        vert_0_nvids = set(vert_0.neighboring_Vids)
        vert_1 = self.mesh.Vertices[edge.Vids[1]]
        vert_1_nvids = set(vert_1.neighboring_Vids)
        new_nvids = vert_0_nvids.union(vert_1_nvids)
        # if not check_common_elements(edge.Vids, new_nvids):
        #     print(new_nvids)
        #     print(edge.neighboring_Cids)
        #     print(edge.neighboring_Fids)
        #     print(edge.Vids)
        #     print(edge.neighboring_Eids)
        if not check_common_elements(edge.Vids, new_nvids):
            return 0,0,0

        for vid in edge.Vids:
            new_nvids.remove(vid)

        v_0_valence = len(vert_0_nvids)
        v_1_valence = len(vert_1_nvids)
        middle_valence = len(new_nvids) - len(edge.parallels)
        merged_valence = middle_valence
        # print("---- valence ---")
        # print(v_0_valence)
        # print(v_1_valence)
        # print("----- after ----")
        # print(merged_valence)
        return v_0_valence, v_1_valence, merged_valence

    def get_valence_after_multi_connected_edge_merge(self, eids):
        new_nvids = set()
        all_edge_vids = set()
        # vid : valence
        vertex_valences = {}
        edge_valences = {}
        for eid in eids:
            edge = self.mesh.Edges[eid]
            v0v, v1v, mv = self.get_degree_after_merge(eid)
            new_nvids = new_nvids.union(edge.neighboring_Vids)
            vertex_valences[edge.Vids[0]] = v0v
            vertex_valences[edge.Vids[1]] = v1v
            #
            edge_valences[eid] = mv
            all_edge_vids.update(edge.Vids)
        # remove edge vids
        for vid in all_edge_vids:
            if vid in new_nvids:
                new_nvids.remove(vid)
        merged_valence = len(new_nvids)
        return vertex_valences, edge_valences, merged_valence

    # ToDo: consider information of normal to get better result
    # ToDo: for boundary vertices
    def get_valence_gap_after_parallel_edge_merge(self, eids):
        new_nvids = set()
        all_edge_vids = set()
        # vid : degree gap
        vertex_valences = {}
        edge_vertex_max_valence = []
        edge_valences = {}
        for eid in eids:
            edge = self.mesh.Edges[eid]
            v0v, v1v, mv = self.get_degree_after_merge(eid)
            new_nvids = new_nvids.union(edge.neighboring_Vids)
            v0 = self.mesh.Vertices[edge.Vids[0]]
            v0v_gap = get_vertex_degree_gap(v0v, v0v, v0.is_boundary)
            v1 = self.mesh.Vertices[edge.Vids[1]]
            v1v_gap = get_vertex_degree_gap(v1v, v1v, v1.is_boundary)
            vertex_valences[edge.Vids[0]] = v0v_gap
            vertex_valences[edge.Vids[1]] = v1v_gap
            edge_vertex_max_valence.append(max(v0v_gap, v1v_gap))
            #
            mid_is_bnd = v0.is_boundary or v1.is_boundary
            mv_gap = get_vertex_degree_gap(mv, max(v0v, v1v), mid_is_bnd)
            edge_valences[eid] = mv_gap
            all_edge_vids.update(edge.Vids)
        # vertex degree, middle point degree gap, max degree gap of vertices
        return vertex_valences, edge_valences, edge_vertex_max_valence

    # true : merge will not create a new valence larger than existing vertex valence
    # accept multiple edges
    def merge_does_not_increase_degree_gap(self, eids):
        if isinstance(eids, int):
            v0v, v1v, mv = self.get_degree_after_merge(eids)
            return mv <= max(v0v, v1v)
        else:
            vv, ev, vv_max = self.get_valence_gap_after_parallel_edge_merge(eids)
            sum_vv_max = sum(vv_max)
            sum_ev = sum(ev.values())
            return sum_vv_max >= sum_ev

    def get_non_quad_face_num_after_merge(self, eid):
        edge = self.mesh.Edges[eid]
        pass

    def calculate_sheet_vert_degree_gap_change(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        all_valid_parallel_edges = set(sheet.parallel_eids)
        all_valid_parallel_edges.update(sheet.augment_parallel_eids)
        v_g, e_g, e_max_v_g = self.get_valence_gap_after_parallel_edge_merge(all_valid_parallel_edges)
        average_vertex_gap = sum(e_max_v_g) / len(e_max_v_g)
        average_edge_collapse_valence_gap = sum(e_g.values()) / len(e_g)
        sheet.degree_change = average_vertex_gap - average_edge_collapse_valence_gap

    def calculate_all_sheet_vert_degree_gap_change(self):
        for i in range(len(self.sheet_objs)):
            self.calculate_sheet_vert_degree_gap_change(i)

    # type 1 local edge
    # can merge before sheet operation
    # merge those local edges can bring benefit
    # for example:
    # 1. new valence is less than the largest vertex valence of an edge
    # 2. will not produce any non quad face (todo)

    def get_local_edge_parallel_group(self, eid):
        eid_stack = list([eid])
        group_eids = set()
        while eid_stack:
            cur_eid = eid_stack.pop()
            if cur_eid in group_eids:
                continue
            group_eids.add(cur_eid)
            edge = self.mesh.Edges[eid]
            next_eids = check_common_elements(edge.parallels, self.collapsible_local_edges)
            eid_stack.extend(next_eids)
        return group_eids

    # def get_all_type_1_local_edges(self):
    #     type_1_local_edges = set()
    #     self.identify_collapsible_local_edges()
    #     visited_eids = set()
    #     for eid in self.collapsible_local_edges:
    #         if eid in visited_eids:
    #             continue
    #         group_eids = self.get_local_edge_parallel_group(eid)
    #         visited_eids.update(group_eids)
    #         if len(group_eids) == 1:
    #             group_eids = group_eids.pop()
    #         if self.merge_does_not_increase_degree_gap(group_eids):
    #             if isinstance(group_eids, int):
    #                 type_1_local_edges.add(group_eids)
    #             else:
    #                 type_1_local_edges.update(group_eids)
    #     return type_1_local_edges

    def get_type_1_local_edges(self):
        self.identify_collapsible_local_edges()
        res = set()
        for eid in self.collapsible_local_edges:
            if eid not in self.mesh.type_1_local:
                continue
            res.add(eid)
        return res

    def get_grouped_type_1_local_edges(self):
        type_1_local_edge_groups = []
        self.identify_collapsible_local_edges()
        visited_eids = set()
        for eid in self.collapsible_local_edges:
            if eid in visited_eids:
                continue
            if eid not in self.mesh.type_1_local:
                continue
            group_eids = self.get_local_edge_parallel_group(eid)
            visited_eids.update(group_eids)
            type_1_local_edge_groups.append(group_eids)
            # if self.merge_does_not_increase_degree_gap(group_eids):
            #     type_1_local_edge_groups.append(group_eids)
        return type_1_local_edge_groups

    def get_tiny_edges(self):
        average_edge_length = self.mesh.get_average_edge_length()
        tiny_eids = set()
        for eid, edge in self.mesh.Edges.items():
            if self.mesh.is_edge_all_hex_neighbor(eid):
                continue
            if edge.length <= 0.2 * average_edge_length:
                tiny_eids.add(eid)
        return tiny_eids


    # new candidate selection method
    def get_candidate_type_1_local_edges(self):
        # check degree after merge
        # change to check average degree for each corner.
        type_1_local_edge_groups = self.get_grouped_type_1_local_edges()
        # mesh scaled jacobian
        self.mesh.get_mesh_scaled_jacobian(update_flag=True)
        mesh_min_sj = self.mesh.hex_quality.min_jacobian
        mesh_max_sj = self.mesh.hex_quality.max_jacobian
        # merge edges if merge can increase scaled jacobian
        n_g = len(type_1_local_edge_groups)
        candidate_eids = set()
        for i, g in enumerate(type_1_local_edge_groups):
            print(f"cheching local edge group {i} over {n_g} ...")
            print(f"--- checking candidate edges : {g}")

            # tmp_eid_group = set()
            # tmp_eid_group.update(candidate_eids)
            # tmp_eid_group.update(g)

            sm = SandboxMerger(self.mesh)
            sm.create_sandbox_mesh(g)
            # values before
            min_sj_before = sm.sandbox_scaled_jacob.min_jacobian
            max_sj_before = sm.sandbox_scaled_jacob.max_jacobian
            non_hex_neighbor = False
            if min_sj_before == 2 or max_sj_before == -2:
                non_hex_neighbor = True
            sm.merge_mesh()
            # check accepted edges
            # a edge is accepted for merge if merge it will not create negative SJ
            accepted_edge = sm.accepted_eids
            if len(accepted_edge) == 0:
                continue
            # if exist accepted edges
            sm.track_scaled_jacobian()
            # values after
            min_sj_after = sm.merged_mesh_sj.min_jacobian
            max_sj_after = sm.merged_mesh_sj.max_jacobian
            if (min_sj_after == 2) or (max_sj_after == -2):
                continue
            # if gloabl maximum corner is decressed, skip the group
            if (max_sj_before == mesh_max_sj) and (max_sj_after < max_sj_before):
                continue
            if min_sj_after >= mesh_min_sj:
                candidate_eids.update(accepted_edge)
                print(f"--- accepted edges : {accepted_edge}")
            # if non_hex_neighbor:
            #     if min_sj_after >= mesh_min_sj:
            #         candidate_eids.update(accepted_edge)
            # else:
            #     if min_sj_after >= mesh_min_sj and max_sj_after >= max_sj_before:
            #         candidate_eids.update(accepted_edge)

        return candidate_eids

    # def get_candidate_type_1_local_edges(self):
    #     type_1_local_edge_groups = self.get_grouped_type_1_local_edges()
    #     # average_edge_length = self.mesh.get_average_edge_length()
    #     # group neighbor relation
    #     group_neighbor = {i: set() for i in range(len(type_1_local_edge_groups))}
    #     compared_gids = set()
    #     for i, g in enumerate(type_1_local_edge_groups):
    #         g_neighboring_eids = set()
    #         compared_gids.add(i)
    #         for eid in g:
    #             edge = self.mesh.Edges[eid]
    #             g_neighboring_eids.update(edge.neighboring_Eids)
    #         for j, gg in enumerate(type_1_local_edge_groups):
    #             if j in compared_gids:
    #                 continue
    #             if check_common_elements(gg, g_neighboring_eids):
    #                 group_neighbor[i].add(j)
    #                 group_neighbor[j].add(i)
    #     # selecte groups
    #     selected_group = set()
    #     un_usable_gids = set()
    #     # select smallest edges
    #     for i, g in enumerate(type_1_local_edge_groups):
    #         if len(g) == 1:
    #             # edges only neighbor with bnd tri faces
    #             all_tri = True
    #             for e in g:
    #                 edge = self.mesh.Edges[eid]
    #                 for fid in edge.neighboring_Fids:
    #                     face = self.mesh.Faces[fid]
    #                     if len(face.Eids) != 3:
    #                         all_tri = False
    #                         break
    #             if all_tri and (len(group_neighbor[i]) == 0):
    #                 selected_group.add(i)
    #             un_usable_gids.add(i)
    #
    #     # selecte parallel groups
    #     for k, v in group_neighbor.items():
    #         if k in un_usable_gids:
    #             continue
    #         candidate_gid = k
    #         largest_g = len(type_1_local_edge_groups[k])
    #         for gid in v:
    #             if gid in un_usable_gids:
    #                 continue
    #             n = len(type_1_local_edge_groups[gid])
    #             if n > largest_g:
    #                 candidate_gid = gid
    #         selected_group.add(candidate_gid)
    #         # candidate and its neighbor are not available for other group
    #         un_usable_gids.add(candidate_gid)
    #         un_usable_gids.update(group_neighbor[candidate_gid])
    #
    #     # filter out the local edges that not very small
    #     candidate_type_1_local_edges = set()
    #     for g in selected_group:
    #         candidate_type_1_local_edges.update(type_1_local_edge_groups[g])
    #     return candidate_type_1_local_edges










