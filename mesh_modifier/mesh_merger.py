import operator
from copy import deepcopy
import numpy as np

from mesh_structure.multi_level_hybrid_mesh import MultiLevelHybridMesh
from mesh_modifier.modifier_common import ModifierCommon
from mesh_structure.mesh_common import (reduce_id_groups, add_face_cell_orientation,
                                        find_duplicate_elements, is_face_close)
from mesh_structure.mesh_input_cleaner import clean_duplicate_and_remap, element_usage_clean_remap
# from mesh_modifier.merge_sandbox import SandboxMerger

class MeshMerger(ModifierCommon):
    def __init__(self, mesh, ref_surface_projector, target_edge_len=-1):
        # fixme : assume mesh is basic mesh
        ModifierCommon.__init__(self, mesh, ref_surface_projector, target_edge_len=target_edge_len)
        # EdgeIdentifier.__init__(self, mesh)
        # self.iter_num = 0
        # new_level = self.mesh.mesh_level + 1
        self.merge_edge_ids = []
        self.merge_vert_groups = []
        self.vertex_movement_flag = {}

        self.vertex_adj_map = {}
        # map old id to new id
        self.vert_id_map = {}
        self.edge_id_map = {}
        self.face_id_map = {}
        self.cell_id_map = {}
        # new vertex informations
        self.merge_vert_xyz = []
        # vid : "mid" : -1, "anchor" : -1
        self.merge_vert_map = {}
        # self.anchor_vid_map = {}
        self.new_mesh = None
        # merge success flag
        self.merge_success_flag = False
        # after check scaled jacobian
        # update this set()
        self.accepted_edge_ids = set()
        self.accepted_vert_groups = []

        # force to merge to middle
        self.force_to_middle = False

    # -----------------------------
    #
    # new mesh merge
    # merge edges
    # reindex elements
    # create new meshes
    #
    # -----------------------------
    # all edge ids in the input list will merge based on reduced groups
    def set_merge_edge_ids(self, edge_ids):
        self.merge_edge_ids = edge_ids

    def merge(self, force_to_middle=True):
        self.force_to_middle = force_to_middle
        '''merge all edge ids'''
        print(f"merging {len(self.merge_edge_ids)} edges ...")
        # merge_eids = self.check_merge_edges_in_sandbox(self.merge_edge_ids)
        if len(self.merge_edge_ids) == 0:
            print("no merging edges ... done")
            return self.mesh
        self.accepted_edge_ids = set()
        self.mesh_hex_scaled_jacobian()
        self.mesh_min_sj = deepcopy(self.min_jacobian)
        new_vert, middle_vid_map = self.merge_edges_to_middle_or_anchor(self.merge_edge_ids)

        print("merging edges ... calculating mapping")
        if not self.accepted_edge_ids:
            print("no edge is accepted for merging ... done")
            self.vert_id_map = {i:i for i in self.mesh.Vertices}
            self.edge_id_map = {i: i for i in self.mesh.Edges}
            self.face_id_map = {i: i for i in self.mesh.Faces}
            self.cell_id_map = {i: i for i in self.mesh.Cells}
            return self.mesh
        return self.merge_mesh(new_vert, middle_vid_map)

    def group_vertices(self, merge_vert_list):
        self.vertex_adj_map = {}
        for vids in merge_vert_list:
            for vid in vids:
                if vid not in self.vertex_adj_map:
                    self.vertex_adj_map[vid] = set()
                self.vertex_adj_map[vid].update(vids)
        vert_adj_list = [list(vv) for vv in self.vertex_adj_map.values()]
        vid_merge_groups = reduce_id_groups(vert_adj_list)
        return vid_merge_groups

    def set_merge_vert_list(self, merge_vert_list):
        self.reinit_merge_attrs()
        self.mesh.cell_f_ori_sym = False
        self.update_all_face_orientations()
        self.merge_vert_groups = self.group_vertices(merge_vert_list)

    def merge_vert(self):
        '''merge all vids ids'''
        print(f"merging {len(self.merge_vert_groups)} vertex groups ...")
        # merge_eids = self.check_merge_edges_in_sandbox(self.merge_edge_ids)
        if len(self.merge_vert_groups) == 0:
            print("no merging vert groups ... done")
            return self.mesh
        self.accepted_vert_groups = []
        self.mesh_hex_scaled_jacobian()
        self.mesh_min_sj = deepcopy(self.min_jacobian)
        print("merging vert ... calculating mapping")
        # updated in func
        for merge_vids in self.merge_vert_groups:
            res = self.merge_vert_to_middle(merge_vids)
            if res:
                self.accepted_vert_groups.append(merge_vids)
        #
        if not self.accepted_vert_groups:
            print("no edge is accepted for merging ... done")
            self.vert_id_map = {i:i for i in self.mesh.Vertices}
            self.edge_id_map = {i: i for i in self.mesh.Edges}
            self.face_id_map = {i: i for i in self.mesh.Faces}
            self.cell_id_map = {i: i for i in self.mesh.Cells}
            self.merge_success_flag = False
            return self.mesh

        return self.merge_mesh(self.merge_vert_xyz, self.merge_vert_map)

    def merge_mesh(self, new_vert, middle_vid_map):
        print("converting a merged data to mesh structure ...")

        # vertex
        vertices, vert_id_map = self.vertex_reindex(new_vert, middle_vid_map)
        self.vert_id_map = vert_id_map

        # # edge
        # edges, edge_id_map = self.edge_reindex(vert_id_map)
        # self.edge_id_map = edge_id_map
        # face
        faces, face_id_map = self.face_reindex(vert_id_map)
        self.face_id_map = face_id_map

        # cell
        cells, self.cell_id_map = self.cell_reindex(face_id_map)

        # usage remapping
        # must be the following order
        # 1. face usage
        faces, cells, self.face_id_map = element_usage_clean_remap(faces, cells, face_id_map)

        # 2. vertex usage
        vertices, faces, self.vert_id_map = element_usage_clean_remap(vertices, faces, vert_id_map)

        # update vertex index in edge list
        edges, self.edge_id_map = self.edge_reindex(self.vert_id_map)
        # self.edge_id_map = edge_id_map

        # face edge
        face_edges = self.create_new_face_eid_list(self.face_id_map, self.edge_id_map)

        for fid, face_eids in enumerate(face_edges):
            face_vids = faces[fid]
            edge_vids = {}
            for eid in face_eids:
                edge_vids[eid] = edges[eid]
            if is_face_close(face_vids, edge_vids):
                continue
            print(f"face {fid} not closed in new mesh ...")
            self.new_mesh = None
            self.merge_success_flag = False
            return self.mesh
            # return None

        # 3. edge usage
        # edges, face_edges, self.edge_id_map = element_usage_clean_remap(edges, face_edges, self.edge_id_map)

        # keep it since not yet update connectivity
        new_mesh = self.create_new_mesh(vertex=vertices,
                                        edges=edges, face_edges=face_edges,
                                        face=faces, cell=cells)
        self.new_mesh = new_mesh
        print("does edge include any non closed faces mesh mesh mesh ?? ----")
        print(self.mesh.check_face_closeness())
        print("does edge include any non closed faces ?? ----")
        print(self.new_mesh.check_face_closeness())
        print("converting a merged data to mesh structure ... done")
        self.merge_success_flag = True
        return new_mesh

    def check_edge_bnd_change(self, edge_ids):
        res = set()
        for e in edge_ids:
            if self.is_edge_collapsible(e):
                res.add(e)
            else:
                print(f"edge {e} is rejected due to not collapsible ...")
        return res

    def merge_edges_to_middle_or_anchor(self, edge_ids):
        feature_preserved_eids = self.check_edge_bnd_change(edge_ids)
        self.set_vertex_map_attrs(feature_preserved_eids)
        vert_adj_list = [list(vv) for vv in self.vertex_adj_map.values()]
        vid_merge_groups = reduce_id_groups(vert_adj_list)
        #
        xyz_list, middle_vid_map = self.merge_edge_groups(vid_merge_groups, feature_preserved_eids)
        return xyz_list, middle_vid_map

    def set_vertex_map_attrs(self, edge_ids):
        # merge edges
        # 1 is movable
        # 0 is not movable
        vertex_movement_flag = {}
        anchor_vid_map = {}
        vertex_adj_map = {}
        for eid in edge_ids:
            vids = self.mesh.Edges[eid].Vids
            for v in vids:
                if v not in vertex_movement_flag:
                    vertex_movement_flag[v] = 1
                if v not in anchor_vid_map:
                    anchor_vid_map[v] = -1
                if v not in vertex_adj_map:
                    vertex_adj_map[v] = set(vids)
                else:
                    vertex_adj_map[v].update(vids)
            # only update when the edge is not movable
            m0, m1 = self.check_edge_vids_movement(vids, eid)
            vertex_movement_flag[vids[0]] = m0 if m0 == 0 else 1
            vertex_movement_flag[vids[1]] = m1 if m1 == 0 else 1

        self.vertex_movement_flag = vertex_movement_flag
        # self.anchor_vid_map = anchor_vid_map
        self.vertex_adj_map = vertex_adj_map

    def get_vert_group_anchor(self, merge_vids):
        anchor = -1
        anchor_count = 0
        for vid in merge_vids:
            if self.vertex_movement_flag[vid]:
                continue
            anchor_count += 1
            anchor = vid
        # if __debug__ and anchor_count > 1:
        if anchor_count > 1:
            print("a vid group contain more than one anchor .... ")
        return anchor

    def get_vert_group_anchors(self, merge_vids):
        anchors = set()
        anchor_count = 0
        for vid in merge_vids:
            if self.vertex_movement_flag[vid]:
                continue
            anchors.add(vid)
        return anchors

    def reinit_merge_attrs(self):
        self.merge_vert_xyz = []
        # vid : "mid" : -1, "anchor" : -1
        self.merge_vert_map = {}
        # self.anchor_vid_map = {}
        self.new_mesh = None

    def find_edges_in_the_vid_group(self, vid_group, edge_ids):
        res = set()
        for eid in edge_ids:
            edge = self.mesh.Edges[eid]
            if set(edge.Vids).intersection(set(vid_group)) == set(edge.Vids):
                res.add(eid)
        return res

    def merge_edge_groups(self, vid_merge_groups, edge_ids):
        self.reinit_merge_attrs()
        self.update_all_face_orientations()
        # anchor_id : xyz np.array
        for merge_vids in vid_merge_groups:
            candidate_eids = self.find_edges_in_the_vid_group(merge_vids, edge_ids)
            # in some vmesh
            # we wish to force merge to middle to check better face angle
            if self.force_to_middle:
                anchor = -1
            else:
                anchor = self.get_vert_group_anchor(merge_vids)
            # regular operations
            if anchor >= 0:
                res = self.merge_edges_to_anchor(merge_vids, anchor)
            else:
                res = self.merge_vert_to_middle(merge_vids, eids=candidate_eids)
            if res:
                self.accepted_edge_ids.update(candidate_eids)
            else:
                print(f"edge {candidate_eids} not been collpased to correct position ...")
        return self.merge_vert_xyz, self.merge_vert_map

    def make_negative_scaled_jacobian(self, merge_vids, new_xyz):
        # will new xyz create inverted element
        candidate_cids = set()
        self.reset_vert_map()
        for vid in merge_vids:
            vert = self.mesh.Vertices[vid]
            candidate_cids.update(vert.neighboring_Cids)
        # # old scaled jc
        # # check sj
        # old_sj = []
        # for cid in candidate_cids:
        #     old_sj.extend(self.get_hex_scaled_jacobian(cid))
        # make a simpler vert map
        vert_map = {}
        for vid in merge_vids:
            vert_map[vid] = 0
        vert_xyz = [new_xyz]
        self.set_vert_map(vert_xyz, vert_map)
        # check sj
        new_sj = []
        for cid in candidate_cids:
            sjs = self.get_hex_scaled_jacobian(cid)
            if sjs:
                new_sj.extend(sjs)
        self.reset_vert_map()
        # compare sj
        sj_threshold = self.mesh_min_sj if self.mesh_min_sj < 0 else 0
        for sj in new_sj:
            if sj < 0:
                print(f"cell {cid} - created negative scaled jacobian : {sj}")
                return True
        return False

    def merge_vert_to_middle(self, merge_vids, eids=None):
        bnd_vids = set()
        max_bnd_vert_type = 0
        for vid in merge_vids:
            vert = self.mesh.Vertices[vid]
            vert_type = self.check_vertex_movement(vid, eid=None)
            if vert_type > max_bnd_vert_type:
                max_bnd_vert_type = vert_type
            if vert.is_boundary:
                bnd_vids.add(vid)

        if bnd_vids:
            valid_vids = bnd_vids
        else:
            valid_vids = merge_vids

        # only average vert position with same vert type weight
        tmp_bnd_vids = set(valid_vids)
        for vid in tmp_bnd_vids:
            vert_type = self.check_vertex_movement(vid, eid=None)
            if vert_type != max_bnd_vert_type:
                valid_vids.remove(vid)

        new_xyz = np.array([0.0, 0.0, 0.0])
        for vid in valid_vids:
            vert_xyz = self.mesh.Vertices[vid].xyz()
            new_xyz += vert_xyz
        new_xyz /= len(valid_vids)

        # projected_new_xyz = new_xyz
        projected_new_xyz = self.project_to_surface_multi_vids(valid_vids, new_xyz, eids=eids)

        self.merge_vert_xyz.append(projected_new_xyz)
        for vid in merge_vids:
            self.merge_vert_map[vid] = {"mid": len(self.merge_vert_xyz) - 1, "anchor": -1}
        # return self.merge_vert_xyz, self.merge_vert_map
        return True

    def merge_edges_to_anchor(self, merge_vids, anchor):
        # check whether anchor position create inverted element
        anchor_xyz = self.mesh.Vertices[anchor].xyz()
        for vid in merge_vids:
            self.merge_vert_map[vid] = {"mid": -1, "anchor": anchor}
        return True

    def merge_verification(self):
        merge_vids = self.merge_vert_map
        new_verts = self.merge_vert_xyz
        new_vid_map = self.vert_id_map
        # check vert number
        new_vert_count = 0
        anchor_count = 0
        for vid in merge_vids:
            mvd = self.merge_vert_map[vid]
            if mvd["mid"] > -1:
                new_vert_count += 1
            else:
                anchor_count += 1
        print(f"new_vert_count : {new_vert_count}")
        print(f"anchor_count : {anchor_count}")
        print(f"new_vid_map : {len(set(new_vid_map.values()))}")
        print(f"new_verts : {len(new_verts)}")
        print(f"old : {len(self.mesh.Vertices)}")
        self.new_mesh.show_statistic()

    # --------------------------------------- vert merge done

    # --------------------------------------- create new mesh
    def vertex_reindex(self, new_vert, middle_vid_map):
        vert_id_map = {vid: -1 for vid in self.mesh.Vertices}
        old_vert = self.mesh.get_vertex_list()
        middle_new_vid_map = {vid: -1 for vid in range(len(new_vert))}
        new_vertices = []
        for vid in vert_id_map:
            if vid in middle_vid_map:
                mid_vid_dict = middle_vid_map[vid]
                # print(mid_vid_dict)
                mid_vid = mid_vid_dict["mid"]
                if mid_vid >= 0:
                    new_vid = middle_new_vid_map[mid_vid]
                    # add merged middle vertex xyz into new vertices list
                    if new_vid == -1:
                        new_vid = len(new_vertices)
                        middle_new_vid_map[mid_vid] = new_vid
                        new_vertices.append(list(new_vert[mid_vid]))
                else:
                    mid_vid = mid_vid_dict["anchor"]
                    # get anchor's id
                    new_vid = vert_id_map[mid_vid]
                    # if anchor does not contain id
                    if new_vid == -1:
                        # add anchor into list
                        new_vid = len(new_vertices)
                        new_vertices.append(old_vert[mid_vid])
                        # set id to the anchor
                        vert_id_map[mid_vid] = new_vid
                vert_id_map[vid] = new_vid
            else:
                new_vid = len(new_vertices)
                new_vertices.append(old_vert[vid])
                vert_id_map[vid] = new_vid
        return new_vertices, vert_id_map

    def edge_reindex(self, vert_id_map):
        new_edges = []
        edge_id_map = {eid: -1 for eid in self.mesh.Edges}
        for eid in self.mesh.Edges:
            e = self.mesh.Edges[eid]
            new_e = set()
            for vid in e.Vids:
                nv = vert_id_map[vid]
                if nv == -1:
                    continue
                new_e.add(nv)
            if len(new_e) < 2:
                continue
            edge_id_map[eid] = len(new_edges)
            new_edges.append(new_e)
        # return new_edges, edge_id_map
        return clean_duplicate_and_remap(new_edges, edge_id_map)

    def create_new_face_eid_list(self, face_id_map, edge_id_map):
        face_eids = []
        ranked_fids = sorted(face_id_map.items(), key=lambda x: x[1])
        visited_fids = set()
        for k_v in ranked_fids:
            if k_v[1] == -1:
                continue
            if k_v[1] in visited_fids:
                continue
            visited_fids.add(k_v[1])
            fid = k_v[0]
            face = self.mesh.Faces[fid]
            eids = face.Eids
            # new_eids = [edge_id_map[eid] for eid in eids]
            new_eids = set()
            for eid in eids:
                new_eid = edge_id_map[eid]
                if new_eid == -1:
                    continue
                # done
                new_eids.add(new_eid)
            if len(set(new_eids)) < 3:
                print(f"need to check whether a face still exist, "
                      f"since face now only has {len(set(new_eids))} edges.")
            face_eids.append(new_eids)
        return face_eids

    def face_reindex(self, vert_id_map):
        face_list = self.mesh.get_face_list()
        face_id_map = {fid: -1 for fid in self.mesh.Faces}
        new_faces = []
        for fid in face_id_map:
            f = face_list[fid]
            new_f = []
            for v in f:
                nv = vert_id_map[v]
                if nv != -1:
                    if nv in new_f:
                        continue
                    new_f.append(nv)
            # face contain at least 3 vertices
            if len(new_f) > 2:
                face_id_map[fid] = len(new_faces)
                new_faces.append(new_f)
        # return new_faces, face_id_map
        return clean_duplicate_and_remap(new_faces, face_id_map)

    def cell_reindex(self, fid_map):
        self.cell_id_map = {}
        old_cell_list = self.mesh.get_cell_fids_list()

        new_cells = []
        for cid, fids in enumerate(old_cell_list):
            new_cell = set()
            for f in fids:
                new_fid = fid_map[f]
                if new_fid == -1:
                    continue
                new_cell.add(new_fid)
            if len(new_cell) < 4:
                continue
            # add cid into cell id map
            self.cell_id_map[cid] = len(new_cells)
            # add new cell into list
            new_cells.append(list(new_cell))

        # return new_cells
        return clean_duplicate_and_remap(new_cells, self.cell_id_map)

    def create_new_mesh(self, vertex,
                        edges, face_edges,
                        face, cell):
        # no new component above it
        # so level is not changed
        new_level = self.mesh.mesh_level
        new_file_path = self.mesh.file_path
        new_mesh_type = self.mesh.meshType
        new_mesh = MultiLevelHybridMesh(file_path=new_file_path,
                                        mesh_type=new_mesh_type,
                                        mesh_level=new_level)
        if self.mesh.mesh_level > 0:
            new_mesh.input_mesh = self.mesh.input_mesh
        newPoly = add_face_cell_orientation(cell)
        # new_mesh.build_mesh_from_vfc(vertex, face, newPoly)
        new_mesh.build_mesh_from_vefc(points=vertex, edges=edges,
                                      faces_eids=face_edges, faces=face, cells=newPoly)
        return new_mesh

    # --------------------------------------- create new mesh done

    # def check_merge_edges_in_sandbox(self, eids):
    #     print("checking edges in sandbox for mesh merging operation ...")
    #     print(f"--- {len(eids)} candidate edges ...")
    #     # gradualy check all edges
    #     finial_accepted_eids = set()
    #     # random edge order may obtain better performance
    #     for eid in eids:
    #         finial_accepted_eids.add(eid)
    #         sm = SandboxMerger(self.mesh)
    #         sm.create_sandbox_mesh(finial_accepted_eids)
    #         # values before
    #         min_sj_before = sm.sandbox_scaled_jacob.min_jacobian
    #         max_sj_before = sm.sandbox_scaled_jacob.max_jacobian
    #
    #         sm.merge_mesh()
    #         accepted_edge = sm.accepted_eids
    #         if len(accepted_edge) == 0:
    #             finial_accepted_eids.remove(eid)
    #             continue
    #         sm.track_scaled_jacobian()
    #         # values after
    #         min_sj_after = sm.merged_mesh_sj.min_jacobian
    #         max_sj_after = sm.merged_mesh_sj.max_jacobian
    #         if (min_sj_after == 2) or (max_sj_after == -2):
    #             finial_accepted_eids.remove(eid)
    #             continue
    #         # if gloabl maximum corner is decressed, skip the group
    #         if (max_sj_before == mesh_max_sj) and (max_sj_after < max_sj_before):
    #             finial_accepted_eids.remove(eid)
    #             continue
    #         if min_sj_after < mesh_min_sj:
    #             finial_accepted_eids.remove(eid)
    #     print(f"--- {len(finial_accepted_eids)} candidate edges accepted ...")
    #     return finial_accepted_eids


    # -----------------------------
    #
    # end
    #
    # -----------------------------






