from mesh_structure.multi_level_hybrid_mesh import MultiLevelHybridMesh
from mesh_structure.mesh_common import add_face_cell_orientation
from mesh_modifier.mesh_merger import MeshMerger
from mesh_analysis.scaled_jacobian import HexaScaledJacobian


class SandboxCreator:
    def __init__(self, mesh, target_edge_len=-1):
        print("--- Sandbox Creator ...")
        self.input_mesh = mesh
        self.target_edge_len = target_edge_len
        self.sandbox_mesh = None
        self.merge_eids = set()
        # for merge vids
        # each row in the list is set of vids that will be merged into same position
        self.merge_vids_groups = []
        self.sandbox_merge_eids = set()
        # sandbox parameter
        self.vid_map = {}
        self.eid_map = {}
        self.fid_map = {}
        self.cid_map = {}
        self.sandbox_vertices = []
        self.sandbox_edges = []
        self.sandbox_face_eids = []
        self.sandbox_faces = []
        self.sandbox_cells = []
        # scaled jacobian
        self.sandbox_scaled_jacob = None
        self.valences = []

    def reinit_sandbox_mesh(self, eids):
        self.sandbox_mesh = None
        self.merge_eids = set(eids)
        # for merge vids
        # each row in the list is set of vids that will be merged into same position
        self.merge_vids_groups = []
        self.sandbox_merge_eids = set()
        # sandbox parameter
        self.vid_map = {}
        self.eid_map = {}
        self.fid_map = {}
        self.cid_map = {}
        self.sandbox_vertices = []
        self.sandbox_edges = []
        self.sandbox_face_eids = []
        self.sandbox_faces = []
        self.sandbox_cells = []
        # scaled jacobian
        self.sandbox_scaled_jacob = None
        self.valences = []

    # sandbox mesh only been
    def create_sandbox_mesh(self, eids):
        self.merge_eids = set(eids)
        cids = self.get_edge_one_ring_elements(eids)
        new_mesh = self.create_sandbox_mesh_cells(cids)
        return new_mesh

    def create_sandbox_mesh_vert(self, merge_vid_groups):
        self.merge_vids_groups = merge_vid_groups
        cids = set()
        for vv in merge_vid_groups:
            tmp = self.get_vertex_one_ring_elements(vv)
            cids.update(tmp)
        new_mesh = self.create_sandbox_mesh_cells(cids)
        return new_mesh

    def create_sandbox_mesh_cells(self, cids):
        self.reinit_sandbox_mesh(self.merge_eids)
        self.create_vert_map(cids)
        self.create_edge_map(cids)
        self.create_face_map(cids)
        self.create_cell_map(cids)
        self.update_vid_in_sandbox_edges()
        self.update_vid_in_sandbox_faces()
        self.update_eid_for_sandbox_faces()
        # create sandbox mesh
        self.sandbox_mesh = None
        # new_level = self.input_mesh.mesh_level
        new_level = 0
        new_file_path = self.input_mesh.file_path
        new_mesh_type = self.input_mesh.meshType
        new_mesh = MultiLevelHybridMesh(
            file_path=new_file_path,
            mesh_type=new_mesh_type,
            mesh_level=new_level
        )

        newPoly = add_face_cell_orientation(self.sandbox_cells)
        new_mesh.build_mesh_from_vefc(points=self.sandbox_vertices, edges=self.sandbox_edges,
                                      faces_eids=self.sandbox_face_eids,
                                      faces=self.sandbox_faces, cells=newPoly)
        self.sandbox_mesh = new_mesh
        # mesh valence and scaled jacobian
        self.get_sandbox_scaled_jacobian()
        self.get_target_vertex_valences()
        return new_mesh

    def get_vertex_one_ring_elements(self, vids):
        cids = set()
        for vid in vids:
            vert = self.input_mesh.Vertices[vid]
            cids.update(vert.neighboring_Cids)
        return cids

    def get_edge_one_ring_elements(self, eids):
        cids = set()
        for eid in eids:
            edge = self.input_mesh.Edges[eid]
            for vid in edge.Vids:
                vert = self.input_mesh.Vertices[vid]
                cids.update(vert.neighboring_Cids)
        return cids

    def create_vert_map(self, cids):
        self.vid_map = {}
        self.sandbox_vertices = []
        for cid in cids:
            cell = self.input_mesh.Cells[cid]
            for vid in cell.Vids:
                vert = self.input_mesh.Vertices[vid]
                if vid in self.vid_map.keys():
                    continue
                self.vid_map[vid] = len(self.sandbox_vertices)
                self.sandbox_vertices.append(vert.xyz())
        return self.sandbox_vertices

    def create_edge_map(self, cids):
        self.eid_map = {}
        self.sandbox_edges = []
        for cid in cids:
            cell = self.input_mesh.Cells[cid]
            for eid in cell.Eids:
                if eid in self.eid_map.keys():
                    continue
                edge = self.input_mesh.Edges[eid]
                self.eid_map[eid] = len(self.sandbox_edges)
                self.sandbox_edges.append(edge.Vids)
        return self.sandbox_edges

    def create_face_map(self, cids):
        self.fid_map = {}
        self.sandbox_faces = []
        for cid in cids:
            cell = self.input_mesh.Cells[cid]
            for fid in cell.Fids:
                if fid in self.fid_map.keys():
                    continue
                self.fid_map[fid] = len(self.sandbox_faces)
                self.sandbox_faces.append(self.input_mesh.Faces[fid].Vids)
        return self.sandbox_faces

    def create_cell_map(self, cids):
        self.cid_map = {}
        self.sandbox_cells = []
        for cid in cids:
            cell = self.input_mesh.Cells[cid]
            new_cell = [self.fid_map[fid] for fid in cell.Fids]
            self.cid_map[cid] = len(self.sandbox_cells)
            self.sandbox_cells.append(new_cell)
        return self.sandbox_cells

    def update_vid_in_sandbox_edges(self):
        if len(self.vid_map) == 0:
            return []
        new_sandbox_edges = []
        for edge in self.sandbox_edges:
            new_edge = [self.vid_map[vid] for vid in edge]
            new_sandbox_edges.append(new_edge)
        self.sandbox_edges = new_sandbox_edges
        return new_sandbox_edges

    def update_eid_for_sandbox_faces(self):
        self.sandbox_face_eids = []
        ranked_fids = sorted(self.fid_map.items(), key=lambda x: x[1])
        for k_v in ranked_fids:
            fid = k_v[0]
            face = self.input_mesh.Faces[fid]
            eids = face.Eids
            new_eids = [self.eid_map[eid] for eid in eids]
            self.sandbox_face_eids.append(new_eids)
        return self.sandbox_face_eids

    def update_vid_in_sandbox_faces(self):
        if len(self.fid_map) == 0:
            return []
        new_sandbox_faces = []
        for face in self.sandbox_faces:
            new_face = [self.vid_map[vid] for vid in face]
            new_sandbox_faces.append(new_face)
        self.sandbox_faces = new_sandbox_faces
        return self.sandbox_faces

    def get_sandbox_scaled_jacobian(self):
        self.sandbox_scaled_jacob = HexaScaledJacobian(self.sandbox_mesh,
                                                       ref_surface_projector=None)
        self.sandbox_scaled_jacob.mesh_hex_scaled_jacobian()

    def get_target_vertex_valences(self):
        # vertex valence
        self.valences = []
        for eid in self.merge_eids:
            edge = self.input_mesh.Edges[eid]
            for vid in edge.Vids:
                vert = self.input_mesh.Vertices[vid]
                self.valences.append(len(vert.neighboring_Cids))
        return self.valences


class SandboxMerger(SandboxCreator):
    def __init__(self, mesh, target_edge_len=-1):
        SandboxCreator.__init__(self, mesh, target_edge_len)
        self.mesh_merger = None
        self.output_mesh = None
        self.merged_mesh_sj = None
        self.accepted_eids = set()
        self.accepted_vert_groups = set()

    # augment edge flag is used to extend input edge to its all parallel edge in vmesh
    def merge_mesh(self, map_eid=True, collapsed_to_middle=False):
        print("--- Sandbox Merger Merging (Edges) ...")
        # print("note : sandbox input mesh will be changed ...")
        self.mesh_merger = MeshMerger(self.sandbox_mesh,
                                      ref_surface_projector=None,
                                      target_edge_len=self.target_edge_len)
        # mesh eid to sandbox eids
        if map_eid:
            eids = [self.eid_map[eid] for eid in self.merge_eids]
        else:
            eids = self.merge_eids
        self.mesh_merger.set_merge_edge_ids(eids)
        self.output_mesh = self.mesh_merger.merge(collapsed_to_middle)

        self.accepted_eids = set()

        if not self.mesh_merger.merge_success_flag:
            return None

        if not self.are_all_face_closed():
            # some edge will create non-manifold
            return None
        # map accepted edge to mesh level
        tmp_accept_eids = self.mesh_merger.accepted_edge_ids
        for eid in eids:
            if eid in tmp_accept_eids:
                self.accepted_eids.add(eid)
        return self.output_mesh

    def merge_mesh_vert(self):
        print("--- Sandbox Merger Merging (Vertex) ...")
        # print("note : sandbox input mesh will be changed ...")
        self.mesh_merger = MeshMerger(self.sandbox_mesh,
                                      ref_surface_projector=None,
                                      target_edge_len=self.target_edge_len)
        # mesh eid to sandbox eids
        mapped_vid_groups = []
        for vids in self.merge_vids_groups:
            new_vids = [self.vid_map[vid] for vid in vids]
            mapped_vid_groups.append(new_vids)
        self.mesh_merger.set_merge_vert_list(mapped_vid_groups)
        self.output_mesh = self.mesh_merger.merge_vert()
        if self.output_mesh is None:
            return
        if not self.are_all_face_closed():
            return
        # map accepted vids to each group
        tmp_accept_groups = self.mesh_merger.accepted_vert_groups
        self.accepted_vert_groups = []
        for vids in self.merge_vids_groups:
            mapped_vids = [self.vid_map[vid] for vid in vids]
            for g in tmp_accept_groups:
                if set(mapped_vids).issubset(g):
                    self.accepted_vert_groups.append(vids)

    def are_all_face_closed(self):
        before_fids = self.sandbox_mesh.check_face_closeness()
        mapped_fids = [self.mesh_merger.face_id_map[fid] for fid in before_fids]
        mapped_fids = set(mapped_fids)
        if self.output_mesh is None:
            return False
        after_fids = self.output_mesh.check_face_closeness()
        new_illness_fids = set(after_fids) - mapped_fids - {-1}
        if len(new_illness_fids) > 0:
            return False
        return True

    def track_face_loop(self):
        before_fids = self.sandbox_mesh.check_multi_loop_faces()

        mapped_fids = [self.mesh_merger.face_id_map[fid] for fid in before_fids]
        mapped_fids = set(mapped_fids)

        if self.output_mesh is None:
            return {-1}

        fids = self.output_mesh.check_multi_loop_faces()

        new_illness_fids = set(fids) - mapped_fids - {-1}
        return new_illness_fids

    def track_traversal_edges(self):
        before_eids = self.sandbox_mesh.check_edge_manifold_2()

        mapped_eids = [self.mesh_merger.edge_id_map[eid] for eid in before_eids]
        mapped_eids = set(mapped_eids)

        if self.output_mesh is None:
            return {-1}

        eids = self.output_mesh.check_edge_manifold_2()

        new_illness_eids = set(eids) - mapped_eids - {-1}
        return new_illness_eids

    # def track_valence(self):
    #     if self.output_mesh is None:
    #         return -1
    #     vids_after_merge = set()
    #     for eid in self.merge_eids:
    #         edge = self.input_mesh.Edges[eid]
    #         for vid in edge.Vids:
    #             sd_v = self.vid_map[vid]
    #             new_id = self.mesh_merger.vert_id_map[sd_v]
    #             if new_id == -1:
    #                 continue
    #             vids_after_merge.add(new_id)
    #     # track valence of new vertices
    #     new_valence = []
    #     for vid in vids_after_merge:
    #         vert = self.output_mesh.Vertices[vid]
    #         new_valence.append(len(vert.neighboring_Cids))
    #     return new_valence

    def track_valence(self):
        if self.output_mesh is None:
            return -1
        # track valence change of new vertices
        vids_after_merge = {}
        for eid in self.merge_eids:
            edge = self.input_mesh.Edges[eid]
            for vid in edge.Vids:
                sd_v = self.vid_map[vid]
                new_id = self.mesh_merger.vert_id_map[sd_v]
                if new_id == -1:
                    continue
                vert_input = self.input_mesh.Vertices[vid]
                input_valence = len(vert_input.neighboring_Cids)
                vert = self.output_mesh.Vertices[new_id]
                output_valence = len(vert.neighboring_Cids)
                # only record the vertex
                # become valence larger than 8 internal, 4 bnd
                if vert_input.is_boundary and output_valence > 4:
                    valence_diff = len(vert_input.neighboring_Cids) - len(vert.neighboring_Cids)
                elif (not vert_input.is_boundary) and output_valence > 8:
                    valence_diff = len(vert_input.neighboring_Cids) - len(vert.neighboring_Cids)
                else:
                    valence_diff = 0
                vids_after_merge.get(new_id, valence_diff)
        return vids_after_merge

    def check_cid_in_output(self, cid):
        sd_c = self.cid_map[cid]
        if sd_c not in self.mesh_merger.cell_id_map:
            return -1
        new_id = self.mesh_merger.cell_id_map[sd_c]
        return new_id

    def check_cid_type_in_output(self, cid):
        sd_c = self.cid_map[cid]
        if sd_c not in self.mesh_merger.cell_id_map:
            return -1
        new_id = self.mesh_merger.cell_id_map[sd_c]
        if self.output_mesh.is_hexa(new_id):
            return 1
        return 0

    def track_scaled_jacobian(self):
        self.merged_mesh_sj = HexaScaledJacobian(self.output_mesh,
                                                 ref_surface_projector=None)
        self.merged_mesh_sj.mesh_hex_scaled_jacobian()

    def make_negative_scaled_jacobian(self):
        self.track_scaled_jacobian()
        self.get_sandbox_scaled_jacobian()
        if ((self.sandbox_scaled_jacob.min_jacobian >= 0) and
            (self.merged_mesh_sj.min_jacobian < 0)):
            return True
        return False

    def get_new_non_hex(self):
        new_non_hex = set()
        for cid in self.cid_map:
            if not self.input_mesh.is_hexa(cid):
                continue
            type_code = self.check_cid_type_in_output(cid)
            if type_code == 0:
                new_non_hex.add(cid)
        return new_non_hex


def check_multiple_merge_edges_in_sandbox(mesh, eids):
    print("checking edges in sandbox for mesh merging operation ...")
    print(f"--- {len(eids)} candidate edges ...")
    # mesh scaled jacobian
    mesh.get_mesh_scaled_jacobian(update_flag=True)
    mesh_min_sj = mesh.hex_quality.min_jacobian
    mesh_min_sj = mesh_min_sj - (abs(mesh_min_sj) * 0.1)
    mesh_max_sj = mesh.hex_quality.max_jacobian
    mesh_max_sj = mesh_max_sj + (abs(mesh_max_sj) * 0.1)
    # gradualy check all edges
    finial_accepted_eids = set()
    # random edge order may obtain better performance
    for eid in eids:
        finial_accepted_eids.add(eid)
        sm = SandboxMerger(mesh)
        sm.create_sandbox_mesh(finial_accepted_eids)
        # values before
        min_sj_before = sm.sandbox_scaled_jacob.min_jacobian
        max_sj_before = sm.sandbox_scaled_jacob.max_jacobian

        sm.merge_mesh()
        accepted_edge = sm.accepted_eids
        if eid not in accepted_edge:
            finial_accepted_eids.remove(eid)
            continue
        sm.track_scaled_jacobian()
        # values after
        min_sj_after = sm.merged_mesh_sj.min_jacobian
        max_sj_after = sm.merged_mesh_sj.max_jacobian
        if (min_sj_after == 2) or (max_sj_after == -2):
            finial_accepted_eids.remove(eid)
            continue
        # if gloabl maximum corner is decressed, skip the group
        if (max_sj_before == mesh_max_sj) and (max_sj_after < max_sj_before):
            finial_accepted_eids.remove(eid)
            continue
        if min_sj_after < mesh_min_sj:
            finial_accepted_eids.remove(eid)
            continue
        # check traversal edges
        if sm.track_traversal_edges():
            finial_accepted_eids.remove(eid)
            continue
        #
        if len(sm.track_face_loop()) > 0:
            finial_accepted_eids.remove(eid)
            continue
        if not sm.are_all_face_closed():
            finial_accepted_eids.remove(eid)
            continue
    print(f"--- {len(finial_accepted_eids)} candidate edges accepted ...")
    return finial_accepted_eids


def check_multiple_vertex_group_in_sandbox(mesh, vid_groups):
    print("checking vertices in sandbox for mesh merging operation ...")
    print(f"--- {len(vid_groups)} candidate vertex merge groups ...")
    # mesh scaled jacobian
    mesh.get_mesh_scaled_jacobian(update_flag=True)
    mesh_min_sj = mesh.hex_quality.min_jacobian
    mesh_max_sj = mesh.hex_quality.max_jacobian
    # gradualy check all edges
    finial_accepted_vid_groups = []
    # random edge order may obtain better performance
    for i, vids in enumerate(vid_groups):
        finial_accepted_vid_groups.append(vids)
        # print(finial_accepted_vid_groups)
        sm = SandboxMerger(mesh)
        sm.create_sandbox_mesh_vert(finial_accepted_vid_groups)
        # values before
        min_sj_before = sm.sandbox_scaled_jacob.min_jacobian
        max_sj_before = sm.sandbox_scaled_jacob.max_jacobian

        sm.merge_mesh_vert()
        accept_vid_groups = sm.accepted_vert_groups
        if vids not in accept_vid_groups:
            finial_accepted_vid_groups.remove(vids)
            continue

        sm.track_scaled_jacobian()

        # values after
        min_sj_after = sm.merged_mesh_sj.min_jacobian
        max_sj_after = sm.merged_mesh_sj.max_jacobian
        if (min_sj_after == 2) or (max_sj_after == -2):
            finial_accepted_vid_groups.remove(vids)
            continue
        # if gloabl maximum corner is decressed, skip the group
        if (max_sj_before == mesh_max_sj) and (max_sj_after < max_sj_before):
            finial_accepted_vid_groups.remove(vids)
            continue
        if min_sj_after < mesh_min_sj:
            finial_accepted_vid_groups.remove(vids)
        # check traversal edges
        if sm.track_traversal_edges():
            finial_accepted_vid_groups.remove(vids)
            continue
        if len(sm.track_face_loop()) > 0:
            finial_accepted_vid_groups.remove(vids)
            continue
        if not sm.are_all_face_closed():
            finial_accepted_vid_groups.remove(vids)
            continue
    print(f"--- {len(finial_accepted_vid_groups)} candidate edges accepted ...")
    return finial_accepted_vid_groups
