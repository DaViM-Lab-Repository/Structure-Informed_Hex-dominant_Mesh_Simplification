import numpy as np
# import concurrent.futures

from mesh_optimization.mesh_smoothing_laplacian import MeshSmoothing
from mesh_structure.mesh_common import check_common_elements
from mesh_analysis.scaled_jacobian import HexaScaledJacobian

class MeshBisectionSmoothing(MeshSmoothing):
    def __init__(self, mesh, ref_surface_projector, target_edge_len=0.1):
        MeshSmoothing.__init__(self, mesh, ref_surface_projector, target_edge_len)
        self.face_pairs = []
        self.edge_pair_map = {}
        # local a smooth vids by
        # [vid, eid, pair id]
        self.smooth_vids_map = {}
        self.hex_smooth_vids_map = {}
        # smoothed vids
        self.movable_vids = set()
        # feature vids are most bnd vertices
        # (may filter out some internal fake-bnd vertices)
        self.feature_vids = {}
        self.force_update_list = set()

    # def parallel_for_loop(self, func, values):
    #     # Create a ThreadPoolExecutor
    #     with concurrent.futures.ThreadPoolExecutor() as executor:
    #         # Submit tasks to the executor
    #         futures = [executor.submit(func, item) for item in values]
    #         concurrent.futures.as_completed(futures)
    #         # Wait for all tasks to complete and retrieve the results
    #         # results = [future.result() for future in concurrent.futures.as_completed(futures)]

    def volume_smooth(self, lambda_factor):
        self.init_embedded_info()
        self.movable_vids = set()

        # build force update list
        self.force_update_list = set()
        # for cid in self.mesh.hex_quality.inverted_hex:
        #     cell = self.mesh.Cells[cid]
        #     self.force_update_list.update(cell.Vids)
        # calculate all bisection position
        for vid in self.mesh.Vertices:
            self.calculate_bisection_position(vid)

        self.get_hex_diag_projection()

        # new_vert_xyz = []
        old_vert_xyz = []
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid]
            old_vert_xyz.append(vert.xyz())

        self.bisection_smooth_not_bnd()
        self.bisection_smooth_bnd()
        self.update_negative_corner()

        # energy
        mesh_energy = 0
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid].xyz()
            v = np.array(vert) - np.array(old_vert_xyz[vid])
            distance = np.linalg.norm(v)
            if np.isnan(distance):
                continue
            mesh_energy += (distance * distance)
        print(f"Volume Energy = {mesh_energy}")
        return mesh_energy

    def bisection_smooth_not_bnd(self):
        for vid in self.mesh.Vertices:
            if self.mesh.Vertices[vid].is_boundary:
                continue
            new_xyz = self.bisection_smooth(vid)
            # new_vert_xyz.append(new_xyz)
            self.mesh.Vertices[vid].update_xyz(new_xyz)

    def bisection_smooth(self, vid, project_to_surface=False, hex_only=False):
        new_vertex_xyz = np.array([0.0, 0.0, 0.0])
        valid_p = []
        # self.smooth_vids_map[vid][eid][pair_id]["position"]
        for eid in self.smooth_vids_map[vid]:
            for pid in self.smooth_vids_map[vid][eid]:
                p = self.smooth_vids_map[vid][eid][pid]["position"]
                if len(p) == 0:
                    continue
                if np.isnan(p).any():
                    continue
                valid_p.append(p)

        # for negative sj corner
        # only consider its quad faces
        if hex_only:
            valid_p = []
            for pp in self.hex_smooth_vids_map[vid]:
                if len(pp) == 0:
                    continue
                if np.isnan(pp).any():
                    continue
                valid_p.append(pp)

        count = len(valid_p)
        if count == 0:
            # return np.array(self.mesh.Vertices[vid].xyz())
            nex_xyz, res = MeshSmoothing.laplace_smooth(self, vid)
            if res:
                return nex_xyz
            else:
                return np.array(self.mesh.Vertices[vid].xyz())

        new_xyz = np.mean(np.array(valid_p), axis=0)

        if project_to_surface:
            new_xyz, res = self.project_to_surface(vid, new_xyz)

        return new_xyz

    def bisection_smooth_bnd(self):
        for vid in self.mesh.Vertices:
            if not self.mesh.Vertices[vid].is_boundary:
                continue
            new_xyz = self.bisection_smooth(vid)
            # new_vert_xyz.append(new_xyz)
            self.mesh.Vertices[vid].update_xyz(new_xyz)

    def init_embedded_info(self):
        print("--------- init attributes for bisection smoothing ----------")
        self.detect_feature_vids()
        self.build_face_pairs()
        self.smooth_vids_map = {vid: {} for vid in self.mesh.Vertices}
        for vid in self.smooth_vids_map:
            vert = self.mesh.Vertices[vid]
            key = self.smooth_vids_map[vid]
            for eid in vert.neighboring_Eids:
                key[eid] = {p: [] for p in self.edge_pair_map[eid]}
                self.get_embedded_tri(vid, eid)
        print("--------- init attributes for bisection smoothing ---------- done")

    def build_face_pairs(self):
        self.face_pairs = []
        self.edge_pair_map = {eid: set() for eid in self.mesh.Edges}

        visited_faces = np.zeros((len(self.mesh.Faces), len(self.mesh.Faces)), dtype=int)
        for fid in self.mesh.Faces:
            face = self.mesh.Faces[fid]
            # visited_faces[fid][fid] = 1
            for eid in face.oppositeEdgeFacePairs:
                opposite_faces = face.oppositeEdgeFacePairs[eid]
                for f2 in opposite_faces:
                    if visited_faces[fid][f2]:
                        continue
                    p = {fid, f2}

                    visited_faces[fid][f2] = 1
                    visited_faces[f2][fid] = 1

                    i = len(self.face_pairs)
                    if p in self.face_pairs:
                        print("visit filter is not working ...")
                    self.face_pairs.append(p)
                    # add pair index into map
                    self.edge_pair_map[eid].add(i)
                # if face does not have opposite edge at the edge
                pass

    # p_0 is smoothed vertex,
    # p_1 is bisecter start point
    #
    #                  p_1
    #                 / | \
    #                / e_0 \
    #               /   |   \
    #              A ---*----B
    #                  p_0
    # return more than one lists
    def get_embedded_tri(self, v_0, e_0):
        pairs = self.edge_pair_map[e_0]
        vert = self.mesh.Vertices[v_0]
        for i, p in enumerate(pairs):
            pair = self.face_pairs[p]
            vids = set()
            for fid in pair:
                vids.update(self.mesh.Faces[fid].Vids)
            vids = check_common_elements(vids, vert.neighboring_Vids)
            self.smooth_vids_map[v_0][e_0][p] = {"vids": vids, "position": []}

    def calculate_bisection_position(self, vid):
        # if vid in self.feature_vids:
        #     return []
        for eid in self.smooth_vids_map[vid]:
            pair_vid_dict = self.smooth_vids_map[vid][eid]
            for pair_id in pair_vid_dict:
                candidate_vids = pair_vid_dict[pair_id]["vids"]
                if len(candidate_vids) != 3:
                    continue
                bp = self.calculate_embedded_bisection_position(vid, eid, candidate_vids)
                if np.isnan(bp).any():
                    continue
                elif len(bp) == 0:
                    continue
                self.smooth_vids_map[vid][eid][pair_id]["position"] = bp
                self.movable_vids.add(vid)

    def calculate_embedded_bisection_position(self, vid, eid, embedded_tri_vids):
        edge = self.mesh.Edges[eid]
        if vid not in edge.Vids:
            return np.array([np.nan, np.nan, np.nan])

        v_index = edge.Vids.index(vid)
        a = edge.Vids[(v_index + 1) % 2]

        # check validation
        b, c = set(embedded_tri_vids) - {a, vid}

        if vid in self.feature_vids:
            both_bnd = self.mesh.Vertices[b].is_boundary and self.mesh.Vertices[c].is_boundary
            if not both_bnd:
                return np.array([np.nan, np.nan, np.nan])

            valid_neighbors = self.feature_vids[vid]
            if check_common_elements([b,c], valid_neighbors) != {b, c}:
                return np.array([np.nan, np.nan, np.nan])
        return self.get_bisection_position(vid, a, b, c)

    def get_bisection_position(self, vid, a, b, c):
        bi_v = self.get_bisection_vector(a, b, c)

        if np.isnan(bi_v).any():
            return np.array([np.nan, np.nan, np.nan])

        # with projection
        # vector
        a_xyz = self.mesh.Vertices[a].xyz()
        a_xyz = np.array(a_xyz)

        vid_xyz = self.mesh.Vertices[vid].xyz()
        vid_xyz = np.array(vid_xyz)

        original_length = np.linalg.norm(vid_xyz - a_xyz)

        v_p = bi_v * original_length

        pp = a_xyz + v_p
        return pp

    def get_sum_vector_position(self, vid, a, b, c):
        bi_v = self.get_sum_vector(a, b, c)

        # with projection
        # vector
        a_xyz = self.mesh.Vertices[a].xyz()
        a_xyz = np.array(a_xyz)

        vid_xyz = self.mesh.Vertices[vid].xyz()
        vid_xyz = np.array(vid_xyz)

        original_length = np.linalg.norm(vid_xyz - a_xyz)

        v_p = bi_v

        pp = a_xyz + v_p
        return pp

    def get_hex_diag_projection(self):
        self.hex_smooth_vids_map = {}
        for vid in self.mesh.Vertices:
            self.hex_smooth_vids_map[vid] = []
            pps = self.get_vert_nb_hex_diag_projection(vid)
            self.hex_smooth_vids_map[vid] = pps

    # nb is neighbor
    def get_vert_nb_hex_diag_projection(self, vid):
        vert = self.mesh.Vertices[vid]
        ncids = set()
        for cid in vert.neighboring_Cids:
            cell = self.mesh.Cells[cid]
            if not cell.is_hexa():
                continue
            ncids.add(cid)
        # dig for each hex cell
        vert_embedded_tri = []
        for cid in ncids:
            tris = self.get_hex_embedded_tri(vid, cid)
            vert_embedded_tri.extend(tris)
        # projection
        pps = []
        for tri in vert_embedded_tri:
            a, b, c = tri
            # pp = self.get_sum_vector_position(vid, a, b, c)
            pp = self.get_bisection_position(vid, a, b, c)
            if np.isnan(pp).any():
                continue
            pps.append(pp)
        return pps

    def get_hex_embedded_tri(self, vid, cid):
        vert = self.mesh.Vertices[vid]
        cell = self.mesh.Cells[cid]
        # first vid is the diagranal point
        embedded_tri_vids = []
        if not cell.is_hexa():
            return []
        # face dia
        for fid in cell.Fids:
            et = self.get_quad_embeded_tri(vid, fid)
            if et:
                embedded_tri_vids.append(et)
        # # cell dig
        # ct = self.get_hex_spcial_embedded_tri(vid, cid)
        # if ct:
        #     embedded_tri_vids.extend(ct)
        return embedded_tri_vids

    # def get_hex_spcial_embedded_tri(self, vid, cid):
    #     vert = self.mesh.Vertices[vid]
    #     cell = self.mesh.Cells[cid]
    #     embedded_tri_vids = []
    #     same_face_vids = set()
    #     for fid in cell.Fids:
    #         face = self.mesh.Faces[fid]
    #         if vid not in face.Vids:
    #             continue
    #         same_face_vids.update(face.Vids)
    #     a = set(cell.Vids) - same_face_vids
    #     # ToDo : check input cell
    #     if not a:
    #         return embedded_tri_vids
    #     # ---------------------------------
    #     a = a.pop()
    #     a_nvids = set(self.mesh.Vertices[a].neighboring_Vids).intersection(cell.Vids)
    #     in_cell_nvids = set(vert.neighboring_Vids).intersection(cell.Vids)
    #     for b in in_cell_nvids:
    #         bv = self.mesh.Vertices[b]
    #         c = a_nvids - set(bv.neighboring_Vids) - {b}
    #         # ToDo : check input cell
    #         if not c:
    #             continue
    #         # ---------------------------------
    #         c = c.pop()
    #         tri = [a, b, c]
    #         embedded_tri_vids.append(tri)
    #     return embedded_tri_vids

    def get_quad_embeded_tri(self, vid, fid):
        vert = self.mesh.Vertices[vid]
        face = self.mesh.Faces[fid]
        if vid not in face.Vids:
            return []
        # first vid is the diagranal point
        embedded_tri_vids = []
        if not face.is_quad():
            return []

        valid_e = face.Eids
        res_e = check_common_elements(valid_e, vert.neighboring_Eids)
        vid_bc = set()
        for eid in res_e:
            edge = self.mesh.Edges[eid]
            vid_bc.update(edge.Vids)

        a = set(face.Vids) - vid_bc
        a = a.pop()
        vid_bc.remove(vid)
        b, c = list(vid_bc)

        embedded_tri_vids = [a, b, c]
        return embedded_tri_vids

    #     b
    #   /
    #  /  * bisection direction of a
    # a ------ c
    # def get_bisection_vector(self, vid_a, vid_b, vid_c):
    #     a = self.mesh.Vertices[vid_a].xyz()
    #     b = self.mesh.Vertices[vid_b].xyz()
    #     c = self.mesh.Vertices[vid_c].xyz()
    #
    #     a = np.array(a)
    #     b = np.array(b)
    #     c = np.array(c)
    #
    #     A = b - a
    #     B = c - a
    #     norm_A = np.linalg.norm(A)
    #     norm_B = np.linalg.norm(B)
    #     C = (norm_B * A) + (norm_A * B)
    #     return C

    def get_bisection_vector(self, vid_a, vid_b, vid_c):
        a = self.mesh.Vertices[vid_a].xyz()
        b = self.mesh.Vertices[vid_b].xyz()
        c = self.mesh.Vertices[vid_c].xyz()

        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        A = b - a
        B = c - a
        norm_A = np.linalg.norm(A)
        norm_B = np.linalg.norm(B)

        if norm_A == 0 or norm_B == 0:
            return np.array([np.nan, np.nan, np.nan])

        if (norm_B + norm_A) == 0:
            return np.array([np.nan, np.nan, np.nan])

        C = (norm_B * A) + (norm_A * B)
        C = C / (norm_B + norm_A)

        if np.linalg.norm(C) == 0:
            return np.array([np.nan, np.nan, np.nan])

        normal_C = C / np.linalg.norm(C)

        if len(normal_C) != 3:
            return np.array([np.nan, np.nan, np.nan])

        return normal_C

    def get_sum_vector(self, vid_a, vid_b, vid_c):
        a = self.mesh.Vertices[vid_a].xyz()
        b = self.mesh.Vertices[vid_b].xyz()
        c = self.mesh.Vertices[vid_c].xyz()

        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        A = b - a
        B = c - a

        C = A + B

        return C

    # --------------------------------------------------
    def detect_feature_vids(self):
        self.feature_vids = {}
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid]
            if not vert.is_boundary:
                continue
            valid_nvids = self.valid_neighbor_vids(vid)
            if set(valid_nvids) != set(vert.neighboring_Vids):
                self.feature_vids[vid] = valid_nvids

    def update_negative_corner(self):
        self.mesh.get_mesh_scaled_jacobian(True)
        hsj = self.mesh.hex_quality
        if hsj.min_jacobian >= 0:
            return

        go_smooth = True
        iter_count = 0
        while go_smooth and iter_count < 1:
            iter_count += 1
            self.update_negative_corner_worker()
            self.mesh.get_mesh_scaled_jacobian(True)
            hsj = self.mesh.hex_quality
            if hsj.min_jacobian >= 0:
                go_smooth = False

    def update_negative_corner_worker(self):
        # self.mesh.get_mesh_scaled_jacobian(True)
        hsj = self.mesh.hex_quality
        check_vids = set()
        for cc in hsj.corner_res:
            sj = hsj.corner_res[cc]["sj"]
            cid = hsj.corner_res[cc]["cid"]
            corner_vids = hsj.corner_res[cc]["corner"]
            if sj >= 0:
                continue
            # check_vids.add(corner_vids[0])
            vert = self.mesh.Vertices[corner_vids[0]]
            check_vids.add(corner_vids[0])
            # check_vids.update(vert.neighboring_Vids)

        for vid in check_vids:
            new_xyz = self.bisection_smooth(vid, project_to_surface=False, hex_only=True)
            self.mesh.Vertices[vid].update_xyz(new_xyz)
