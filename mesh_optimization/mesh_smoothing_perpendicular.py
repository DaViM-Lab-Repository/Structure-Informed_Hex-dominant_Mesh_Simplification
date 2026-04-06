import numpy as np
from mesh_optimization.mesh_smoothing_bisection import MeshBisectionSmoothing
from mesh_structure.mesh_common import check_common_elements


class MeshPerpendicularSmoothing(MeshBisectionSmoothing):
    def __init__(self, mesh):
        MeshBisectionSmoothing.__init__(self, mesh)

    def volume_smooth(self, lambda_factor):
        self.init_embedded_info()
        self.movable_vids = set()
        # calculate all bisection position
        for vid in self.mesh.Vertices:
            self.calculate_all_perpendicular_position(vid)

        # new_vert_xyz = []
        old_vert_xyz = []
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid]
            old_vert_xyz.append(vert.xyz())

        self.bisection_smooth_not_bnd()
        self.bisection_smooth_bnd()

        # energy
        mesh_energy = 0
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid].xyz()
            v = np.array(vert) - np.array(old_vert_xyz[vid])
            distance = np.linalg.norm(v)
            mesh_energy += (distance * distance)
        print(f"Volume Energy = {mesh_energy}")
        return mesh_energy

    def calculate_all_perpendicular_position(self, vid):
        # if vid in self.feature_vids:
        #     return []
        for eid in self.smooth_vids_map[vid]:
            pair_vid_dict = self.smooth_vids_map[vid][eid]
            for pair_id in pair_vid_dict:
                candidate_vids = pair_vid_dict[pair_id]["vids"]
                if len(candidate_vids) != 3:
                    continue
                bp = self.calculate_embedded_perpendicular_position(vid, eid, candidate_vids)
                self.smooth_vids_map[vid][eid][pair_id]["position"] = bp
                self.movable_vids.add(vid)

    def calculate_embedded_perpendicular_position(self, vid, eid, embedded_tri_vids):
        edge = self.mesh.Edges[eid]
        a = vid
        for v in edge.Vids:
            if v != a:
                a = v
                break
        b, c = embedded_tri_vids - {a, vid}

        if vid in self.feature_vids:
            both_bnd = self.mesh.Vertices[b].is_boundary and self.mesh.Vertices[c].is_boundary
            if not both_bnd:
                return np.array([])

            valid_neighbors = self.feature_vids[vid]
            if check_common_elements([b, c], valid_neighbors) != {b, c}:
                return np.array([])

        pp = self.get_perpendicular_position(a, b, c)
        return pp

    def get_perpendicular_position(self, vid_a, vid_b, vid_c):
        a = self.mesh.Vertices[vid_a].xyz()
        b = self.mesh.Vertices[vid_b].xyz()
        c = self.mesh.Vertices[vid_c].xyz()

        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        #    a
        #   /
        #  /
        # b --(x)--> c
        A = a - b
        B = c - b
        direction = B / np.linalg.norm(B)
        magnitude = np.dot(A, B) / np.linalg.norm(B)
        # b --> a'
        BX = direction * magnitude
        new_p = BX + b
        print("--------------------- check perpendicular position")
        print(A)
        print(B)
        print(BX)
        print(new_p)
        return new_p

