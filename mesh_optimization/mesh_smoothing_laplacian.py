import numpy as np
from mesh_modifier.modifier_common import ModifierCommon
from copy import deepcopy

class MeshSmoothing(ModifierCommon):
    def __init__(self, mesh, ref_surface_projector, target_edge_len=-1):
        copy_mesh = deepcopy(mesh)
        ModifierCommon.__init__(self, copy_mesh, ref_surface_projector,
                                target_edge_len, deep_copy_flag=False)
        self.mesh.mark_boundary_elements()
        self.detect_sharp_vertex()
        self.detect_sharp_edges()
        self.last_energy = 1e10

    def run(self, iters=10, eps=0.01, lambda_factor=0.5):
        print(f"smoothing ... iters : {iters} - epsilon : {eps} - "
              f"lambda factor : : {lambda_factor}")
        converged = False
        self.last_energy = 1e10
        iteration = 0
        while (not converged) and (iteration <= iters):
            current = self.volume_smooth(lambda_factor)
            # converged = (abs(current - last_energy) / last_energy) < eps
            converged = (abs(current - self.last_energy) / self.target_edge_len) < eps
            self.last_energy = current
            print(f"smoothing ... iter = {iteration} - converged energy : {converged}")
            iteration += 1
        return self.mesh

    def volume_smooth(self, lambda_factor):
        new_vert_xyz = []
        old_vert_xyz = []
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid]
            old_vert_xyz.append(vert.xyz())

        for vid, vert in self.mesh.Vertices.items():
            # bnd vert need do projection
            new_xyz = self.laplace_smooth(vid)
            new_vert_xyz.append(new_xyz)

        for vid in self.mesh.Vertices:
            # if vid == 1507:
            #     print("asdfasdfasdfasdfs")
            #     print(new_vert_xyz[vid])
            #     print(old_vert_xyz[vid])
            #     print(old_vert_xyz[vid] + (lambda_factor * v))
            #     v = np.array(new_vert_xyz[vid]) - np.array(old_vert_xyz[vid])
            #     print("asdfasdfasdfasdfs")
            v = np.array(new_vert_xyz[vid]) - np.array(old_vert_xyz[vid])
            new_v = old_vert_xyz[vid] + (lambda_factor * v)
            new_xyz, res = self.project_to_surface(vid, new_v)
            self.mesh.Vertices[vid].update_xyz(new_xyz)

        # energy
        mesh_energy = 0
        for vid in self.mesh.Vertices:
            vert = self.mesh.Vertices[vid].xyz()
            v = np.array(vert) - np.array(old_vert_xyz[vid])
            distance = np.linalg.norm(v)
            mesh_energy += (distance * distance)
        print(f"Volume Energy = {mesh_energy}")

        if mesh_energy > self.last_energy:
            for vid in self.mesh.Vertices:
                vert = self.mesh.Vertices[vid]
                vert.update_xyz(old_vert_xyz[vid])

        return mesh_energy

    def laplace_smooth(self, vid):
        all_neighbor_verts = []
        # vert = self.mesh.Vertices[vid]
        # nvids = self.valid_neighbor_vids(vid)
        nvids = self.valid_neighbor_vids_one_ring_cells(vid)
        count = len(nvids)
        if count == 0:
            return np.array(self.mesh.Vertices[vid].xyz())
        for nvid in nvids:
            n_vert = self.mesh.Vertices[nvid]
            all_neighbor_verts.append(n_vert.xyz())
            # new_vertex_xyz += np.array(n_vert.xyz())
        new_xyz = np.mean(np.array(all_neighbor_verts), axis=0)
        # self.mesh.Vertices[vid].update_xyz(new_xyz)
        # new_xyz, res = self.project_to_surface(vid, new_xyz)
        return new_xyz
