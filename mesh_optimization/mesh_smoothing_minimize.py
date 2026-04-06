import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm


class MeshSmoothingMinimization:
    def __init__(self, mesh, selected_vids=[], epsilon=0.05):
        self.mesh = mesh
        if not selected_vids:
            self.selected_vids = range(len(self.mesh.Vertices))
        else:
            self.selected_vids = selected_vids
        self.epsilon = epsilon

    def jacobian_determinant_constraint(self, x):
        reshaped_verts = x.reshape(-1, 3)
        self.update_vertex(reshaped_verts)
        self.mesh.get_mesh_scaled_jacobian(update_flag=True)
        return self.mesh.hex_quality.min_jacobian - self.epsilon

    def jacobian_determinant(self, vertices):
        self.update_vertex(vertices)
        self.mesh.get_mesh_scaled_jacobian(update_flag=True)
        return self.mesh.hex_quality.average_jacobian - 1

    def average_edge_length(self, vertices):
        self.update_vertex(vertices)
        ave_length = self.mesh.get_average_edge_length()
        quality = 0
        for eid in self.mesh.Edges:
            quality += abs(self.mesh.get_edge_length(eid) - ave_length)
        return quality

    def composite_quality_metric(self, vertices):
        # return self.jacobian_determinant(vertices) + self.average_edge_length(vertices)
        return self.jacobian_determinant(vertices)

    def update_vertex(self, vertices):
        for i, vid in enumerate(self.selected_vids):
            self.mesh.Vertices[vid].update_xyz(vertices[i])

    def get_constraints(self):
        constraints = [
            {'type': 'ineq', 'fun': self.jacobian_determinant_constraint}
        ]
        return constraints

    def objective(self, x):
        reshaped_verts = x.reshape(-1, 3)
        res = self.composite_quality_metric(reshaped_verts)
        return res

    def optimize(self, max_iter=10):
        cons = self.get_constraints()

        all_vert = []
        for vid in self.selected_vids:
            coord = self.mesh.Vertices[vid].xyz()
            all_vert.append(coord)

        x0 = np.array(all_vert).flatten()
        res_success = False
        for _ in tqdm(range(max_iter)):
            res = minimize(self.objective, x0, method='SLSQP', constraints=cons)
            if res.success:
                res_success = True
                break
            x0 = res.x

        if res_success:
            reshaped_verts = res.x.reshape(-1, 3)
            # print(all_vert)
            # print(reshaped_verts)
            self.update_vertex(reshaped_verts)

        print(f"Optimization Result : {res_success}")
