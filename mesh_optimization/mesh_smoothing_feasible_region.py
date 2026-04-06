import numpy as np
from scipy.optimize import linprog
from tqdm import tqdm
from mesh_structure.mesh_common import cross


def calculate_plane(vertices):
    v1, v2, v3 = vertices[0], vertices[1], vertices[2]
    normal = cross(v2 - v1, v3 - v1)
    normal = normal / np.linalg.norm(normal)  # Normalize
    d = -np.dot(normal, v1)
    return np.append(normal, d)


# def ensure_outward_normal(v0, v1, v2, v3, invert_flag=False):
#     normal = cross(v2 - v1, v3 - v1)
#     if invert_flag:
#         if np.dot(normal, v0 - v1) < 0:
#             return v1, v2, v3
#         return v1, v3, v2  # Swap v2 and v3
#     else:
#         if np.dot(normal, v0 - v1) < 0:
#             return v1, v3, v2  # Swap v2 and v3
#         return v1, v2, v3


def setup_l1_distance_minimization(original_position):
    c = np.concatenate([np.ones(3), np.ones(3)])  # Coefficients for 6 variables
    A_eq = np.concatenate([np.eye(3), -np.eye(3)], axis=1)
    b_eq = original_position
    bounds = [(0, None)] * 6  # Non-negative bounds for all 6 variables

    return c, A_eq, b_eq, bounds


class VertexFeasibleRegion:
    def __init__(self, mesh):
        self.mesh = mesh
        self.corner_constraints = {}

    def calculate_feasible_region(self):

        vid_feasible_region = {}

        visited_vids = set()

        self.mesh.get_mesh_scaled_jacobian(update_flag=True)

        for corner_id in tqdm(self.mesh.hex_quality.corner_res):
            constraints = []
            average_position = np.zeros(3)
            corner = self.mesh.hex_quality.corner_res[corner_id]
            if corner["sj"] > 0:
                continue

            if corner["corner"][0] in visited_vids:
                continue
            visited_vids.add(corner["corner"][0])
            # find all corners of the vertex
            for corner_id2 in self.mesh.hex_quality.corner_res:
                corner2 = self.mesh.hex_quality.corner_res[corner_id2]
                if corner2["corner"][0] != corner["corner"][0]:
                    continue
                other_vids = corner2["corner"]
                cid = corner2["cid"]

                invert_flag = False if corner2["sj"] >= 0 else True
                ordered_vertices = self.ensure_outward_normal(other_vids,
                                                              cid,
                                                              invert_flag)

                average_position += np.average(ordered_vertices, axis=0)

                plane = calculate_plane(ordered_vertices)
                constraints.append(plane)

            self.corner_constraints[corner["corner"][0]] = constraints

            print(f"average position before avearge all : {average_position}")
            average_position = average_position/len(constraints)
            print(f"number of constraints: {len(constraints)}")

            # Convert constraints to format for linear programming
            A = np.array([plane[:3] for plane in constraints])
            b = np.array([plane[3] for plane in constraints])

            # Objective: minimize distance from original position
            c = average_position

            # Solve linear programming problem
            # find Aub @ x <= b_ub
            res = linprog(c, A_ub=-A, b_ub=b, method='highs')

            if res.success:
                vid_feasible_region[corner["corner"][0]] = res.x
        return vid_feasible_region

    def ensure_outward_normal(self, vids, cid, invert_flag=False):
        #
        cell = self.mesh.Cells[cid]
        corner_fid = 0
        for fid in cell.Fids:
            face = self.mesh.Faces[fid]
            if set(vids[:3]).issubset(set(face.Vids)):
                corner_fid = fid
                break
        #
        face = self.mesh.Faces[corner_fid]
        v0_index = face.Vids.index(vids[0])
        v1_index = face.Vids.index(vids[1])
        tmp = (v0_index + 1) % len(face.Vids)
        v0_v1 = False
        if tmp == v1_index:
            v0_v1 = True
        v1, v2, v3 = vids[1], vids[2], vids[3]
        other_vids = []
        if v0_v1:
            if invert_flag:
                other_vids = [v1, v3, v2]
            else:
                other_vids = [v1, v2, v3]
        else:
            if invert_flag:
                other_vids = [v1, v2, v3]
            else:
                other_vids = [v1, v3, v2]

        other_vertices = []
        for vid in other_vids:
            other_vertices.append(np.array(self.mesh.Vertices[vid].xyz()))
        return other_vertices



