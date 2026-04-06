import igl
from scipy.spatial import cKDTree
import numpy as np
from copy import deepcopy
from mesh_analysis.mesh_face_orientation import MeshFaceOrientation
import trimesh
from mesh_structure.mesh_common import convert_bnd_faces_to_tri_faces

def find_closest_point(a, b, c):
    # Calculate distances from c to both points
    if len(a) == 0:
        dist_a = np.inf
    else:
        dist_a = np.linalg.norm(c - a)  # distance from c to a
    if len(b) == 0:
        dist_b = np.inf
    else:
        dist_b = np.linalg.norm(c - b)  # distance from c to b

    # Return the closer point
    return a if dist_a <= dist_b else b

class FindClosedPointOnRef(MeshFaceOrientation):
    def __init__(self, ref_mesh, make_mesh_copy=True):
        if make_mesh_copy:
            self.ref_mesh = deepcopy(ref_mesh)
        else:
            self.ref_mesh = ref_mesh
        self.ref_tri_mesh = None
        MeshFaceOrientation.__init__(self, self.ref_mesh, make_mesh_copy=False)
        self.ref_tri_faces = []
        self.ref_vert_xyz = deepcopy(ref_mesh.get_vertex_list())
        self.bnd_vert_map = {} # for kd tree
        self.average_distance = -1
        self.kdtree = None
        self.convert_to_tri_faces()
        self.detect_sharp_vertex(force_update=True)

    def convert_to_tri_faces(self):
        self.ref_tri_faces = convert_bnd_faces_to_tri_faces(self.ref_mesh)
        self.ref_tri_mesh = trimesh.Trimesh(vertices=self.ref_vert_xyz, faces=self.ref_tri_faces)
        # self.ref_tri_mesh.fix_normals()
        return self.ref_tri_faces

    def find_closed_face_on_ref(self, points):
        if len(self.ref_tri_faces) == 0:
            self.convert_to_tri_faces()
        # Args:
        #       P: (  # P, 3) Query points
        #       V: (  # V, 3) Mesh vertices
        #       F: (  # F, 3) Triangle faces
        P = np.asarray(points, dtype=np.float64)
        V = np.asarray(self.ref_vert_xyz, dtype=np.float64)
        F = np.asarray(self.ref_tri_faces)
        sqrD, I, C = igl.point_mesh_squared_distance(P, V, F)
        # print(sqrD, I, C)
        # I face index
        # C closest point xyz
        return I, C

    def find_intersection_on_ref_with_normal(self, point, normal):
        P = np.asarray(point, dtype=np.float64)
        N = np.asarray(normal, dtype=np.float64)
        # opposite_normal
        N_op = -N

        locations, index_ray, index_tri = self.ref_tri_mesh.ray.intersects_location(
            ray_origins=[P],
            ray_directions=[N],
            multiple_hits=False
        )
        locations = locations[0] if len(locations) > 0 else locations

        locations_op, index_ray_op, index_tri_op = self.ref_tri_mesh.ray.intersects_location(
            ray_origins=[P],
            ray_directions=[N_op],
            multiple_hits=False
        )
        locations_op = locations_op[0] if len(locations_op) > 0 else locations_op

        closest_point = find_closest_point(locations, locations_op, point)
        # print("------")
        # print(f"closest_point : {closest_point}")
        # print(index_tri)
        # print(index_tri_op)
        if len(closest_point) == 0:
            Is, Cs = self.find_closed_face_on_ref([point])
            return Is, Cs

        index_tri = index_tri[0] if closest_point is locations else index_tri_op[0]
        return index_tri, closest_point

    def find_closed_point_on_ref(self, point):
        # if self.kdtree is None and len(self.bnd_vert_map) == 0:
        if (self.kdtree is None) or (len(self.bnd_vert_map) == 0) or (self.kdtree.n != len(self.bnd_vert_map)):
            self.average_distance = self.ref_mesh.get_average_edge_length()
            bnd_vert_list = []
            self.bnd_vert_map = {}
            for i, vert in self.ref_mesh.Vertices.items():
                if vert.is_boundary:
                    self.bnd_vert_map[len(bnd_vert_list)] = i
                    bnd_vert_list.append(vert.xyz())
            self.kdtree = cKDTree(bnd_vert_list)
        # Get diagonal distance of bounding box
        diag = np.linalg.norm(self.kdtree.maxes - self.kdtree.mins)
        safe_diag = diag / 2
        distance, index = self.kdtree.query(point, distance_upper_bound=safe_diag)
        # if kdtree could not find the nearest point
        # return the point
        if index not in self.bnd_vert_map:
            return -1
        return self.bnd_vert_map[index]

    # def get_vid_type_from_ref(self, vert_position):
    #     # return
    #     # 2 is corner
    #     # 1 is edge
    #     # 0 is surface
    #     ref_vid = self.find_closed_point_on_ref(vert_position)
    #     if ref_vid == -1:
    #         return 0
    #     ref_vert = self.ref_mesh.Vertices[ref_vid]
    #     if len(ref_vert.sharp_vertex_moveable_eids) != 0:
    #         if len(ref_vert.sharp_vertex_moveable_eids) != 2:
    #             return 2
    #         else:
    #             return 1
    #     return 0
    #
    # def get_vid_moveable_neighbor_vert_xyz_on_ref(self, vert_position):
    #     ref_vid = self.find_closed_point_on_ref(vert_position)
    #     ref_vert = self.ref_mesh.Vertices[ref_vid]
    #     all_edges_start_end = []
    #     for eid in ref_vert.sharp_vertex_moveable_eids:
    #         edge = self.ref_mesh.Edges[eid]
    #         edge_end = edge.Vids[1] if edge.Vids[0] == ref_vid else edge.Vids[0]
    #         edge_start = self.ref_vert_xyz[ref_vid]
    #         edge_end = self.ref_vert_xyz[edge_end]
    #         all_edges_start_end.append((edge_start, edge_end))
    #     return all_edges_start_end

    # def check_with_nearby_rays(self, ray_origin, ray_direction, epsilon=1e-5):
    #     # Create slightly offset rays
    #     offsets = np.array([
    #         [0, 0, 0],
    #         [epsilon, 0, 0],
    #         [-epsilon, 0, 0],
    #         [0, epsilon, 0],
    #         [0, -epsilon, 0],
    #         [0, 0, epsilon],
    #         [0, 0, -epsilon]
    #     ])
    #
    #     nearby_origins = ray_origin + offsets
    #
    #     # Check intersections for all rays
    #     hits = []
    #     for origin in nearby_origins:
    #         locations, _, _ = self.ref_mesh.ray.intersects_location(
    #             ray_origins=[origin],
    #             ray_directions=[ray_direction]
    #         )
    #         hits.append(len(locations))
    #
    #     # If number of intersections varies among nearby rays,
    #     # the original ray might be tangential
    #     is_likely_tangential = len(set(hits)) > 1
    #     return is_likely_tangential