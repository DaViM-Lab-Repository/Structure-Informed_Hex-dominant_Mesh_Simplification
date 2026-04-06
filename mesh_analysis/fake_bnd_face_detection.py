from mesh_structure.mesh_common import convert_bnd_faces_to_tri_faces
import trimesh
import numpy as np
from mesh_analysis.mesh_face_orientation import MeshFaceOrientation

class FakeBndElementDetector:
    def __init__(self, mesh):
        self.mesh = mesh

        self.mesh_face_orientation = MeshFaceOrientation(self.mesh, make_mesh_copy=False)
        self.mesh_face_orientation.update_all_face_orientations()

        self.ref_tri_faces = convert_bnd_faces_to_tri_faces(self.mesh, init_step=True)
        self.vertex_xyz = self.mesh.get_vertex_list()
        self.ref_tri_mesh = trimesh.Trimesh(vertices=self.vertex_xyz, faces=self.ref_tri_faces, process=False)
        self.ref_tri_mesh.fix_normals()

    def check_vertex_intersection_num(self, point, normal):
        P = np.asarray(point, dtype=np.float64)
        N = np.asarray(normal, dtype=np.float64)

        locations, index_ray, index_tri = self.ref_tri_mesh.ray.intersects_location(
            ray_origins=[P],
            ray_directions=[N],
            multiple_hits=True
        )
        cleaned_locations = []
        for loc in locations:
            if np.all(np.isclose(loc, point)):
                continue
            cleaned_locations.append(loc)
        # adjust bnd vert intersect with itself
        return len(cleaned_locations)

    def get_invalid_faces(self):
        boundary_fids = self.mesh.mark_boundary_faces()
        bnd_fids, tmp_bnd_fids = self.mesh.remove_bnd_fids_traversal_edge(boundary_fids)
        bnd_fids, tmp_bnd_fids_2 = self.mesh.remove_bnd_fids_no_cell_between(bnd_fids)
        # tmp_bnd_fids.update(tmp_bnd_fids_2)
        # tmp_bnd_fids are the fids that have problem
        return boundary_fids, tmp_bnd_fids, tmp_bnd_fids_2

    def check_bnd_vertex(self, problematic_bnd_fids):
        # boundary_fids, problematic_bnd_fids = self.get_invalid_faces()
        tmp_vids = set()
        for fid in problematic_bnd_fids:
            face = self.mesh.Faces[fid]
            tmp_vids.update(face.Vids)
        # check vertex is bnd or not
        vert_intersection_num = {-1 : set(), 0 : set(), 1 : set(), 2 : set()}
        for vid in tmp_vids:
            # Get vertex normals for these vertices
            # vert_normal = self.ref_tri_mesh.vertex_normals[vid]
            self.mesh.Vertices[vid].is_boundary = True
            res, vert_normal = self.mesh_face_orientation.bnd_normal_on_vert(vid)
            num_intersection = self.check_vertex_intersection_num(self.vertex_xyz[vid], vert_normal)
            if np.all(np.isclose(vert_normal, [0, 0, 0])):
                num_intersection = -1
            if num_intersection < 0:
                vert_intersection_num[num_intersection].add(vid)
            elif num_intersection == 0:
                vert_intersection_num[num_intersection].add(vid)
            elif num_intersection%2 == 0:
                vert_intersection_num[2].add(vid)
            else:
                vert_intersection_num[1].add(vid)
            # print(f"vert id : {vid} - normal: {vert_normal}")
            # print(num_intersection)
        return vert_intersection_num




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