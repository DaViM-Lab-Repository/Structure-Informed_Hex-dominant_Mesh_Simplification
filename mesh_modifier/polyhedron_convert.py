# convert polyhedra to tetraheral
# and convert it back
from tqdm import tqdm
from mesh_structure.mesh_common import check_common_elements

class PolyhedronConverter:
    def __init__(self, mesh):
        self.mesh = mesh
        self.vertex_xyz = [mesh.Vertices[v].xyz() for v in mesh.Vertices]
        self.centroid_ids = []
        # self.edges = []
        self.tri_faces = []
        self.tet_cells = []
        self.boundary_vids = []
        # assume optimizer does not change element index

    def convert_all_cells_to_tetrahedron(self):
        print("converting all cells to tetrahedron ...")
        self.get_boundary_vids()
        for cid, cell in tqdm(self.mesh.Cells.items()):
            if cell.is_hexa():
                self.convert_hex_to_tetrahedron(cell)
            else:
                self.convert_other_cell_to_tetrahedron(cell)
        print("converting all cells to tetrahedron ... done")

    def convert_hex_to_tetrahedron(self, cell_obj):
        vids = cell_obj.Vids
        for vid in vids:
            vert = self.mesh.Vertices[vid]
            eids = check_common_elements(vert.neighboring_Eids, cell_obj.Eids)
            tet = set()
            for eid in eids:
                edge = self.mesh.Edges[eid]
                tet.update(edge.Vids)
            if len(tet) != 4:
                print(f'generated a tet cell but only contain {len(tet)} vertices ... ')
            self.tet_cells.append(list(tet))

    def convert_other_cell_to_tetrahedron(self, cell_obj):
        vids = cell_obj.Vids
        centroid_xyz, centroid_id = self.centroid_of_polyhedron(vids)
        # build new tet
        fids = cell_obj.Fids
        for fid in fids:
            tri_faces = self.triangulate_face(fid)
            for f_vids in tri_faces:
                self.tet_cells.append([f_vids[0], f_vids[1],
                                       f_vids[2], centroid_id])

    def centroid_of_polyhedron(self, vids):
        x, y, z, count = 0, 0, 0, 0
        for vid in vids:
            xyz = self.vertex_xyz[vid]
            x += xyz[0]
            y += xyz[1]
            z += xyz[2]
            count += 1

        centroid_id = len(self.vertex_xyz)
        self.centroid_ids.append(centroid_id)
        centroid_xyz = [x / count, y / count, z / count]
        self.vertex_xyz.append(centroid_xyz)
        return centroid_xyz, centroid_id

    # Need to triangulate face
    def triangulate_face(self, fid):
        face = self.mesh.Faces[fid]
        if len(face.Vids) <= 3:
            return [face.Vids]
        """Split non-triangular face into triangles."""
        v0 = face.Vids[0]
        triangles = []
        for i in range(1, len(face.Vids) - 1):
            triangles.append([v0, face.Vids[i], face.Vids[i + 1]])
        return triangles

    def convert_tet_cell_to_faces(self):
        exist_tri = []
        for tet in self.tet_cells:
            tet_faces = [
                [0, 1, 2],
                [0, 1, 3],
                [0, 2, 3],
                [1, 2, 3]
            ]
            for fi in tet_faces:
                tri_face = [tet[i] for i in fi]
                if set(tri_face) in exist_tri:
                    continue
                exist_tri.append(set(tri_face))
                self.tri_faces.append(tri_face)

    def get_boundary_vids(self):
        for v in self.mesh.Vertices:
            if self.mesh.Vertices[v].is_boundary:
                self.boundary_vids.append(v)
        return self.boundary_vids
