# this file is not been used
# move to find closest point on ref.py
from scipy.spatial import cKDTree


class CloseVertDetector:
    def __init__(self, mesh):
        self.mesh = mesh
        self.average_distance = self.mesh.get_average_edge_length()
        self.kdtree = None

    def create_kd_tree(self):
        vertices = self.mesh.get_vertex_list()
        self.kdtree = cKDTree(vertices)

    def find_close_vertex_pairs(self):
        self.create_kd_tree()
        threshold = 0.1 * self.average_distance
        print("Vertex pairs with distance less than", "{:.3f}".format(threshold))
        pairs = self.kdtree.query_pairs(threshold)
        print("Vertex pairs with distance less than", "{:.3f}".format(threshold), " ... done")
        return pairs

    def verify_vertex_pairs(self):
        pass
