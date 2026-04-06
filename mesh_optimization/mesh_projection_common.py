'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-12 23:33:57
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-12 23:33:58
FilePath: mesh_optimization/mesh_projection.py
'''
import numpy as np
from mesh_structure.mesh_common import cross


def is_point_on_edge(point, edge_start, edge_end, tolerance=1e-6):
    edge_vector = edge_end - edge_start
    point_vector = point - edge_start
    cross_product = cross(edge_vector, point_vector)
    return np.allclose(cross_product, 0, atol=tolerance)


def closest_point_on_triangle_plane(p, a, b, c):
    """
    Find the closest point on the plane defined by a triangle to a given point in 3D space.
    This point may be outside the triangle.

    Args:
        p (np.ndarray): The point to find the closest point to.
        a (np.ndarray): First vertex of the triangle.
        b (np.ndarray): Second vertex of the triangle.
        c (np.ndarray): Third vertex of the triangle.

    Returns:
        Tuple[np.ndarray, Tuple[float, float, float]]: A tuple containing:
            - The closest point on the plane defined by the triangle.
            - The barycentric coordinates of the closest point (can be outside [0,1] range).
    """

    # Compute the normal vector of the triangle plane
    normal = cross(b - a, c - a)
    normal = normal / np.linalg.norm(normal)

    # Compute the distance from point p to the plane
    d = np.dot(normal, a - p)

    # Project p onto the plane
    projected_p = p + d * normal

    # Compute barycentric coordinates
    v0 = b - a
    v1 = c - a
    v2 = projected_p - a

    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)

    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w

    # Clamp barycentric coordinates to [0, 1]
    def clamp(x, min_val=0, max_val=1):
        return max(min_val, min(x, max_val))

    u = clamp(u)
    v = clamp(v)
    w = clamp(w)

    # Normalize barycentric coordinates
    total = u + v + w
    if total > 0:
        u, v, w = u / total, v / total, w / total

    # Recalculate the closest point using clamped barycentric coordinates
    closest_point = u * a + v * b + w * c

    return closest_point, (u, v, w)
    # return projected_p, (u, v, w)

def project_to_edge(edge_start, edge_end, point):
    edge_vec = edge_end - edge_start
    point_vec = point - edge_start
    edge_length_sq = np.dot(edge_vec, edge_vec)
    t = np.dot(point_vec, edge_vec) / edge_length_sq
    # t = max(0, min(1, t))  # Clamp t to [0, 1]
    t = max(0, t) # larger than 0
    return edge_start + t * edge_vec, t

# pp, t = project_to_edge(np.array([0, 0, 0]), np.array([1, 0, 0]), np.array([2, 2, 0]))
# print(pp, t)