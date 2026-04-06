# https://github.com/libigl/libigl/blob/main/tutorial/709_SLIM/main.cpp
import copy

import igl
import numpy as np


# https://github.com/libigl/libigl-python-bindings/blob/main/tests/test_basic.py

# def test_slim(self):
#     v, f, _ = igl.read_off(os.path.join(self.test_data_path, "camelhead.off"))
#     b = igl.boundary_loop(f)
#     thetas = np.linspace(0, 2 * np.pi, len(b))[:, np.newaxis]
#     bc = np.concatenate([np.cos(thetas), np.sin(
#         thetas), np.zeros_like(thetas)], axis=1)
#     uv_initial_guess = igl.harmonic(v, f, b, bc, 1)
#
#     slim = igl.SLIM(
#         v, f, uv_initial_guess[:, :2], b, bc[:, :2], igl.SLIM_ENERGY_TYPE_ARAP, 0.0)
#     slim.solve(1)
#     v2 = slim.vertices()
#     self.assertEqual(v2.shape[0], v.shape[0])
#     self.assertTrue(v2.flags.c_contiguous)

#  Compute necessary information to start using SLIM
#  
#  @param[in] V           #V by 3 list of mesh vertex positions
#  @param[in] F           #F by 3/3 list of mesh faces (triangles/tets)
#  @param[in] V_init      #V by 3 list of initial mesh vertex positions
#  @param[in,out] data        Precomputation data structure
#  @param[in] slim_energy Energy to minimize
#  @param[in] b           list of boundary indices into V
#  @param[in] bc          #b by dim list of boundary conditions
#  @param[in] soft_p      Soft penalty factor (can be zero)

#
# (Eigen::MatrixXd &v, Eigen::MatrixXi &f, Eigen::MatrixXd &v_init,
#                        Eigen::VectorXi &b, Eigen::MatrixXd &bc,
#                        int energy_type, double soft_penalty)
#

def test_slim(v, f, boundary_vids):
    print("running slim for tetrahedron mesh ...")
    # v, f, _ = igl.read_off(os.path.join(self.test_data_path, "camelhead.off"))
    # b = igl.boundary_loop(f)
    # boundary_vids = []
    # b = [v[vid] for vid in boundary_vids]
    print(f'the mesh contain {len(boundary_vids)} boundary vertices')
    b = boundary_vids
    print(f'set {len(b)} boundary vertices')
    thetas = np.linspace(0, 2 * np.pi, len(b))[:, np.newaxis]
    # bc = np.concatenate([np.cos(thetas), np.sin(
    #     thetas), np.zeros_like(thetas)], axis=1)
    # bc = np.random.rand(len(thetas), 3)
    bc = [np.array(v[vid]) for vid in b]

    for vid in b[:20]:
        v[vid] = np.array(v[vid]) * (1 + np.random.rand(3))

    # print(bc)

    input_v = copy.deepcopy(v)

    for i in range(500):
        v_init = copy.deepcopy(v)

        slim = igl.SLIM(
            input_v, f, v_init, b, bc, igl.SLIM_ENERGY_TYPE_SYMMETRIC_DIRICHLET, 1e5)
        slim.solve(1)
        v2 = slim.vertices()
        input_v = v2

    print(input_v.shape[0])
    # self.assertEqual(v2.shape[0], v.shape[0])
    # self.assertTrue(v2.flags.c_contiguous)
    print("running slim for tetrahedron mesh ... done")
    # print(v2)
    return input_v
