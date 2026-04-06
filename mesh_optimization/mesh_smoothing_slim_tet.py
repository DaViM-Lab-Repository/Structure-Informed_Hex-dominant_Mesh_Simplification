"""
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-12-05 01:48:08
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-12-05 01:55:29
FilePath: mesh_optimization/mesh_smoothing_slim_tet.py
Description: 这是默认设置,可以在设置》工具》File Description中进行配置
"""
import igl
import numpy as np

class MeshSLIMSmoothing:
    def __init__(self):
        pass
    
    def cell_to_tet(self, cell_id):
        pass
    
    def cell_to_tets(self, cell_id):
        pass
    
    def cells_to_tets(self, cells):
        pass
    
    def smooth_mesh(self, mesh):
        v = mesh.Vertices
        t = self.cells_to_tets()
        
        # Identify corner vertices you want to modify
        corner_indices = [...]  # indices of corner vertices

        # Create boundary conditions
        b = np.array(corner_indices)
        bc = v[b].copy()

        # For each corner, adjust positions to create 90 degrees
        # Example for making a right angle at corner 0 between edges (0,1) and (0,2):
        bc[0] = [0, 0, 0]  # corner vertex
        bc[1] = [1, 0, 0]  # first edge end
        bc[2] = [0, 1, 0]  # second edge end

        # Run SLIM with these constraints
        v_new = igl.slim(
            v, t,
            b, bc,
            energy_type=igl.SLIM_ENERGY_TYPE_SYMMETRIC_DIRICHLET,
            optimization_type=igl.SLIM_OPT_TYPE_VOLUME
        )
    