'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-09 17:38:43
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-09 17:38:44
FilePath: mesh_analysis/parallel_edge_complexity_analysis.py
'''
from mesh_structure.mesh_common import check_common_elements
from mesh_modifier.modifier_common import ModifierCommon


class ParallelEdgeComplexityAnalysis(ModifierCommon):
    def __init__(self, mesh, ref_surface_projector, target_edge_len):
        ModifierCommon.__init__(self, mesh, ref_surface_projector, target_edge_len)
        self.edge_scope = set()
        self.hot_edges = set()

    def set_edge_scope(self, edge_scope):
        self.edge_scope = set(edge_scope)

    # hot edges means edges in the edge scope,
    # each edge in a group should not neighbor with same edge
    def set_hot_edges(self, hot_edges):
        self.hot_edges = set(hot_edges)

    # edges in same parallel group should not have any neighbor relations
    # also can not touch same hot edges
    # only consider internal edges
    def group_parallel_edges(self, eid, visited_edges):
        touched_hot_edges = set()
        edge_group = set()
        visited_edges = visited_edges
        eid_stack = [eid]
        while eid_stack:
            e = eid_stack.pop()
            if e in visited_edges:
                continue
            visited_edges.add(e)

            if not self.is_edge_collapsible(e):
                continue

            edge = self.mesh.Edges[e]

            double_touch_hot_edges = check_common_elements(edge.neighboring_Eids, touched_hot_edges)
            neighbor_with_edge_in_group = check_common_elements(edge.neighboring_Eids, edge_group)
            if double_touch_hot_edges or neighbor_with_edge_in_group:
                continue

            hot_edges = check_common_elements(edge.neighboring_Eids, self.hot_edges)
            touched_hot_edges.update(hot_edges)
            edge_group.add(e)

            other_parallel = check_common_elements(edge.parallels, self.edge_scope)
            eid_stack.extend(other_parallel)
        return edge_group, touched_hot_edges

    def get_all_edge_groups(self):
        if not self.edge_scope:
            self.set_edge_scope(self.mesh.Edges)
        edge_groups = []
        visited_edges = set()
        for eid in self.edge_scope:
            if eid in visited_edges:
                continue
            edge_group, t_edge = self.group_parallel_edges(eid, visited_edges)
            if len(edge_group) == 0:
                continue
            visited_edges.update(edge_group)
            edge_groups.append(edge_group)
        return edge_groups






