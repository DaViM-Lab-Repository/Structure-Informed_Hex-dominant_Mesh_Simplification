'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-29 23:53:56
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-29 23:53:56
FilePath: mesh_modifier/sheet_fixer.py
'''
import numpy as np

from structure_analysis.parallel_entity_ranking import ParallelEntityRanking

class SheetFixer(ParallelEntityRanking):
    def __init__(self, mesh, split_sheets=True, build_flag=False):
        ParallelEntityRanking.__init__(self, mesh, split_sheets, build_flag)

    def imperfect_sheet(self):
        if len(self.sheet_objs):
            self.build()

        for sheet in self.sheet_objs:
            self.fix_sheet(sheet)

            # try to check sheet

    def fix_sheet(self, sheet):
        hm_dis = self.calculate_sheet_to_identity_distance(sheet.sheet_id)
        if hm_dis == 0:
            return
        l, m_data = self.create_edge_matrix_for_sheet(sheet.sheet_id,
                                                      add_group=False,
                                                      add_sheet=False,
                                                      with_score=False,
                                                      with_sheet_parallel=True)

        entity_adj = {n : set() for n in l}
        for line in m_data[0]:
            connected_edges = np.array(line)
            mask = connected_edges == 1
            edges = np.array(l)[mask]
            if len(edges) <= 1:
                continue
            for e in edges:
                entity_adj[e].update(edges)



