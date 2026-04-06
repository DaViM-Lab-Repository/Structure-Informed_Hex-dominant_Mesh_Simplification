from mesh_analysis.mesh_edge_matrix_analysis import EdgeMatrixAnalysis
import numpy as np
import random
from mesh_structure.mesh_common import check_common_elements, sort_dict
from collections import OrderedDict
from mesh_modifier.merge_sandbox import SandboxMerger
from mesh_modifier.modifier_common import vmesh_worker, get_sandbox_score

def hamming_distance_to_identity(matrix):
    n = matrix.shape[0]
    identity = np.eye(n, dtype=int)

    # Calculate Hamming distance
    distance = np.sum(matrix != identity)

    # Normalize by the total number of elements
    if n == 0:
        normalized_distance = np.nan
    else:
        normalized_distance = distance / (n * n)

    return distance, normalized_distance

def manhattan_distance_to_identity(matrix):
    n = matrix.shape[0]
    identity = np.eye(n, dtype=int)

    # Calculate manhattan distance
    distance = np.sum(np.abs(matrix - identity))

    # Normalize by the total number of elements
    if n == 0:
        normalized_distance = np.nan
    else:
        normalized_distance = distance / (n * n)

    return distance, normalized_distance

# currently only been used for sheet ranking
# local edge and local edge group ranking are in local edge analyzer
class ParallelEntityRanking(EdgeMatrixAnalysis):
    def __init__(self, mesh, split_sheets=True, build_flag=False):
        EdgeMatrixAnalysis.__init__(self, mesh, split_sheets, build_flag)
        self.sheet_info = {}
    
    def calculate_sheet_to_identity_distance(self, sheet_id, hamming=True, manhattan=True):
        if len(self.sheet_objs) == 0:
            self.build_sheets()

        if sheet_id >= len(self.sheet_objs):
            return -1

        if not check_common_elements(self.sheet_objs[sheet_id].parallel_eids, self.non_hex_eids):
            return -1

        if hamming:
            l, m_data = self.create_edge_matrix_for_sheet(sheet_id,
                                                          add_group=False,
                                                          add_sheet=False,
                                                          with_score=False,
                                                          with_sheet_parallel=True)


            hm_dis = hamming_distance_to_identity(np.array(m_data[1]))
            print(f"sheet {sheet_id} hamming distance is {hm_dis}")

            if hm_dis[0] != 0:
                return -1

        if manhattan:
            l, m_data = self.create_edge_matrix_for_sheet(sheet_id,
                                                          add_group=False,
                                                          add_sheet=False,
                                                          with_score=True,
                                                          with_sheet_parallel=True)
            # mh_dis = manhattan_distance_to_identity(np.array(m_data[1]))
            # print(f"sheet {sheet_id} manhattan distance is {mh_dis}")
            # return 1 - (mh_dis[0] / len(m_data[0]))
            # change to use max edge score in the sub-structure for ranking
            # the largher the better
            main_diag_min = np.diag(np.array(m_data[1])).min()
            return main_diag_min
            # return math.radians(30) - np.max(np.array(m_data[1]))
        return -1


    def get_candidate_sheet_ids(self):
        score_dict = self.sheet_ranking()
        if len(score_dict) == 0:
            return []
        # valid sheets
        sids = []
        for rank_sc in score_dict:
            if rank_sc[1] <= 0:
                continue
            sids.append(rank_sc[0])
        return sids

    def get_random_sheet_ids(self):
        score_dict = self.sheet_ranking()
        if len(score_dict) == 0:
            return []
        # valid sheets
        random_select = random.choice(score_dict)
        sids = [random_select[0]]
        return sids

    # new sheet ranking function
    def sheet_ranking(self):
        print("ranking sheets ... ")
        self.sheet_info = {}

        sheet_score_dict = OrderedDict()
        vmesh = SandboxMerger(self.mesh)
        for sheet in self.sheet_objs:
            score = 0
            if sheet.non_hex_bnd_ratio == 0:
                continue
            matrix_score = self.calculate_sheet_to_identity_distance(sheet.sheet_id)
            if matrix_score == -1:
                continue
            score += matrix_score
            # this value can be directly get after merge the sheet
            score += self.check_sheet_in_sandbox(sheet.sheet_id, vmesh)
            # to improve performance,
            # add following filter condition
            if score < 0:
                continue
            sheet_score_dict[sheet.sheet_id] = score
        print("ranking sheets dict ")
        ranked_score_dict = sort_dict(sheet_score_dict)
        print("ranking sheets ... done")
        return ranked_score_dict

    def check_sheet_in_sandbox(self, sheet_id, vmesh):
        sheet = self.sheet_objs[sheet_id]
        # sheet element info
        eids = sheet.parallel_eids
        non_hex_cids = sheet.non_hexa_cids
        sheet_info = vmesh_worker(vmesh, eids, non_hex_cids, sheet_id)

        self.sheet_info[sheet_id] = sheet_info
        return get_sandbox_score(sheet_info)