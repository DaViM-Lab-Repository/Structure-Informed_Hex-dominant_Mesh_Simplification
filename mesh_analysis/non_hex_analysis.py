from mesh_analysis.edge_validation_filer import EdgeValidationFiler
from tqdm import tqdm

class NonHexAnalysis(object):
    def __init__(self, mesh):
        self.mesh = mesh
        self.non_hex_cids = self.mesh.get_non_hexa_cell_id_list()
        self.edge_scores = dict()
        self.cid_and_ranked_edges = dict()
        self.eid_collapse_groups = dict()

    def rank_edges_in_each_non_hex_cells(self):
        self.cid_and_ranked_edges = dict()
        for cid in tqdm(self.non_hex_cids, desc="ranking edges in cell"):
            cid_ranked_edge = self.rank_non_hex_cell_edges(cid)
            self.cid_and_ranked_edges[cid] = cid_ranked_edge
        return self.cid_and_ranked_edges

    def rank_edges_in_given_non_hex_cells(self, cids):
        self.cid_and_ranked_edges = dict()
        for cid in tqdm(cids, desc="ranking edges in cell"):
            cid_ranked_edge = self.rank_non_hex_cell_edges(cid)
            self.cid_and_ranked_edges[cid] = cid_ranked_edge
        return self.cid_and_ranked_edges

    def get_non_hex_eids(self):
        non_hex_eids = set()
        for cid in self.non_hex_cids:
            cell = self.mesh.Cells[cid]
            non_hex_eids.update(cell.Eids)
        return non_hex_eids

    def calculate_edge_score(self, eids):
        eid_scores = dict()
        eid_collapse_groups = dict()
        evf = EdgeValidationFiler(self.mesh,
                                  target_edge_len=self.mesh.get_average_edge_length())
        for eid in tqdm(eids, desc='Calculating edge score'):
            # the max_cos_change is the larger the better
            accepted_eid, min_cos = evf.check_edges([eid])
            if len(accepted_eid) == 0:
                continue
            eid_scores[eid] = min_cos
            eid_collapse_groups[eid] = evf.edge_collapse_groups[eid]
        self.edge_scores = eid_scores
        self.eid_collapse_groups = eid_collapse_groups
        return eid_scores, eid_collapse_groups

    def rank_non_hex_cell_edges(self, cid):
        if cid not in self.non_hex_cids:
            return {}
        cell = self.mesh.Cells[cid]
        eid_scores = {}
        for eid in cell.Eids:
            if eid not in self.edge_scores:
                continue
            eid_scores[eid] = self.edge_scores[eid]
        # ranking
        # from large to small
        # Optional. A Boolean. False will sort ascending, True will sort descending. Default is False
        ranked_items = sorted(eid_scores.items(), key=lambda x: x[1], reverse=True)
        cell_eids_scores = dict()
        # kv is edge and the edge score
        for i, kv in enumerate(ranked_items):
            cell_eids_scores[i] = kv
        return cell_eids_scores





