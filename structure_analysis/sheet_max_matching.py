from mesh_structure.mesh_common import check_common_elements, reduce_id_groups
from tqdm import tqdm
import time


def get_all_parallel_in_cell(mesh, eid, cid):
    cell = mesh.Cells[cid]
    all_parallel_in_cell = set()
    if eid not in cell.Eids:
        return all_parallel_in_cell
    bfs = [eid]
    visited_eids = set()
    while bfs:
        eid = bfs.pop()
        if eid in visited_eids:
            continue
        all_parallel_in_cell.add(eid)
        visited_eids.add(eid)
        edge = mesh.Edges[eid]
        tmp_peids = check_common_elements(edge.parallels, cell.Eids)
        bfs.extend(tmp_peids)
    return all_parallel_in_cell

# parallel edge share with a parallel edge
# and two parallel edge share cells
# or two parallel edge's neighboring cell neighbor with each other
def neighbor_with_parallel_edge_set(mesh, parallel_eid, parallel_eids):
    in_set_eids = set()
    if not parallel_eids:
        return in_set_eids
    p_edge = mesh.Edges[parallel_eid]
    in_set_eids = check_common_elements(p_edge.neighboring_Eids, parallel_eids)
    return in_set_eids

# matching chain edge grouping
class MaximumMatchingFinder:
    def __init__(self, mesh, edge_scope, cell_scope):
        self.mesh = mesh
        # parallel edges
        self.parallel_edges = edge_scope
        self.cell_scope = cell_scope
        self.one_ring_cell_scope = set()
        # include all cells neighboring with parallel edges
        self.complete_edge_one_ring_cells()
        # sheet is built by connect hex cells
        self.connection_edges = set()
        # intersecting is also caused by hex
        # self.one_ring_cells_include_non_hex = set()
        # region edge
        self.region_edges = set()
        self.complete_region_edges()
        self.visited_eids = set()
        self.visited_cids = set()

    def complete_edge_one_ring_cells(self):
        self.one_ring_cell_scope = set()
        for eid in self.parallel_edges:
            edge = self.mesh.Edges[eid]
            ncids = edge.neighboring_Cids
            self.one_ring_cell_scope.update(ncids)

    # region edges only include the cell edges from input
    def complete_region_edges(self):
        self.region_edges = set()
        for cid in self.cell_scope:
            cell = self.mesh.Cells[cid]
            self.region_edges.update(cell.Eids)

    def edge_visited(self, eid):
        edge = self.mesh.Edges[eid]
        pe = check_common_elements(edge.parallels, self.parallel_edges)
        visited_pe = check_common_elements(pe, self.visited_eids)
        if visited_pe == pe:
            return True
        return False

    def get_hex_cids_only(self, cids):
        tmp_cids = set()
        for cid in cids:
            if cid not in self.cell_scope:
                continue
            if not self.mesh.is_hexa(cid):
                continue
            tmp_cids.add(cid)
        return tmp_cids

    def get_edge_valid_cids(self, eid, hex_only=True):
        edge = self.mesh.Edges[eid]
        tmp_cids = set()
        if not hex_only:
            tmp_cids.update(check_common_elements(edge.neighboring_Cids, self.cell_scope))
        else:
            tmp_cids.update(self.get_hex_cids_only(edge.neighboring_Cids))
        return tmp_cids

    def decompose_sheets(self):
        decomposed_cids = []
        decomposed_eids = []
        intersection_free_cids, intersection_free_eids = self.decompose_self_intersecting_sheet_matching()
        for sheet_cids, sheet_eids in zip(intersection_free_cids, intersection_free_eids):
            tp = SelfTangentSpliter(self.mesh, sheet_eids, sheet_cids)
            tmp_cids, tmp_eids = tp.decompose_self_tangent_sheet()
            if len(tmp_cids) == 0:
                continue
            decomposed_cids.extend(tmp_cids)
            decomposed_eids.extend(tmp_eids)
        return decomposed_cids, decomposed_eids

    # step 1 decompose self_intersecting_sheet
    # self intersecting sheet
    # decomposition rule
    # in a parallel edge set
    # does not allow two neighboring edges in same cell
    def decompose_self_intersecting_sheet_matching(self):
        self.visited_eids = set()
        all_visited_cids = set()
        all_matching_edge_sets = []
        all_matching_cell_sets = []
        for eid in self.parallel_edges:
            if eid in self.visited_eids:
                continue
            mc, ms = self.self_intersecting_spliter(eid)
            if ms:
                all_matching_edge_sets.append(ms)
                all_matching_cell_sets.append(mc)
                self.check_sheet_is_self_intersecting(mc, ms)
                all_visited_cids.update(mc)

        # check all cells are visited
        print("all_matching_cell_sets : ", set(all_visited_cids) == set(self.cell_scope))
        # all edges are visited
        print('all_matching_edge_sets : ', set(self.visited_eids) == set(self.parallel_edges))

        self.visited_eids = set()
        return all_matching_cell_sets, all_matching_edge_sets

    def self_intersecting_spliter(self, start_eid):
        bfs = [start_eid]
        parallel_edge_set = set()
        sheet_cids = set()
        # edges that has a cells contain an edge intersecting with current sheet
        connected_eids = set()
        while bfs:
            eid = bfs.pop()
            if eid not in self.parallel_edges: # O(1)
                continue
            if eid in self.visited_eids: # O(1)
                continue
            self.visited_eids.add(eid)
            edge = self.mesh.Edges[eid]
            for cid in edge.neighboring_Cids:
                if cid in sheet_cids:
                    continue
                if cid not in self.cell_scope:
                    continue
                all_parallel_in_cell = get_all_parallel_in_cell(self.mesh, eid, cid)
                intersecting_flag = False
                # if the edge neighboring an edge in the set
                for peid in all_parallel_in_cell:
                    neighboring_p_eids = neighbor_with_parallel_edge_set(self.mesh, peid, parallel_edge_set)
                    intersecting_cids = self.find_intersecting_cells(peid, neighboring_p_eids, sheet_cids)
                    if len(intersecting_cids) == 0:
                        continue
                    intersecting_flag = True
                # if the cell contains an edge intersecting with current sheet
                # the edge is at least connected edges
                if intersecting_flag:
                    connected_eids.update(all_parallel_in_cell)
                    continue
                # else
                sheet_cids.add(cid)
                parallel_edge_set.update(all_parallel_in_cell)
                bfs.extend(all_parallel_in_cell)
        # mark connected edge can visited again
        self.visited_eids = self.visited_eids - connected_eids
        return sheet_cids, parallel_edge_set


    def check_sheet_is_self_intersecting(self, sheet_cids, sheet_eids):
        for eid in sheet_eids:
            neids = neighbor_with_parallel_edge_set(self.mesh, eid, sheet_eids)
            intersecting_cells = self.find_intersecting_cells(eid, neids, sheet_cids)
            if len(intersecting_cells) != 0:
                print("boom - still intersecting after decomposition ~~~~~~~~~")

    def find_intersecting_cells(self, eid, neighbor_parallel_edge_set, sheet_cell_set):
        if len(neighbor_parallel_edge_set) == 0:
            return set()
        edge = self.mesh.Edges[eid]
        tmp_eids = check_common_elements(edge.neighboring_Eids, neighbor_parallel_edge_set)
        if len(tmp_eids) == 0:
            return set()
        intersecting_cids = set()
        for neid in tmp_eids:
            nedge = self.mesh.Edges[neid]
            shared_cids = check_common_elements(nedge.neighboring_Cids, edge.neighboring_Cids)
            intersecting_cids.update(check_common_elements(shared_cids, sheet_cell_set))
        return intersecting_cids


class SelfTangentSpliter:
    def __init__(self, mesh, edge_scope, cell_scope):
        self.mesh = mesh
        # parallel edges
        self.parallel_edges = edge_scope
        self.cell_scope = cell_scope
        self.visited_eids = set()
        self.visited_cids = set()

    # step 2 decompose self_tangent_sheet
    # decomposition rule
    # in parallel edge set
    # two neighboring edge can not exist in two neighboring cells
    def decompose_self_tangent_sheet(self):
        self.visited_eids = set()
        all_visited_cids = set()
        all_matching_edge_sets = []
        all_matching_cell_sets = []
        for eid in self.parallel_edges:
            if eid in self.visited_eids:
                continue
            mc, ms = self.self_tangent_spliter(eid)
            if ms:
                all_matching_edge_sets.append(ms)
                all_matching_cell_sets.append(mc)
                all_visited_cids.update(mc)

        # check all cells are visited
        print("all_tangent_cell_sets : ", set(all_visited_cids) == set(self.cell_scope))
        # all edges are visited
        print('all_tangent_edge_sets : ', set(self.visited_eids) == set(self.parallel_edges))

        self.visited_eids = set()
        return all_matching_cell_sets, all_matching_edge_sets

    # 2 intersecting
    # 1 tangent
    # 0 regular
    def check_tangents(self, eid_0, eid_1, sheet_cids):
        edge_0 = self.mesh.Edges[eid_0]
        edge_1 = self.mesh.Edges[eid_1]
        in_scop_cid_0 = check_common_elements(edge_0.neighboring_Cids, self.cell_scope)
        in_scop_cid_1 = check_common_elements(edge_1.neighboring_Cids, sheet_cids)
        if check_common_elements(in_scop_cid_0, in_scop_cid_1):
            return 2
        for cid in in_scop_cid_0:
            cell = self.mesh.Cells[cid]
            if check_common_elements(cell.neighboring_Cids, in_scop_cid_1):
                return 1
        return 0

    def find_tangent_vert(self, eid, neighbor_parallel_edge_set, sheet_cids):
        if len(neighbor_parallel_edge_set) == 0:
            return set()
        edge = self.mesh.Edges[eid]
        tmp_eids = check_common_elements(edge.neighboring_Eids, neighbor_parallel_edge_set)
        if len(tmp_eids) == 0:
            return set()
        all_tangent_vids = set()
        for neid in tmp_eids:
            res = self.check_tangents(eid, neid, sheet_cids)
            if res == 2:
                print("two edges are self-intersecting ..... boom !")
            if res == 1:
                nedge = self.mesh.Edges[neid]
                vert = check_common_elements(edge.Vids, nedge.Vids)
                if len(vert) != 1:
                    print(f"two edge marked as tangent but has {len(vert)} commomn vertices !")
                all_tangent_vids.update(vert)
        return all_tangent_vids


    def self_tangent_spliter(self, start_eid):
        bfs = [start_eid]
        parallel_edge_set = set()
        sheet_cids = set()
        # edges that has a cells contain an edge intersecting with current sheet
        connected_eids = set()
        while bfs:
            eid = bfs.pop()
            if eid not in self.parallel_edges: # O(1)
                continue
            if eid in self.visited_eids: # O(1)
                continue
            self.visited_eids.add(eid)
            edge = self.mesh.Edges[eid]
            for cid in edge.neighboring_Cids:
                if cid in sheet_cids:
                    continue
                if cid not in self.cell_scope:
                    continue
                all_parallel_in_cell = get_all_parallel_in_cell(self.mesh, eid, cid)
                tangent_flag = False
                # if the edge neighboring an edge in the set
                for peid in all_parallel_in_cell:
                    neighboring_p_eids = neighbor_with_parallel_edge_set(self.mesh, peid, parallel_edge_set)
                    tangent_vids = self.find_tangent_vert(peid, neighboring_p_eids, sheet_cids)
                    if len(tangent_vids) == 0:
                        continue
                    tangent_flag = True
                # if the cell contains an edge intersecting with current sheet
                # the edge is at least connected edges
                if tangent_flag:
                    connected_eids.update(all_parallel_in_cell)
                    continue
                # else
                sheet_cids.add(cid)
                parallel_edge_set.update(all_parallel_in_cell)
                bfs.extend(all_parallel_in_cell)
        # mark connected edge can visited again
        self.visited_eids = self.visited_eids - connected_eids
        return sheet_cids, parallel_edge_set
