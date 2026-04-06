from structure_analysis.edge_identifier import EdgeIdentifier
from mesh_modifier.mesh_merger import MeshMerger
from mesh_structure.mesh_common import check_common_elements
import math
from structure_analysis.sheet_graph import SheetGraph
from mesh_analysis.edge_validation_filer import EdgeValidationFiler
from tqdm import tqdm


def face_new_index(faces_vids, mid_vert_map):
    new_faces_vids = []
    for face_vids in faces_vids:
        new_vids = []
        invalid_flag = False
        for v in face_vids:
            invalid_flag = False
            if v not in mid_vert_map:
                print(f'face vid {v} not in anchor vid map ...')
                invalid_flag = True
                continue
            new_vids.append(mid_vert_map[v])
        if invalid_flag or (len(new_vids) < 3):
            continue
        if new_vids in new_faces_vids:
            continue
        new_faces_vids.append(new_vids)
    return new_faces_vids


# base complex level
#  1. find sheet,
#  2. mark merge edges
#  3. find neighbor sheet and set resolution
# mesh level merge operation
# sheet collapsible
class SheetMerger(EdgeIdentifier, SheetGraph):
    def __init__(self, mesh, ref_surface_projector, split_sheets=True):
        EdgeIdentifier.__init__(self, mesh, ref_surface_projector, split_sheets)
        SheetGraph.__init__(self, self)
        self.build_graph()
        self.calculate_all_sheet_vert_degree_gap_change()

        self.sheet_info = {}
        self.merge_sids = []
        # the neighboring sheet that need to be refined
        self.refine_nsid = []
        self.mesh_merger = None
        self.new_mesh = None

    def merge_sheets(self, sheet_ids):
        print("--------------------- sheet merge --------------------------------")
        self.merge_sids = sheet_ids
        # extract edge ids in the reference mesh
        all_eids = set()
        current_mesh = self.mesh
        for sheet_id in sheet_ids:
            # current_mesh, edge_ids = self.get_sheet_all_background_parallel_eids(sheet_id)
            current_mesh, edge_ids = self.get_sheet_all_background_parallel_and_augment_eids(sheet_id)
            # remove problematic edges
            # accepted_edges = check_multiple_merge_edges_in_sandbox(current_mesh, edge_ids)
            # print(f"sheet merge --- sheet {sheet_id} accepted edges {len(accepted_edges)} ...")
            all_eids.update(edge_ids)
        if len(all_eids) == 0:
            return current_mesh
        augmented_eids = all_eids
        # augment to other edges that parallel and neighboring with non hex
        # augmented_eids = set()
        # evf = EdgeValidationFiler(current_mesh,
        #                           target_edge_len=current_mesh.get_average_edge_length())
        # for eid in tqdm(all_eids, desc='Evaluating edges'):
        #     accepted_eid, max_cos_change = evf.check_edges([eid])
        #     if len(accepted_eid) == 0:
        #         continue
        #     if max_cos_change < 0:
        #         continue
        #     augmented_eids.add(eid)
        self.mesh_merger = MeshMerger(current_mesh, ref_surface_projector=None)
        self.mesh_merger.set_merge_edge_ids(augmented_eids)
        self.new_mesh = self.mesh_merger.merge()
        # if self.mesh_merger.merge_success_flag:
        #     self.set_edge_refinement()
        print("--------------------- sheet merge done --------------------------------")
        return self.new_mesh

    # the edge id is in the reference mesh level
    def get_neighboring_sheet_eids_and_resolution(self, sheet_ids):
        current_mesh, all_edge_ids = None, set()
        resolution = 0
        neighboring_eids = set()

        for sheet_id in sheet_ids:
            current_mesh, edge_ids = self.get_sheet_parallel_edge_background_edges(sheet_id)
            tmp = len(edge_ids) / len(self.sheet_objs[sheet_id].parallel_eids)
            resolution += tmp
            all_edge_ids.update(edge_ids)

        print("-----------------------------------------------------")
        # resolution = resolution / len(sheet_ids)
        # assume resolution is for both side
        resolution = resolution / 2
        print(f"edge resolution : {resolution}")
        print("-----------------------------------------------------")
        neighbor_sids = set()
        coefficient = 1

        equivalent_nsids = set()
        for sid in sheet_ids:
            for nsid in self.sheet_objs[sid].neighbor_sheet_ids:
                if self.is_two_sheet_equivalent(sid, nsid):
                    equivalent_nsids.add(nsid)

        if resolution < 1:
            # split one side of sheets
            neighbor_sids = self.get_smaller_one_side_of_sheets(sheet_ids)
            neighbor_sids = set(neighbor_sids) - equivalent_nsids
            resolution = 1
        else:
            # both side
            for sid in sheet_ids:
                # get all neighbors
                for nsid in self.sheet_objs[sid].neighbor_sheet_ids:
                    if nsid in equivalent_nsids:
                        continue
                    neighbor_sids.add(nsid)
            # remove sids in the input sheet_ids
            neighbor_sids = neighbor_sids.difference(sheet_ids)
            resolution = math.floor(resolution * coefficient)

        if not neighbor_sids:
            return neighboring_eids, 1

        # for visualization
        self.refine_nsid = neighbor_sids

        for sid in neighbor_sids:
            _, candidate_eids = self.get_sheet_all_background_parallel_eids(sid)
            for eid in candidate_eids:
                edge = current_mesh.Edges[eid]
                if check_common_elements(edge.neighboring_Eids, all_edge_ids):
                    neighboring_eids.add(eid)
                    break
        # all its neighbor should split to (number of edge)
        return neighboring_eids, resolution + 1

    def get_edge_id_in_new_mesh(self, old_eid):
        old_edge = self.mesh_merger.mesh.Edges[old_eid]
        new_vids = []
        for vid in old_edge.Vids:
            new_vid = self.mesh_merger.vert_id_map[vid]
            new_vids.append(new_vid)
        for eid in self.new_mesh.Edges:
            new_edge = self.new_mesh.Edges[eid]
            if set(new_vids) == set(new_edge.Vids):
                return eid

    def set_edge_refinement(self):
        neighboring_eids, side_edge_resolution = self.get_neighboring_sheet_eids_and_resolution(self.merge_sids)
        for eid in neighboring_eids:
            new_eid = self.get_edge_id_in_new_mesh(eid)
            if not new_eid:
                continue
            new_edge = self.new_mesh.Edges[new_eid]
            new_edge.need_refine = True
            new_edge.resolution = side_edge_resolution

    # if two sheets fully neighbiring with each other and neighboring with same non hex element
    # merge those two sheets at the same time.
    def get_all_equivalent_sheets(self, sheet_id):
        print(f"finding sheet {sheet_id} all equivalent sheets ...")
        equivalent_sids = set()
        sid_stack = [sheet_id]
        while sid_stack:
            cur_sid = sid_stack.pop()
            if cur_sid in equivalent_sids:
                continue
            equivalent_sids.add(cur_sid)
            neighboring_sids = self.sheet_objs[cur_sid].neighbor_sheet_ids
            for nsid in neighboring_sids:
                if nsid in equivalent_sids:
                    continue
                if self.is_two_sheet_equivalent(cur_sid, nsid):
                    sid_stack.append(nsid)
        print(f"find {len(equivalent_sids)} equivalent sheets of sheet {sheet_id} ... done")
        return list(equivalent_sids)

