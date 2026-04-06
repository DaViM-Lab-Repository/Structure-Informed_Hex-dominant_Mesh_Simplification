from structure_analysis.sheet_elements import *
from mesh_structure.mesh_common import check_common_elements, augment_to_parallel_edges
from tqdm import tqdm
import random
import numpy as np
from structure_analysis.sheet_max_matching import MaximumMatchingFinder
import time
from copy import deepcopy


class SheetExtraction:
    def __init__(self, mesh, split_sheets=True, build_flag=True):
        self.mesh = deepcopy(mesh)
        self.split_sheet = split_sheets
        # self.split_sheet = False
        # self.mesh = BasicMesh("", "")
        # self.sheets_list = []
        self.sheet_objs = []
        self.max_neighbor_num = 0
        self.color_num = 0
        # temporary usage
        self.cell_visited_map = []
        # end
        self.cell_sheet_map = {cid: set() for cid in self.mesh.Cells}
        # edges that in sheets that contain at least one hex
        self.edge_sheet_map = {eid: set() for eid in self.mesh.Edges}
        if build_flag:
            self.build()

    def build(self):
        self.build_sheets()
        self.build_sheet_attributes()
        self.build_sheet_neighbor_connectivity()

    # -------------- sheet building process -------------------
    # neighbors of a parallel edge are considered in a sheet
    def build_sheets(self):
        print(f"building sheets ... split : {self.split_sheet}")
        start_t = time.time()
        # clean visit flag
        self.mesh.clean_visited()
        unvisted_edges = list(self.mesh.Edges)
        while unvisted_edges:
            eid = unvisted_edges.pop()
            self.build_sheet_by_edge(eid)
            if not self.mesh.Edges[eid].visited:
                unvisted_edges.append(eid)
        end_t = time.time()
        print(f"build {len(self.sheet_objs)} sheets done ... time {end_t - start_t} (s)")

    # split sheet
    def build_sheet_by_edge(self, eid):
        edge = self.mesh.Edges[eid]
        if edge.visited:
            return None
        sheet_cids, sheet_parallel_eids = self.trace_cell_and_parallel_edges(eid)
        if len(sheet_cids) == 0:
            return

        if self.split_sheet:
            # split sheets
            self.split_sheet_by_matching(sheet_cids, sheet_parallel_eids)
        else:
            self.create_sheet_obj(sheet_cids, sheet_parallel_eids)
        return 0

    def create_sheet_obj(self, sheet_cids, sheet_parallel_eids):
        if len(sheet_cids) == 0:
            return
        if self.is_sheet_exist(sheet_cids, sheet_parallel_eids):
            return
        # build sheet object
        sheet = HybridSheet(sheet_id=len(self.sheet_objs))
        sheet.parallel_eids = sheet_parallel_eids
        sheet.cells = sheet_cids
        sheet.hexa_cids = set(sheet_cids)
        self.sheet_objs.append(sheet)
        self.assign_non_hex_to_sheet(sheet.sheet_id)
        self.augment_parallel_edges(sheet.sheet_id)
        # self.calculate_non_hex_bnd_ratio(sheet.sheet_id)
        self.calculate_non_hex_bnd_face_number(sheet.sheet_id)
        # self.calculate_non_hex_bnd_number(sheet.sheet_id)
        self.calculate_matching_edge_ratio(sheet.sheet_id)
        self.build_edge_sheet_map(sheet)
        return

    def assign_non_hex_to_sheet(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        for eid in sheet.parallel_eids:
            edge = self.mesh.Edges[eid]
            for cid in edge.neighboring_Cids:
                cell = self.mesh.Cells[cid]
                if cell.is_hexa():
                    continue
                sheet.non_hexa_cids.add(cid)

    def augment_parallel_edges(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        non_hex_parallel_eids = set()
        bnd_fids, non_hex_bnd_fids = self.get_sheet_bnd_and_non_hex_fids(sheet_id)
        for fid in non_hex_bnd_fids:
            face = self.mesh.Faces[fid]
            pe = check_common_elements(face.Eids, sheet.parallel_eids)
            non_hex_parallel_eids.update(pe)
        # non hex parallel edges
        non_hex_edge_scope = set()
        for cid in sheet.non_hexa_cids:
            cell = self.mesh.Cells[cid]
            non_hex_edge_scope.update(cell.Eids)
        eid_stack = list(non_hex_parallel_eids)
        all_non_hex_parallel_eids = set()
        while eid_stack:
            eid = eid_stack.pop()
            if eid in all_non_hex_parallel_eids:
                continue
            if eid not in non_hex_edge_scope:
                continue
            all_non_hex_parallel_eids.add(eid)
            edge = self.mesh.Edges[eid]
            pe = edge.parallels
            non_hex_eids = check_common_elements(pe, non_hex_edge_scope)
            eid_stack.extend(non_hex_eids)

        # augement to other
        visited_eids = set(sheet.parallel_eids) - set(all_non_hex_parallel_eids)
        augment_eids = set()
        eid_stack = list(all_non_hex_parallel_eids)
        while eid_stack:
            eid = eid_stack.pop()
            if eid in visited_eids:
                continue
            edge = self.mesh.Edges[eid]
            if eid in all_non_hex_parallel_eids:
                visited_eids.add(eid)
                augment_eids.add(eid)
                eid_stack.extend(edge.parallels)
                continue
            # check edge neighbor cell
            # must be all non hex
            all_non_hex = True
            for cid in edge.neighboring_Cids:
                cell = self.mesh.Cells[cid]
                if cell.is_hexa():
                    all_non_hex = False
                    break
            if all_non_hex:
                visited_eids.add(eid)
                augment_eids.add(eid)
                eid_stack.extend(edge.parallels)
        sheet.augment_parallel_eids = augment_eids

    def get_sheet_parallel_bnd_fids(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        bnd_fids = set()
        for eid in sheet.parallel_eids:
            edge = self.mesh.Edges[eid]
            for fid in edge.neighboring_Fids:
                face = self.mesh.Faces[fid]
                cids = check_common_elements(face.neighboring_Cids, sheet.cells)
                if len(cids) == 1:
                    bnd_fids.add(fid)
        return bnd_fids

    def get_sheet_bnd_and_non_hex_fids(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        bnd_fids = self.get_sheet_parallel_bnd_fids(sheet_id)
        # non hex cell fids
        non_hex_bnd_fids = set()
        for fid in bnd_fids:
            face = self.mesh.Faces[fid]
            if check_common_elements(face.neighboring_Cids, sheet.non_hexa_cids):
                non_hex_bnd_fids.add(fid)
        return bnd_fids, non_hex_bnd_fids

    def calculate_non_hex_bnd_ratio(self, sheet_id):
        bnd_fids, non_hex_bnd_fids = self.get_sheet_bnd_and_non_hex_fids(sheet_id)
        sheet = self.sheet_objs[sheet_id]
        sheet.non_hex_bnd_ratio = len(non_hex_bnd_fids) / len(bnd_fids)
        return sheet.non_hex_bnd_ratio

    def calculate_non_hex_bnd_face_number(self, sheet_id):
        bnd_fids, non_hex_bnd_fids = self.get_sheet_bnd_and_non_hex_fids(sheet_id)
        sheet = self.sheet_objs[sheet_id]
        sheet.non_hex_bnd_ratio = len(non_hex_bnd_fids)
        return sheet.non_hex_bnd_ratio

    def calculate_non_hex_bnd_number(self, sheet_id):
        # bnd_fids, non_hex_bnd_fids = self.get_sheet_bnd_and_non_hex_fids(sheet_id)
        sheet = self.sheet_objs[sheet_id]
        sheet.non_hex_bnd_ratio = len(sheet.non_hexa_cids)
        return sheet.non_hex_bnd_ratio

    def calculate_matching_edge_ratio(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        augment_parallel_eids = sheet.augment_parallel_eids
        if len(augment_parallel_eids) == 0:
            return 0
        # umatched eids
        umatched_edges = set()
        for eid in augment_parallel_eids:
            edge = self.mesh.Edges[eid]
            npe = check_common_elements(edge.neighboring_Eids, augment_parallel_eids)
            if npe:
                umatched_edges.update(npe)
                umatched_edges.add(eid)
        # ratio
        n = len(augment_parallel_eids) - len(umatched_edges)
        sheet.matching_edge_ratio = n / len(augment_parallel_eids)
        return sheet.matching_edge_ratio

    def split_sheet_by_matching(self, sheet_cids, sheet_parallel_eids):
        mmf = MaximumMatchingFinder(self.mesh,
                                    sheet_parallel_eids,
                                    sheet_cids)
        amc, ams = mmf.decompose_sheets()
        for i, mes in enumerate(ams):
            self.create_sheet_obj(amc[i], mes)

    def is_sheet_exist(self, sheet_cids, sheet_parallel_eids):
        find_flag = False
        for sheet in self.sheet_objs:
            if sheet_cids != sheet.cells:
                continue
            if sheet.parallel_eids != sheet_parallel_eids:
                continue
            find_flag = True
        return find_flag

    def build_edge_sheet_map(self, sheet):
        if len(sheet.hexa_cids) == 0:
            return
        else:
            for eid in sheet.parallel_eids:
                self.edge_sheet_map[eid].add(sheet.sheet_id)

    # in sheet cells connect by edge or face
    def trace_cell_and_parallel_edges(self, eid):
        eid_stack = [eid]
        parallel_eids = set(eid_stack)
        sheet_cids = set()
        while eid_stack:
            cur_eid = eid_stack.pop()
            edge = self.mesh.Edges[cur_eid]
            if edge.visited:
                continue
            edge.visited = True
            # only contain hex
            cell_eids = set()
            for cid in edge.neighboring_Cids:
                cell = self.mesh.Cells[cid]
                if cell.is_hexa():
                    sheet_cids.add(cid)
                    cell_eids.update(cell.Eids)
            next_parallel_edges = check_common_elements(edge.parallels, cell_eids)
            eid_stack.extend(next_parallel_edges)
            parallel_eids.update(next_parallel_edges)
        return list(sheet_cids), list(parallel_eids)

    # def split_sheet_by_cell_connection(self, sheet_cids, parallel_eids):
    #     # self.mesh.clean_visited()
    #     self.cell_visited_map = [False] * len(self.mesh.Cells)
    #     connected_cid_groups = []
    #     for cid in sheet_cids:
    #         if self.cell_visited_map[cid]:
    #             continue
    #         cids = self.search_connected_cid_in_sheet_scope(cid, sheet_cids)
    #         connected_cid_groups.append(cids)
    #     if len(connected_cid_groups) <= 1:
    #         return connected_cid_groups, [parallel_eids]
    #     # eids
    #     corresponding_eids = []
    #     for cids in connected_cid_groups:
    #         group_parallel_eids = set()
    #         for cid in cids:
    #             cell = self.mesh.Cells[cid]
    #             group_parallel_eids.update(cell.Eids)
    #         group_parallel_eids = check_common_elements(group_parallel_eids, parallel_eids)
    #         corresponding_eids.append(group_parallel_eids)
    #     return connected_cid_groups, corresponding_eids
    #
    # def search_connected_cid_in_sheet_scope(self, cid, sheet_cids):
    #     bfs_stack = [cid]
    #     connected_cids = set()
    #     while bfs_stack:
    #         cur_cid = bfs_stack.pop()
    #         if self.cell_visited_map[cur_cid]:
    #             continue
    #         if cur_cid == 4265:
    #             print("asdfasfda")
    #         self.cell_visited_map[cur_cid] = True
    #         cell = self.mesh.Cells[cur_cid]
    #         connected_cids.add(cur_cid)
    #         cc = check_common_elements(sheet_cids, cell.neighboring_Cids)
    #         bfs_stack.extend(cc)
    #     return connected_cids

    # -------------- sheet building process done -------------------

    # -------------- sheet attributes building process -------------------
    def build_sheet_attributes(self):
        print("building sheet attributes ...")
        self.create_matching_map()
        # self.add_non_hex_to_sheet()
        self.identify_sheet_cells_type()
        # self.build_edge_sheet_map()
        self.find_sheet_boundary_faces()
        print("done ...")

    def identify_sheet_cells_type(self):
        for sheet in self.sheet_objs:
            for cid in sheet.cells:
                if self.mesh.Cells[cid].is_hexa():
                    sheet.hexa_cids.add(cid)
                else:
                    sheet.non_hexa_cids.add(cid)

    # def build_edge_sheet_map(self, sheet):
    #     for sheet in self.sheet_objs:
    #         if len(sheet.hexa_cids) == 0:
    #             continue
    #         else:
    #             for eid in sheet.parallel_eids:
    #                 self.edge_sheet_map[eid].add(sheet.sheet_id)

    # if a cell's all neighboring cell are in same sheet
    # the cell is inside the sheet
    # only consider hex cells,
    # non hex cell will make sheet boundary very complex
    def is_cell_inside_sheet(self, sheet_id, cid):
        ncids = self.mesh.Cells[cid].neighboring_Cids
        tmp = check_common_elements(ncids, self.sheet_objs[sheet_id].hexa_cids)
        if len(ncids) == len(tmp):
            return True
        return False

    def find_sheet_boundary_faces(self):
        for sheet in self.sheet_objs:
            for cid in sheet.cells:
                if self.is_cell_inside_sheet(sheet.sheet_id, cid):
                    continue
                self.find_boundary_faces_of_cell_in_sheet(cid, sheet.sheet_id)
            self.identify_wall_face_of_sheet(sheet.sheet_id)
            self.split_wall_fids(sheet.sheet_id)

    def find_boundary_faces_of_cell_in_sheet(self, cid, sheet_id):
        for fid in self.mesh.Cells[cid].Fids:
            face = self.mesh.Faces[fid]
            sheet = self.sheet_objs[sheet_id]
            tmp = check_common_elements(face.neighboring_Cids,
                                        sheet.cells)
            if len(tmp) == len(face.neighboring_Cids) and len(face.neighboring_Cids) != 1:
                continue
            sheet.boundary_fids.add(fid)
            # a face can contain many neighboring sheet
            # in three different direction
            face.neighboring_sheet_ids.add(sheet_id)

    def identify_wall_face_of_sheet(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        boundary_fids = list(sheet.boundary_fids)
        for fid in boundary_fids:
            cur_face = self.mesh.Faces[fid]
            eids = cur_face.Eids
            tmp = check_common_elements(eids, sheet.parallel_eids)
            if len(tmp) > 0:
                continue
            sheet.wall_fids.append(fid)

    def filter_out_share_cell_neighbor_faces(self, fid, wall_fids):
        flat_neighbor_fids = []
        face = self.mesh.Faces[fid]
        neighbor_fids = face.neighboring_Fids
        for nfid in neighbor_fids:
            if nfid not in wall_fids:
                continue
            n_face = self.mesh.Faces[nfid]
            tmp = check_common_elements(face.neighboring_Cids, n_face.neighboring_Cids)
            # contain same neighbor cell means two faces are in the same cell
            if len(tmp) > 0:
                continue
            flat_neighbor_fids.append(nfid)
        return flat_neighbor_fids

    def trace_wall_patch(self, fid, wall_fids, visited_flags):
        wall_patch = set()
        fid_stack = [fid]
        while fid_stack:
            cur_fid = fid_stack.pop()
            if visited_flags[cur_fid]:
                continue
            visited_flags[cur_fid] = True
            wall_patch.add(cur_fid)
            next_fids = self.filter_out_share_cell_neighbor_faces(cur_fid, wall_fids)
            fid_stack.extend(next_fids)
        return wall_patch

    def split_wall_fids(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        visited_flag = {fid: False for fid in sheet.wall_fids}
        for wfid in sheet.wall_fids:
            if visited_flag[wfid]:
                continue
            wall_patch = self.trace_wall_patch(wfid, sheet.wall_fids, visited_flag)
            sheet.separate_wall_fids.append(wall_patch)

    # -------------- sheet attributes building process done -------------------

    # -------------- sheet relationship building process -------------------
    # only consider wall neighbor relationship
    # def find_sheet_neighbor_sheet(self, sheet):
    #     wall_neighbor_sheet_ids = {}
    #     for i, wall_fids in enumerate(sheet.separate_wall_fids):
    #         neighbor_sid = set()
    #         # if fid count == len(wall_fids), full neighbor
    #         # fid_count = 0
    #         # prev_sheet_id = -1
    #         for fid in wall_fids:
    #             cur_face = self.mesh.Faces[fid]
    #             # if not cur_face.all_hexa_neighbor:
    #             #     continue
    #             in_sheet_eids = check_common_elements(sheet.parallel_eids, cur_face.neighboring_Eids)
    #             if len(in_sheet_eids) == 0:
    #                 continue
    #             candidate_sids = list(cur_face.neighboring_sheet_ids)
    #             for sid in candidate_sids:
    #                 if sid == sheet.sheet_id:
    #                     continue
    #                 tmp_sheet = self.sheet_objs[sid]
    #                 # sheet must parallel with current sheet at the face
    #                 in_neighbor_sheet_eids = check_common_elements(tmp_sheet.parallel_eids, cur_face.neighboring_Eids)
    #                 if len(in_neighbor_sheet_eids) == 0:
    #                     continue
    #                 parallel_sheet_flag = False
    #                 for eid in in_sheet_eids:
    #                     edge_0_ncids = self.mesh.Edges[eid].neighboring_Cids
    #                     for eid_1 in in_neighbor_sheet_eids:
    #                         edge_1_ncids = self.mesh.Edges[eid_1].neighboring_Cids
    #                         if not check_common_elements(edge_0_ncids, edge_1_ncids):
    #                             parallel_sheet_flag = True
    #                 if not parallel_sheet_flag:
    #                     continue
    #                 fid_count = 0
    #                 if fid in tmp_sheet.wall_fids:
    #                     fid_count += 1
    #                     neighbor_sid.add(sid)
    #                     sheet.neighbor_sheet_ids.add(sid)
    #                     tmp_sheet.neighbor_sheet_ids.add(sheet.sheet_id)
    #                 if fid_count == len(wall_fids):
    #                     sheet.full_neighbor_sheet_ids.add(sid)
    #                 else:
    #                     sheet.partial_neighbor_sheet_ids.add(sid)
    #         wall_neighbor_sheet_ids[i] = neighbor_sid
    #     sheet.separate_wall_neighbor_sids = wall_neighbor_sheet_ids

    def find_sheet_neighbor_sheet(self, sheet):
        wall_neighbor_sheet_ids = {}
        for i, wall_fids in enumerate(sheet.separate_wall_fids):
            neighbor_sid = set()
            for fid in wall_fids:
                cur_face = self.mesh.Faces[fid]
                for sid in cur_face.neighboring_sheet_ids:
                    if sid == sheet.sheet_id:
                        continue
                    tmp_sheet = self.sheet_objs[sid]
                    if check_common_elements(cur_face.Eids, tmp_sheet.parallel_eids):
                        continue
                    neighbor_sid.add(sid)
                    sheet.neighbor_sheet_ids.add(sid)
                    tmp_sheet.neighbor_sheet_ids.add(sheet.sheet_id)
            wall_neighbor_sheet_ids[i] = neighbor_sid
        sheet.separate_wall_neighbor_sids = wall_neighbor_sheet_ids

    def build_sheet_neighbor_connectivity(self):
        print("build sheet neighbor connectivity ...")
        for sheet in tqdm(self.sheet_objs):
            self.find_sheet_neighbor_sheet(sheet)
        self.assign_sheet_colors()
        print("done ...")

    def get_smaller_one_side_sheets(self, sheet_id):
        separate_neighbor_sids = self.sheet_objs[sheet_id].separate_wall_neighbor_sids
        neighbor_cell_number = []
        valid_sid = []
        for wall_id in separate_neighbor_sids:
            nsids = separate_neighbor_sids[wall_id]
            if len(nsids) == 0:
                continue
            valid_sid.append(wall_id)
            cell_number = 0
            for sid in nsids:
                cell_number += len(self.sheet_objs[sid].hexa_cids)
            neighbor_cell_number.append(cell_number)
        if not neighbor_cell_number:
            return -1
        idx = np.argmin(neighbor_cell_number)
        idx = valid_sid[idx]
        return separate_neighbor_sids[idx]

    def is_two_sheet_equivalent(self, sheet_id_1, sheet_id_2):
        s1 = self.sheet_objs[sheet_id_1]
        s2 = self.sheet_objs[sheet_id_2]

        if len(s1.cells) != len(s2.cells):
            return False

        if s1.non_hexa_cids != s2.non_hexa_cids:
            return False

        # cells in two sheet must be 1 to 1 mapping
        for cid in s1.cells:
            cell = self.mesh.Cells[cid]
            if len(check_common_elements(cell.neighboring_Cids, s2.cells)) != 1:
                return False

        return True

    def get_smaller_one_side_of_sheets(self, sheet_ids):
        separate_neighbor_sids = []
        separate_neighbor_sid_sizes = []
        for sid in sheet_ids:
            for wall_id in self.sheet_objs[sid].separate_wall_neighbor_sids:
                nsids = self.sheet_objs[sid].separate_wall_neighbor_sids[wall_id]
                if check_common_elements(nsids, sheet_ids):
                    continue
                if len(nsids) == 0:
                    continue
                separate_neighbor_sids.append(nsids)
                cell_number = 0
                for s in nsids:
                    cell_number += len(self.sheet_objs[s].hexa_cids)
                    if self.is_two_sheet_equivalent(s, sid):
                        cell_number = np.iinfo(np.int32).max
                        break
                separate_neighbor_sid_sizes.append(cell_number)
        if not separate_neighbor_sids:
            return set()
        idx = np.argmin(separate_neighbor_sid_sizes)
        return separate_neighbor_sids[idx]

    # -------------- sheet relationship building process done -------------------
    def get_sheet_all_background_eids(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        background_mesh, background_cids = self.mesh.covert_cids_to_background_cids(sheet.cells)
        background_eid_scope = set()
        for cid in background_cids:
            cell = background_mesh.Cells[cid]
            background_eid_scope.update(cell.Eids)
        return background_cids, background_eid_scope

    # each parallel edge should have its own parallel edge link of lower level
    def get_sheet_all_background_parallel_eids(self, sheet_id):

        # add edge scope
        background_cids, edge_scope = self.get_sheet_all_background_eids(sheet_id)

        background_mesh, background_parallel_edges = self.get_sheet_parallel_edge_background_edges(sheet_id)
        all_parallel_mesh_edges = augment_to_parallel_edges(background_parallel_edges,
                                                            background_mesh,
                                                            edge_scope,
                                                            background_cids)
        return background_mesh, all_parallel_mesh_edges

    # each parallel edge should have its own parallel edge link of lower level
    def get_sheet_all_background_parallel_and_augment_eids(self, sheet_id):

        background_mesh, all_parallel_mesh_edges = self.get_sheet_all_background_parallel_eids(sheet_id)

        # background augment edges
        sheet = self.sheet_objs[sheet_id]
        name = ['e'] * len(sheet.augment_parallel_eids)
        _, augment_bk_eids, _ = self.mesh.covert_to_background_eids(eids=sheet.augment_parallel_eids, edge_names=name)
        all_parallel_mesh_edges.update(augment_bk_eids)

        return background_mesh, all_parallel_mesh_edges

    # just get the background edges for a sheet
    # not all parallel edges of a sheet
    # when sheet is build based on the component,
    # the edges of a sheet is not all parallel edges in the background mesh
    def get_sheet_parallel_edge_background_edges(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        current_mesh = self.mesh
        cur_parallel_eids = []
        for eid in sheet.parallel_eids:
            if current_mesh.mesh_level > 0:
                cur_parallel_eids.extend(current_mesh.Edges[eid].es_link)
            else:
                cur_parallel_eids.append(eid)
        while current_mesh.mesh_level > 0:
            current_mesh = current_mesh.input_mesh
            next_level_flag = current_mesh.mesh_level
            next_parallel_eids = set()
            visited_eids = set()
            while cur_parallel_eids:
                eid = cur_parallel_eids.pop()
                if eid in visited_eids:
                    continue
                visited_eids.add(eid)
                edge = current_mesh.Edges[eid]
                if next_level_flag:
                    next_parallel_eids.update(edge.es_link)
            if next_level_flag:
                cur_parallel_eids = list(next_parallel_eids)
            else:
                cur_parallel_eids = list(visited_eids)
        return current_mesh, cur_parallel_eids

    # invalid matching is possible
    def create_matching_map(self):
        for s in self.sheet_objs:
            eids = s.parallel_eids
            for e in eids:
                vids = self.mesh.Edges[e].Vids
                for vid in vids:
                    if vid not in s.vert_matching_map:
                        s.vert_matching_map[vid] = set()
                    s.vert_matching_map[vid].update(vids)
                    # remove self from set
                    s.vert_matching_map[vid].remove(vid)
            self.verify_sheet_is_prefect(s.sheet_id)
            self.find_mul_matching_cells(s.sheet_id)
            self.find_self_intersecting_cells(s.sheet_id)
            self.find_perfect_edge(s.sheet_id)

    def find_perfect_edge(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        for eid in sheet.parallel_eids:
            vids = self.mesh.Edges[eid].Vids
            is_perfect = True
            for vid in vids:
                if len(sheet.vert_matching_map[vid]) != 1:
                    is_perfect = False
                    break
            if is_perfect:
                sheet.prefect_parallel_edge.add(eid)

    def verify_sheet_is_prefect(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        perfect_flag = True
        for k, v in sheet.vert_matching_map.items():
            if len(v) != 1:
                perfect_flag = False
                break
        sheet.is_perfect = perfect_flag

    def find_mul_matching_cells(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        if sheet.is_perfect:
            return None
        mul_matching_cids = set()
        # only hex cells
        # print(sheet.hexa_cids)
        for cid in sheet.cells:
            cell = self.mesh.Cells[cid]
            if not cell.is_hexa():
                continue
            for v in cell.Vids:
                if v not in sheet.vert_matching_map:
                    mul_matching_cids.add(cid)
                    continue
                if len(sheet.vert_matching_map[v]) == 1:
                    continue
                mul_matching_cids.add(cid)
                break
            # self tangent cids
            if cid not in mul_matching_cids:
                continue
            for fid in cell.Fids:
                face = self.mesh.Faces[fid]
                if check_common_elements(face.Eids, sheet.parallel_eids):
                    continue
                ncids = check_common_elements(face.neighboring_Cids, sheet.cells)
                if len(ncids) > 1:
                    sheet.self_tangent_cids.update(ncids)
        sheet.mul_matching_cids = mul_matching_cids
        return sheet.mul_matching_cids

    def find_self_intersecting_cells(self, sheet_id):
        sheet = self.sheet_objs[sheet_id]
        if sheet.is_perfect:
            return None
        self_intersecting_cids = set()
        for cid in sheet.cells:
            cell = self.mesh.Cells[cid]
            if not cell.is_hexa():
                continue
            in_sheet_eids = check_common_elements(sheet.parallel_eids, cell.Eids)
            for eid in in_sheet_eids:
                edge = self.mesh.Edges[eid]
                neids = check_common_elements(edge.neighboring_Eids, in_sheet_eids)
                if len(neids) > 0:
                    self_intersecting_cids.add(cid)
                    break
                # if cid in self_intersecting_cids:
                #     break
        sheet.self_intersecting_cids = self_intersecting_cids
        # print(list(self_intersecting_cids))

    def set_max_sheet_neighbor_num(self):
        max_sheet_neighbor_number = 0
        for sheet in self.sheet_objs:
            for wall_id in sheet.separate_wall_neighbor_sids:
                wall_sids = sheet.separate_wall_neighbor_sids[wall_id]
                v = len(wall_sids)
                if v > max_sheet_neighbor_number:
                    max_sheet_neighbor_number = v
        self.max_neighbor_num = max_sheet_neighbor_number
        self.color_num = 2 + max_sheet_neighbor_number

    def assign_sheet_colors(self):
        self.set_max_sheet_neighbor_num()
        for sheet in self.sheet_objs:
            neighbor_colors = set()
            for sid in sheet.neighbor_sheet_ids:
                if self.sheet_objs[sid].color_id:
                    neighbor_colors.add(self.sheet_objs[sid].color_id)
            candidate_colors = set()
            for i in range(self.color_num):
                # keep rad color reserved
                if i == 0:
                    continue
                if i in neighbor_colors:
                    continue
                candidate_colors.add(i)
            if not candidate_colors:
                self.color_num += 1
                candidate_colors.add(self.color_num)
            # print(list(candidate_colors))
            color_list = list(candidate_colors)
            picked_color = random.choice(color_list)
            # picked_color = list(candidate_colors)[int(len(candidate_colors) / 2)]
            sheet.color_id = picked_color

        # for sheet in self.sheet_objs:
        #     for sid in sheet.neighbor_sheet_ids:
        #         if sheet.color_id == self.sheet_objs[sid].color_id:
        #             print(sheet.color_id)
        #             print("using same color !!!!!!!!!!!!")

    def element_check(self):
        # check section
        sheet = self.sheet_objs[4]
        cell = self.mesh.Cells[1026]
        print(f"cell eids : {cell.Eids}")
        print(f"vert edges : {self.mesh.Vertices[826].neighboring_Eids}")
        for eid in self.mesh.Vertices[826].neighboring_Eids:
            edge = self.mesh.Edges[eid]
            print(f"edge {eid} parallel edges")
            print(edge.parallels)
            for ep in edge.parallels:
                eee = self.mesh.Edges[ep]
                print(f"edge {eid} parallel edge {ep}'s parallel edges")
                print(eee.parallels)
            print("---")
        print(f"cell in sheet eids : {check_common_elements(sheet.parallel_eids, cell.Eids)}")

        # check section done

    def get_largest_sheet_ids(self):
        max_sids = set()
        max_cell_size = 0
        for i, se in enumerate(self.sheet_objs):
            sheet_size = len(se.cells)
            if sheet_size > max_cell_size:
                max_sids = set()
                max_cell_size = sheet_size
            if sheet_size == max_cell_size:
                max_sids.add(i)
        return max_sids

    def get_size_ranked_imperfect_sheet_ids(self):
        imperfect_sids = self.get_imperfect_sheet_ids()
        sheet_size_dict = {i: 0 for i in imperfect_sids}
        for i in imperfect_sids:
            se = self.sheet_objs[i]
            sheet_size = len(se.cells)
            sheet_size_dict[i] = sheet_size
        return sorted(sheet_size_dict)

    def get_imperfect_sheet_ids(self):
        imperfect_sids = [s.sheet_id for s in self.sheet_objs if not s.is_perfect]
        return imperfect_sids

    def get_perfect_sheet_ids(self):
        perfect_sids = [s.sheet_id for s in self.sheet_objs if s.is_perfect]
        return perfect_sids

    def get_size_ranked_sheet_ids(self):
        sheet_size_dict = {i: 0 for i in range(len(self.sheet_objs))}
        for i in sheet_size_dict:
            se = self.sheet_objs[i]
            sheet_size = len(se.cells)
            sheet_size_dict[i] = sheet_size
        return sorted(sheet_size_dict)

    def mesh_cover_max_sheet_set(self):
        grouped_sheet_ids = set()
        visited_cells = set()
        hex_cells = set(self.mesh.get_hexa_cell_id_list())
        unvisited_hex_cell = hex_cells
        ranked_sids = self.get_size_ranked_sheet_ids()
        # remove self-intersecting sheets
        self_intersecting_sids = set()
        for sid in ranked_sids:
            sheet = self.sheet_objs[sid]
            if sheet.self_intersecting_cids:
                self_intersecting_sids.add(sid)
        # remove
        # for sid in self_intersecting_sids:
        #     ranked_sids.remove(sid)
        candidate_sids = [ranked_sids[0]]
        while candidate_sids:
            sid = candidate_sids.pop()
            sheet = self.sheet_objs[sid]
            ranked_sids.remove(sid)
            grouped_sheet_ids.add(sid)
            visited_cells.update(sheet.cells)
            unvisited_hex_cell = unvisited_hex_cell.difference(visited_cells)
            if not unvisited_hex_cell:
                break
            if not ranked_sids:
                break
            # find next sheet
            overlap_cell_number = []
            for nsid in ranked_sids:
                n_sheet = self.sheet_objs[nsid]
                overlap_cell_n = len(check_common_elements(n_sheet.cells, visited_cells))
                overlap_cell_number.append(overlap_cell_n)
            # next number
            if 0 in overlap_cell_number:
                indexes = overlap_cell_number.index(0)
                candidate_sids.append(ranked_sids[indexes])
            else:
                min_pos = overlap_cell_number.index(min(overlap_cell_number))
                candidate_sids.append(ranked_sids[min_pos])
        return grouped_sheet_ids

    # connected sheets : two sheets share at least one parallel edge
    def get_sheet_connected_sheets(self, sheet_id):
        connected_sheet_ids = set()
        sheet = self.sheet_objs[sheet_id]
        for fid in sheet.boundary_fids:
            if fid in sheet.wall_fids:
                continue
            cur_face = self.mesh.Faces[fid]
            for sid in cur_face.neighboring_sheet_ids:
                if sid == sheet_id:
                    continue
                tmp_sheet = self.sheet_objs[sid]
                # two sheets share parallel edges
                if not check_common_elements(sheet.parallel_eids, tmp_sheet.parallel_eids):
                    continue
                connected_sheet_ids.add(sid)
        return connected_sheet_ids

