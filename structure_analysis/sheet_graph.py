import numpy as np


class graph_element:
    def __init__(self):
        pass

# class sheet_connectivity:
#     def __init__(self, sheet_id):
#         self.sheet_id = sheet_id
#         self.sheet_non_hex = set()
#         self.neighboring_sheets = set()
#         self.parallel_sheets = set()
#
#
# class non_hex_sheet_connectivity:
#     def __init__(self, non_hex_cid):
#         self.cid = non_hex_cid
#         self.neighboring_sheets = set()


# sheet class for the neighboring information
class SheetGraph:
    def __init__(self, sheet_extraction):
        self.sheet_extraction = sheet_extraction
        self.mesh = sheet_extraction.mesh
        self.cid_element_id_map = dict()
        # weight : 1 is sheet, 2 is non-hex cell
        self.element_list = dict()
        self.element_connectivity = dict()

    def build_graph(self):
        self.init_element_list()
        self.build_element_connectivity()

    def init_element_list(self):
        self.cid_element_id_map = dict()
        # weight : 1 is sheet, 2 is non-hex cell
        self.element_list = dict()
        self.element_connectivity = dict()
        # pust sheet into list
        for i in range(len(self.sheet_extraction.sheet_objs)):
            element_id = len(self.element_list)
            # [id, weight]
            self.element_list[element_id] = {"id": i, "weight": 1}
        # put non-hex into list
        for cid, cell in self.mesh.Cells.items():
            if cell.is_hexa():
                continue

            element_id = len(self.element_list)
            self.element_list[element_id] = {"id": cid, "weight": 2}
            # non hex cell id map to element id
            self.cid_element_id_map[cid] = element_id
        # init connectivity list
        self.element_connectivity = {i: {"sheet": set(), "non_hex": set()} for i in self.element_list.keys()}

    def build_element_connectivity(self):
        self.build_sheet_connectivity()
        self.build_non_hex_cell_connectivity()
        self.build_sheet_non_hex_connectivity()

    def add_neighbor_ids_to_connectivity(self, element_id, neighbor_ids, is_sheet=False):
        if is_sheet:
            self.element_connectivity[element_id]["sheet"].update(neighbor_ids)
        else:
            self.element_connectivity[element_id]["non_hex"].update(neighbor_ids)

    def build_sheet_connectivity(self):
        for i, value in self.element_list.items():
            # skip non hex
            if value["weight"] != 1:
                continue
            connected_sheet_ids = self.sheet_extraction.get_sheet_connected_sheets(i)
            self.add_neighbor_ids_to_connectivity(i, connected_sheet_ids, True)

    def build_non_hex_cell_connectivity(self):
        # non hex to non hex
        for i, value in self.element_list.items():
            if value["weight"] != 2:
                continue
            cid = value["id"]
            for eid in self.mesh.Cells[cid].Eids:
                ncids = self.mesh.get_edge_neighbor_non_hex_cids(eid)
                neighboring_element_ids = set()
                for ncid in ncids:
                    if ncid == cid:
                        continue
                    eid = self.cid_element_id_map[ncid]
                    neighboring_element_ids.add(eid)
                self.add_neighbor_ids_to_connectivity(i, neighboring_element_ids, False)

    # build non hex to sheet
    # sheet.non_hexa_cids
    def build_sheet_non_hex_connectivity(self):
        for i, value in self.element_list.items():
            # skip non hex
            if value["weight"] != 1:
                continue
            # convert non hex cids to element ids
            cell_ids = self.sheet_extraction.sheet_objs[i].non_hexa_cids
            tmp_element_ids = set()
            for cid in cell_ids:
                eid = self.cid_element_id_map[cid]
                tmp_element_ids.add(eid)
            # add the connected non hex to sheet
            self.add_neighbor_ids_to_connectivity(i, tmp_element_ids,
                                                  is_sheet=False)
            # assign connected sheet to non_hex cells
            for eid in tmp_element_ids:
                self.element_connectivity[eid]["sheet"].add(i)

    def get_element_center(self, element_id):
        element = self.element_list[element_id]
        t = element["weight"]
        vids = set()
        if t == 1:
            for cid in self.sheet_extraction.sheet_objs[element_id].cells:
                cell = self.mesh.Cells[cid]
                vids.update(cell.Vids)
        else:
            cid = self.element_list[element_id]["id"]
            cell = self.mesh.Cells[cid]
            vids.update(cell.Vids)
        # center position
        center = np.array([0., 0., 0.])
        for vid in vids:
            xyz = self.mesh.Vertices[vid].xyz()
            center += np.asarray(xyz)
        center = center / len(vids)
        return center







