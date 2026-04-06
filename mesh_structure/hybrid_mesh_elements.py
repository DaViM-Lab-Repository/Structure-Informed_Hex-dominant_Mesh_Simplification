#
# marked to be removed later
# no model should use this file
#

from mesh_structure.mesh_elements import Vertex, Face, Edge, Cell


class ComponentBase:
    def __init__(self):
        self.color = 0  # keep use new color
        self.old_color = -1  # update when merge to neighbor sheets
        # ------------------------------------------
        # super element attributes
        # ------------------------------------------
        # the basic member of this element is saved in basic_elements
        self.basic_elements = []
        # for a super element
        # connect elements type
        # for edge is vert
        # for face is edge
        # for cell is face
        self.connect_elements = []
        # if a element is basic element
        # use super id to find corresponding super element
        # a basic element can has multiple super elements
        self.super_ids = set()

        # true if the element is super component element
        self.is_super = False

        # # base complex component attr
        # self.component_id = -1
        # for t-mesh, mesh element may include in more than one component elements
        self.component_ids = set()

    def is_component(self):
        return len(self.component_ids) != 0

    def add_basic_element_ids(self, element_ids):
        for i in element_ids:
            if i in self.basic_elements:
                continue
            self.basic_elements.append(i)

    # connect element is n-1 cell
    # for example,
    # a connect element of a face (2 cell) must be a vertex (1 cell)
    def add_connect_element_ids(self, element_ids):
        for i in element_ids:
            if i in self.connect_elements:
                continue
            self.connect_elements.append(i)


class HybridCell(Cell, ComponentBase):
    def __init__(self, element_id, cids = []):
        Cell.__init__(self, element_id=element_id, vids=[], eids=[], fids=[])
        ComponentBase.__init__(self)
        self.cids_patch = cids
        self.face_eids = {}


class HybridFace(Face, ComponentBase):
    def __init__(self, element_id, fids = [], is_boundary = False):
        Face.__init__(self, element_id, vids=[], eids=[])
        ComponentBase.__init__(self)
        self.fids_patch = fids
        self.is_boundary = is_boundary
        self.neighboring_sheet_ids = set() # store base complex sheet ids
        self.ranked_predicted_valence_eids = {}


class HybridEdge(Edge, ComponentBase):
    def __init__(self, element_id, es_link = [], is_boundary = False):
        Edge.__init__(self, element_id, vids=[])
        ComponentBase.__init__(self)
        self.es_link = es_link
        self.vs_link = []
        self.is_boundary = is_boundary


class HybridVert(Vertex, ComponentBase):
    def __init__(self, element_id, mesh_vid = -1, xyz = [-1,-1,-1], is_boundary = False):
        Vertex.__init__(self, element_id, coordinate=xyz)
        self.mesh_vid = mesh_vid
        ComponentBase.__init__(self)
        self.is_boundary = is_boundary


class CandidateNonHexaCell:
    def __init__(self, element_id, cid):
        self.element_id = element_id
        self.cid = cid
        self.merge_eids = []
        self.candidate_fids = []
        self.candidate_neighboring_hexa_cids = [] # neighbor with the candidate fids
        self.parallel_sids = {} # sid : parallel eids
        self.neighboring_sids = {} # sid : hexa cids

    def __str__(self):
        info = f"""
        {'-'*40}
        # element_id : {self.element_id}
        # cid : {self.cid}
        # merge eids : {self.merge_eids}
        # candidate fids : {self.candidate_fids}
        # candidate neighboring hexa cids : {self.candidate_neighboring_hexa_cids}
        # parallel sid : {self.parallel_sids}
        # neighbor sids : {self.neighboring_sids}
        {'-'*40}
        """
        return info


class ParallelSheetAdjacencyInfo:
    def __init__(self, sid):
        self.parallel_sid = sid
        self.parallel_candidate_non_hexa_cids = {}
        self.neighbor_sids = {} # {sid : corresponding non hexa cids}
        self.cell_merge_groups = []

    def add_neighbor_sid_correspond_non_hex_cids(self, neighbor_sid, non_hexa_cids):
        if neighbor_sid in self.neighbor_sids:
            self.neighbor_sids[neighbor_sid].update(non_hexa_cids)
        else:
            self.neighbor_sids[neighbor_sid] = set(non_hexa_cids)


# base complex sheet only contain hexa component cell
# a hexa component cell may include few non hexa elements
class HybridSheet:
    def __init__(self, sid):
        self.sid = sid
        self.parallel_eids = []
        self.boundary_component_fids = set() # sheet is_boundary component fids
        self.wall_component_fids = [] # the faces that does not contain parallel edge
        self.separate_wall_component_fids = [] # each column is a set of fid in same wall
        self.separate_wall_neighbor_sids = []
        self.hexa_component_cids = [] # only contain hexa base complex component
        self.neighbor_sheet_ids = set()
        self.full_neighbor_sheet_ids = set() # all member are neighboring with a sheet in this list
        self.partial_neighbor_sheet_ids = set() # part of members are neighboring with a sheet in this list
        self.neighbor_non_hexa_component_cids = []
