from mesh_structure.mesh_elements import ElementBase, BlenderProperties


class SingularityVert(ElementBase, BlenderProperties):
    def __init__(self, element_id, mesh_id, element_type=1):
        super().__init__(element_id, element_type)
        self.init_attrs()
        self.mesh_id = mesh_id


    def init_attrs(self):
        # self.id = -1
        # self.mesh_id = -1
        self.is_boundary = False
        self.fake = False


class SingularityEdge(ElementBase, BlenderProperties):
    def __init__(self, element_id, element_type=2):
        super().__init__(element_id, element_type)
        self.init_attrs()


    def init_attrs(self):
        self.start_end_vids = [] # singular vid
        self.is_boundary = False
        self.fake = False
        self.es_link = []  # hex e id
        self.vs_link = []  # hex v id
        self.is_circle = False
        self.component_eid_link = [] # base-complex es, one or more base-complex edges compose one singular edge
        self.separated_face_patch_ids = set()
        # self.neighborComponentCidsGroups = []
