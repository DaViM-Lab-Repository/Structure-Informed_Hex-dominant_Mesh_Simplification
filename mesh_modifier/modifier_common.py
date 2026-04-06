import numpy as np
from mesh_structure.mesh_common import mixed_product, cross
from mesh_analysis.scaled_jacobian import HexaScaledJacobian
from base_complex.base_complex_common import create_hybrid_base_complex

# interpolate between two points.
def interpolate(v1, v2, fraction):
    return [v1[0] + fraction * (v2[0] - v1[0]),
            v1[1] + fraction * (v2[1] - v1[1]),
            v1[2] + fraction * (v2[2] - v1[2])]


class ModifierCommon(HexaScaledJacobian):
    def __init__(self, mesh, ref_surface_projector, target_edge_len=-1,
                 edge_delta=0.1, deep_copy_flag=True):
        HexaScaledJacobian.__init__(self, mesh, ref_surface_projector, deep_copy_flag)
        if target_edge_len == -1:
            self.target_edge_len = mesh.get_average_edge_length()
        else:
            self.target_edge_len = target_edge_len
        self.edge_delta = edge_delta

    # 0 : not movable
    # 1 : movable
    def is_edge_collapsible(self, eid):
        # move_flag = self.check_edge_vids_movement(self.mesh.Edges[eid].Vids, eid)
        move_flag = self.check_edge_collapsible_feature_count(eid)
        if 1 in move_flag:
            return True
        return False

    def check_edge_collapsible_feature_count(self, eid):
        edge = self.mesh.Edges[eid]
        v_flag = []
        for vid in edge.Vids:
            vert_m = self.check_vertex_movement(vid, eid)
            if vert_m < 2:
                v_flag.append(1)
            else:
                v_flag.append(0)
        return v_flag

    # tri face vertex ids: [v0, v1, v2]
    # new_position : new position of v0
    # tet list (xyz) : [v0, new_position, v1, v2]
    def get_tet_volume(self, tri, new_position):
        vertex = self.mesh.Vertices[tri[0]]
        # vid to vertex position
        tet_vertex = []
        for nvid in tri:
            position = self.mesh.Vertices[nvid].xyz()
            tet_vertex.append(np.array(position))

        tet_vertex.insert(1, new_position)
        # mixed product may be negative
        volume = np.abs(mixed_product(tet_vertex[0], tet_vertex[1], tet_vertex[2], tet_vertex[3]))
        return volume

    # 0 : not movable
    # 1 : movable
    # def check_vertex_movement(self, vid, new_position):
    #     # if there is a tet created between is_boundary face with old vertex and new merged position
    #     # the vertex should not be moved.
    #     # to avoid the volumn change of input model.
    #     vertex = self.mesh.Vertices[vid]
    #     # all internal vertices can be moved
    #     # 1 mean can move
    #     if not vertex.is_boundary:
    #         return 1
    #
    #     projected_vid, mv = self.project_to_surface(vid, new_position)
    #
    #     dis = np.linalg.norm(new_position - projected_vid)
    #     if (dis >= self.target_edge_len * self.edge_delta) or (not mv):
    #         return 0
    #     return 1

    # 1 is moveable
    # 0 is fixed
    def check_edge_vids_movement(self, edge_vid_pair, edge_id):
        # self.detect_sharp_vertex()
        # edge = self.mesh.Edges[edge_id]
        # if not edge.is_sharp:
        #     return [1, 1]
        v0 = self.mesh.Vertices[edge_vid_pair[0]]
        v1 = self.mesh.Vertices[edge_vid_pair[1]]
        # only when two vertices are is_boundary may change the volume of model
        if (not v0.is_boundary) and (not v1.is_boundary):
            return [1, 1]
        if v0.is_boundary and not v1.is_boundary:
            return [1, 0]
        if v1.is_boundary and not v0.is_boundary:
            return [0, 1]
        v0m = self.check_vertex_movement(edge_vid_pair[0], edge_id)  # v0 move to v1
        v1m = self.check_vertex_movement(edge_vid_pair[1], edge_id)  # v1 move to v0
        v0m = (v0m + 1) % 3
        v1m = (v1m + 1) % 3
        if v0m == 2 or v1m == 2:
            if v0m == v1m:
                return 0, 0
            if v1m == 2:
                t1 = 1 if v0m == 0 else 0
                return v0m, t1
            # v0m == 2
            t0 = 1 if v1m == 0 else 0
            return t0, v1m
        return v0m, v1m

def get_sandbox_score(sandbox_info):
    # ======================================
    # display all output
    #
    # ======================================
    # show_info = True
    # if show_info:
    #     print(f"candidate sheet {sheet_id} info : ")
    #     print(f"non hex cell removing rate : {sheet_info["removed_non_hex_rate"]}")
    #     print(f"non hex cell new creating rate : {sheet_info["new_non_hex_rate"]}")
    #     print(f"parallel edge accept rate : {sheet_info["accepted_edge_rate"]}")
    #     print(f"vmesh SJ beofre : max - {sheet_info["max_sj_before"]} min - {sheet_info["min_sj_before"]}")
    #     print(f"vmesh SJ after : max - {sheet_info["max_sj_after"]} min - {sheet_info["min_sj_after"]}")
    #     print(f"does face keep close : {sheet_info["face_keep_close"]}")
    #     print(f"new face loop : {len(sheet_info["face_loop"])}")
    #     print(f"new traversal edge : {len(sheet_info["traversal_edge"])}")
    #     # print(f"new valence value : {sheet_info["new_valence_value"]}")
    #     print(f"component change : {sheet_info["component_change"]}")
    #     print(f"candidate sheet {sheet_id} info ... done")
    # if sheet_id == 6:
    #     return

    # ======================================
    # check acceptance
    # 1 is the better value
    # ======================================
    score = 0
    # manifold checking
    if (len(sandbox_info["traversal_edge"]) > 0
            or len(sandbox_info["face_loop"]) > 0
            or (not sandbox_info["face_keep_close"])):
        return -100

    # range 0 to 1
    if sandbox_info["accepted_edge_rate"] <= 0:
        return -100

    # range 0 to 1
    # if sandbox_info["min_sj_after"] < 0:
    #     return -100

    # if there are a vertex valence become high
    # for k, v in sandbox_info["new_valence_value"].items():
    #     if v > 0:
    #         return -100

    # does not accept to create new non-hex
    if sandbox_info["new_non_hex_rate"] != 1:
        return -100

    # score += sheet_info["accepted_edge_rate"]

    # range is -1 to 1
    score += sandbox_info["hex_rate_change"]

    # range -2 to 1
    score += sandbox_info["min_sj_after"] - sandbox_info["min_sj_before"]

    # range 0 to 1
    score += sandbox_info["removed_non_hex_rate"]
    # score += sheet_info["new_non_hex_rate"]

    # range [-inf to 1]
    # score += sheet_info["component_change"]
    score = round(score, 4)
    return score

def vmesh_worker(vmesh, eids, non_hex_cids, sheet_id):
    print("checking edges in sandbox for mesh merging operation ...")
    print(f"--- {len(eids)} candidate edges ...")
    output_dict = {
        "removed_non_hex_rate": -1,
        "new_non_hex_rate": -1,
        "accepted_edge_rate": -1,
        "min_sj_before": -1,
        "max_sj_before": -1,
        "min_sj_after": -1,
        "max_sj_after": -1,
        "face_keep_close": -1,
        "face_loop": [-1],
        "traversal_edge": [-1],
        "new_valence_value": -1,
        "before_hbc": -1,
        "after_hbc": -1,
        "component_change": -1,
        "hex_rate_change" : -1
    }

    vmesh.create_sandbox_mesh(eids)

    # # check traversal edges
    # traversal_eids = vmesh.sandbox_mesh.check_edge_manifold_2()
    # if len(traversal_eids) > 0:
    #     output_dict["traversal_edge"] = traversal_eids
    #     return output_dict

    # directly merge all parallel edges in the mesh
    res = vmesh.merge_mesh()

    # ======================================
    # check whether merge is success or not
    # =====================================
    if res is None:
        # just to make sure the sheet been skipped
        output_dict["face_keep_close"] = False
        return output_dict
    # ======================================
    # check mesh manifolds
    #
    # ======================================
    # boolean
    face_keep_close = vmesh.are_all_face_closed()
    # set() new create loop
    face_loop = vmesh.track_face_loop()
    # set() new create traversal edge
    traversal_edge = vmesh.track_traversal_edges()

    output_dict["face_keep_close"] = face_keep_close
    output_dict["face_loop"] = face_loop
    output_dict["traversal_edge"] = traversal_edge

    if (len(output_dict["traversal_edge"]) > 0
            or len(output_dict["face_loop"]) > 0
            or (not output_dict["face_keep_close"])):
        return output_dict

    # ======================================
    # check parallel edge merger rate
    #
    # ======================================
    accepted_edge = vmesh.accepted_eids
    accepted_edge_rate = len(accepted_edge) / len(eids)
    output_dict["accepted_edge_rate"] = accepted_edge_rate
    if accepted_edge_rate <= 0:
        return output_dict

    # ======================================
    # check non hex cell keeping rate
    #
    # ======================================
    keeped_cids = set()
    for i in non_hex_cids:
        res = vmesh.check_cid_in_output(i)
        if res > -1:
            if vmesh.check_cid_in_output(i) == 0:
                keeped_cids.add(i)
    if len(non_hex_cids) == 0:
        keeped_cids_rate = 0
    else:
        keeped_cids_rate = len(keeped_cids) / len(non_hex_cids)
    output_dict["removed_non_hex_rate"] = 1 - keeped_cids_rate

    # ======================================
    # check new non hex creating rate
    #
    # ======================================
    new_non_hex = vmesh.get_new_non_hex()
    new_non_hex_rate = len(new_non_hex) / len(vmesh.output_mesh.Cells)
    output_dict["new_non_hex_rate"] = 1 - new_non_hex_rate

    # ======================================
    # check scaled jacob change
    #
    # ======================================

    # values before
    min_sj_before = vmesh.sandbox_scaled_jacob.min_jacobian
    max_sj_before = vmesh.sandbox_scaled_jacob.max_jacobian
    output_dict["min_sj_before"] = min_sj_before
    output_dict["max_sj_before"] = max_sj_before

    # values after
    vmesh.track_scaled_jacobian()
    min_sj_after = vmesh.merged_mesh_sj.min_jacobian
    max_sj_after = vmesh.merged_mesh_sj.max_jacobian
    output_dict["min_sj_after"] = min_sj_after
    output_dict["max_sj_after"] = max_sj_after

    # ======================================
    # check mesh valence
    #
    # ======================================
    new_valence_value = vmesh.track_valence()
    output_dict["new_valence_value"] = new_valence_value
    # ======================================
    # check mesh hybrid base complex
    #
    # ======================================
    if len(vmesh.sandbox_mesh.Cells):
        before_hex = len(vmesh.sandbox_mesh.get_hexa_cell_id_list()) / len(vmesh.sandbox_mesh.Cells)
    else:
        before_hex = 0
    if len(vmesh.output_mesh.Cells):
        after_hex = len(vmesh.output_mesh.get_hexa_cell_id_list()) / len(vmesh.output_mesh.Cells)
    else:
        after_hex = 0
    output_dict["hex_rate_change"] = after_hex - before_hex
    # ======================================
    # check mesh hybrid base complex
    #
    # ======================================
    # # input
    # print(f"input {sheet_id} hybrid base complex before merge ...")
    # before_hbc = create_hybrid_base_complex(vmesh.sandbox_mesh)
    # output_dict["before_hbc"] = before_hbc
    # # output
    # print(f"input {sheet_id} hybrid base complex after merge ...")
    # after_hbc = create_hybrid_base_complex(vmesh.output_mesh)
    # output_dict["after_hbc"] = after_hbc
    # # compare component number
    # component_change = len(before_hbc.Cells) - len(after_hbc.Cells)
    # # assume we always wish to obtain a singularity free mesh.
    # # for a mesh idea component number is 1
    # component_change = component_change / (len(before_hbc.Cells) - 1)
    # output_dict["component_change"] = component_change
    return output_dict


