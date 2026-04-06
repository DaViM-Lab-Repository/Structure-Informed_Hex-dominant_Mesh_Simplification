import numpy as np
from mesh_structure.mesh_common import check_common_elements
from mesh_modifier.modifier_common import interpolate
from mesh_structure.multi_level_hybrid_mesh import MultiLevelHybridMesh
import math


# for non hex element
# split edge but not split cell
# for hex
# split element
class MeshRefinement:
    def __init__(self, mesh, target_edge_length, target_cell_num):
        self.mesh = mesh
        self.target_edge_length = target_edge_length
        self.target_cell_num = target_cell_num
        self.hex_cids = self.mesh.get_hexa_cell_id_list()
        # eid : interpolated eids
        # from v0 to v1
        # fid in new_faces = fid - len(self.mesh.Faces)
        self.new_faces = []
        self.new_cell_fids = []
        self.interpolated_edges = {}
        self.interpolated_faces = {}
        self.interpolated_cells = {}
        # for high resolution new edge
        # {"vid" : [], "resolution": i} (i > 1)
        self.high_resolution_new_edges = []
        # cell new fids just for cell
        # check whether a face is created or not
        self.in_cell_new_fids = []

    def reset_all_parameters(self):
        # avoid incorrect usage
        self.new_faces = []
        self.new_cell_fids = []
        self.interpolated_edges = {}
        self.interpolated_faces = {}
        self.interpolated_cells = {}
        # for high resolution new edge
        # {"vid" : [], "resolution": i} (i > 1)
        self.high_resolution_new_edges = []
        # cell new fids just for cell
        # check whether a face is created or not
        self.in_cell_new_fids = []

    # refine edges are the edges that marked to be refined
    def need_refine_mesh(self):
        print("--------------------- refinement - check edge length ------------------------")
        print(f"target edge length : {self.target_edge_length}")
        print(f"current average edge length : {self.mesh.get_average_edge_length()}")
        self.update_refine_flag()
        # must get mesh average edge length first
        # since the function will update edge length
        mesh_average_edge_length = self.mesh.get_average_edge_length()
        # average edge length for all refine edges
        average_refine_edge_length = 0
        count = 0
        for eid, edge in self.mesh.Edges.items():
            if not edge.need_refine:
                continue
            count += 1
            average_refine_edge_length += edge.length
        if count:
            average_refine_edge_length /= count
        else:
            return False
        # if average_refine_edge_length >= (1.2 * self.target_edge_length):
        #     return True
        # else:
        #     return False
        # largest edge length
        largest_edge_length = 0
        for eid, edge in self.mesh.Edges.items():
            if not edge.need_refine:
                continue
            if edge.length > largest_edge_length:
                largest_edge_length = edge.length
        weighted_edge_length = 0.4 * largest_edge_length + 0.6 * average_refine_edge_length
        print(f"average_refine_edge_length : {average_refine_edge_length}")
        print(f"largest_edge_length : {largest_edge_length}")
        print(f"wrighted edge length : {weighted_edge_length}")
        print("--------------------- refinement - check edge length ------------------------")
        # debug without edge length control
        return True
        # with edge length control
        # if weighted_edge_length >= 1.6 * self.target_edge_length:
        #     return True
        # else:
        #     return False

    # refine cells
    def get_refined_mesh(self, multi_iteration_refinement=True):
        # if sheet average edge length < 1.5 mesh average edge length
        # return input mesh
        if not self.need_refine_mesh():
            return self.mesh
        # else refine the mesh
        self.refine_edges()
        self.refine_faces()
        self.refine_all_hex_cells()
        new_mesh = self.create_mesh(multi_iteration_refinement)
        return new_mesh

    # ----------------------------------------------------
    def update_refine_flag(self):
        current_cell_number = len(self.mesh.Cells)
        capability = self.target_cell_num - current_cell_number
        if capability < 0:
            return

        self.mesh.clean_visited()
        self.refine_hex_regions = []
        self.refine_edge_regions = []

        # ----------------
        # --- only split region
        # ----------------
        # return
        for eid, edge in self.mesh.Edges.items():
            if edge.visited:
                continue
            if edge.need_refine:
                eg, cg = self.update_refine_in_connected_hex_region(eid)
                self.refine_edge_regions.append(eg)
                self.refine_hex_regions.append(cg)
        # print("----- refine edge groups")
        # print(self.refine_edge_regions)
        # print("------ regine cell groups")
        # print(self.refine_hex_regions)
        remined_region_ids = []
        for i, cg in enumerate(self.refine_hex_regions):
            # without cell capacity control
            remined_region_ids.append(i)
            capability = capability - len(cg)
            # with cell capacity control
            # if len(cg) <= 1.1 * capability:
            #     remined_region_ids.append(i)
            #     capability = capability - len(cg)
        # reset refine edges
        for i, eg in enumerate(self.refine_edge_regions):
            if i in remined_region_ids:
                continue
            for eid in eg:
                edge = self.mesh.Edges[eid]
                edge.need_refine = False
                edge.resolution = 1

    # def update_refine_iterator(self, eid):
    #     eid_stack = [eid]
    #     edge_resolution = self.mesh.Edges[eid].resolution
    #     while eid_stack:
    #         cur_eid = eid_stack.pop()
    #         edge = self.mesh.Edges[cur_eid]
    #         if edge.visited:
    #             continue
    #         edge.visited = True
    #         # update information
    #         edge.need_refine = True
    #         edge.resolution = edge_resolution
    #         # add other edges
    #         eid_stack.extend(edge.parallels)
    #     return 0

    def update_refine_in_connected_hex_region(self, start_eid):
        eid_stack = [start_eid]
        edge = self.mesh.Edges[start_eid]
        edge_resolution = edge.resolution

        region_parallel_eids = set()
        region_hex_cids = check_common_elements(edge.neighboring_Cids, self.hex_cids)
        while eid_stack:
            eid = eid_stack.pop()
            edge = self.mesh.Edges[eid]
            if edge.visited:
                continue
            if not check_common_elements(edge.neighboring_Cids, region_hex_cids):
                continue
            edge.visited = 1
            # update information
            edge.need_refine = True
            edge.resolution = edge_resolution
            region_parallel_eids.add(eid)

            # add edge neighbor hex into region
            neighbor_hex = check_common_elements(edge.neighboring_Cids, self.hex_cids)
            region_hex_cids.update(neighbor_hex)
            # next edge
            next_parallel = edge.parallels
            eid_stack.extend(next_parallel)
        return region_parallel_eids, region_hex_cids

    def refine_edges(self):
        print("refining edges ...")
        print(f'vertex number (before) : {len(self.mesh.Vertices)}')
        self.update_refine_flag()
        for eid, edge in self.mesh.Edges.items():
            if not edge.need_refine:
                continue
            if eid in self.interpolated_edges:
                continue
            if edge.resolution < 2:
                edge.need_refine = False
                continue
            # new edge is not created
            # new edge could be found by using new vid in new mesh
            self.interpolated_edges[eid] = {"eid": [], "vid": []}
            # edge resolution = edge number
            # edge resolution + 1 = vertex number
            split_num = 2
            new_vid = -1
            for i in range(1, split_num):
                frac = i / split_num
                v0 = self.mesh.Vertices[edge.Vids[0]]
                v1 = self.mesh.Vertices[edge.Vids[1]]
                new_vert = interpolate(v0.xyz(), v1.xyz(), frac)
                # add to mesh
                new_vid = len(self.mesh.Vertices)
                self.mesh.add_vertex_element(new_vid, new_vert)
                # add to list
                self.interpolated_edges[eid]["vid"].append(new_vid)
            # if edge need be further split, add it into high_resolution_new_edges
            new_resolution = math.ceil(edge.resolution / 2.0)
            if new_resolution > 1:
                for vid in edge.Vids:
                    new_edge = {"vid": [vid, new_vid], "resolution": new_resolution}
                    self.high_resolution_new_edges.append(new_edge)
            # self.interpolated_edges[eid] = [edge.Vids[1]]
        print(f'vertex number (after) : {len(self.mesh.Vertices)}')
        print("refining edges ... done")

    # ----------------------------------------------------
    def is_face_neighbor_with_hex(self, fid):
        face = self.mesh.Faces[fid]
        for cid in face.neighboring_Cids:
            cell = self.mesh.Cells[cid]
            if cell.is_hexa():
                return True
        return False

    def refine_faces(self):
        print("refining faces ...")
        print(f'vertex number (before) : {len(self.mesh.Vertices)}')
        print(f'face number (before) : {len(self.mesh.Faces)}')
        self.update_faces_refine_flag()
        for fid, face in self.mesh.Faces.items():
            if not face.need_refine:
                continue
            if not face.is_quad():
                continue
            if not self.is_face_neighbor_with_hex(fid):
                continue
            self.interpolated_faces[fid] = {"fid": [], "vid": []}
            re = self.get_face_refined_eids(fid)
            if len(re) == 2:
                self.refine_face_type_1(fid)
            if len(re) == 4:
                self.refine_face_type_2(fid)
        # update all not refined faces
        self.update_all_not_refined_faces()
        # add face into mesh
        for fvids in self.new_faces:
            new_fid = len(self.mesh.Faces)
            self.mesh.add_face_element(new_fid, fvids, eids=[])
        print(f'vertex number (after) : {len(self.mesh.Vertices)}')
        print(f'face number (after) : {len(self.mesh.Faces)}')
        print("refining faces ... done")

    # ----------------------------------------------------
    def refine_all_hex_cells(self):
        print("refining cells ...")
        print(f'face number (before) : {len(self.mesh.Faces)}')
        print(f'cell number (before) : {len(self.mesh.Cells)}')
        self.update_cell_refine_flag()
        # re init new_faces list to save new faces that created in cell refine process
        self.new_faces = []
        for cid, cell in self.mesh.Cells.items():
            if cell.need_refine:
                self.interpolated_cells[cid] = {"cid": [], "fid": [], "vid": []}
            self.refine_hex_cell(cid)
        # add face into mesh
        new_fvids = self.new_faces
        for fvids in new_fvids:
            new_fid = len(self.mesh.Faces)
            self.mesh.add_face_element(new_fid, fvids, eids=[])
        # add new cells into mesh
        for ncf in self.new_cell_fids:
            new_cid = len(self.mesh.Cells)
            # self.mesh.add_cell_element(new_cid, [], [], new_cell_fids)
            # cid, vids, eids, fids
            self.mesh.add_cell_element(new_cid, [], [], ncf)
        print(f'face number (after) : {len(self.mesh.Faces)}')
        print(f'cell number (after) : {len(self.mesh.Cells)}')
        print("refining cells ... done")

    # ----------------------------------------------------
    # if all four edge of a face need to be refined
    # the face need to be refined.
    def update_faces_refine_flag(self):
        for fid, face in self.mesh.Faces.items():
            face.need_refine = False
            refine_edge_count = 0
            for eid in face.Eids:
                edge = self.mesh.Edges[eid]
                if edge.need_refine:
                    refine_edge_count += 1
                    # face.need_refine = True
                    # break
            if refine_edge_count and (refine_edge_count % 2 == 0):
                face.need_refine = True

    def add_new_faces(self, new_face_vid):
        # check_new_faces
        for i, face in enumerate(self.new_faces):
            if set(new_face_vid) == set(face):
               return i 
        # add new face to list
        new_fid = len(self.mesh.Faces) + len(self.new_faces)
        self.new_faces.append(new_face_vid)
        return new_fid

    # update face vids and eids
    # if edge in a face is refined
    # especially for faces in the non hex elements
    def update_all_not_refined_faces(self):
        for eid in self.interpolated_edges:
            nfids = self.mesh.Edges[eid].neighboring_Fids
            for fid in nfids:
                if fid in self.interpolated_faces:
                    continue
                self.update_face_vids(fid)

    def update_face_vids(self, fid):
        face = self.mesh.Faces[fid]
        new_fvids = [v for v in face.Vids]
        for eid in face.Eids:
            if eid not in self.interpolated_edges:
                continue
            edge = self.mesh.Edges[eid]
            e_vids = edge.Vids
            first_vid_index = -1
            for i, vid in enumerate(new_fvids):
                if (vid not in e_vids) or first_vid_index != -1:
                    continue
                first_vid_index = i
                # for the edge that build by v[0] and v[-1]
                # add new vert at frist or last position
                p = i + 1
                if (i == 0) and new_fvids[-1] in e_vids:
                    p = i

                middle_vids = self.interpolated_edges[eid]["vid"]
                for mvid in middle_vids:
                    if mvid in new_fvids:
                        continue
                    new_fvids.insert(p, mvid)
                    p += 1
        # print("-------")
        # print(face.Vids)
        # print(new_fvids)
        face.Vids = new_fvids

    # refine faces
    def refine_face_type_1(self, fid):
        face = self.mesh.Faces[fid]
        if not face.need_refine:
            return
        if not face.is_quad():
            return
        for eid in face.Eids:
            edge = self.mesh.Edges[eid]
            if edge.need_refine:
                continue
            in_face_neids = check_common_elements(edge.neighboring_Eids, face.Eids)
            new_face_vid = []
            for i, tmp_neid in enumerate(in_face_neids):
                tmp_nedge = self.mesh.Edges[tmp_neid]
                # ---
                if i == 0:
                    start_v = check_common_elements(edge.Vids, tmp_nedge.Vids)
                    start_v = start_v.pop()
                    new_face_vid.append(start_v)
                # for problem address -----
                if tmp_neid not in self.interpolated_edges:
                    print("aaaaaaaa")
                    print(tmp_neid)
                    print(tmp_nedge.need_refine)
                    refined_eids = set()
                    for adfasdfeid in face.Eids:
                        eeeeeee = self.mesh.Edges[adfasdfeid]
                        if eeeeeee.need_refine:
                            refined_eids.add(adfasdfeid)
                        print(f"edge {adfasdfeid} neighbor eids : {eeeeeee.neighboring_Eids}")
                    print(refined_eids)
                    print(f"face neighboring cell {face.neighboring_Cids}")
                    for cid in face.neighboring_Cids:
                        cell = self.mesh.Cells[cid]
                        print(f"cell is hexa : {cell.is_hexa()}")
                    print(f"face neighboring fids : {face.neighboring_Fids}")
                # for problem address -----
                new_face_vid.append(self.interpolated_edges[tmp_neid]["vid"][0])
            for vid in edge.Vids:
                if vid != new_face_vid[0]:
                    new_face_vid.append(vid)
            # add
            new_fid = self.add_new_faces(new_face_vid)
            self.interpolated_faces[fid]["fid"].append(new_fid)

    def get_center_vert_xyz(self, element):
        # new vert
        new_xyz = np.array([0., 0., 0.])
        for i in element.Vids:
            new_xyz += np.array(self.mesh.Vertices[i].xyz())
        new_xyz /= len(element.Vids)
        mid_vid = len(self.mesh.Vertices)
        return mid_vid, new_xyz

    # refine only add points
    # add center point for the face
    def refine_face_type_2(self, fid):
        face = self.mesh.Faces[fid]
        if not face.need_refine:
            return
        if not face.is_quad():
            return
        # new vert
        mid_vid, new_xyz = self.get_center_vert_xyz(face)
        self.mesh.add_vertex_element(mid_vid, new_xyz)
        self.interpolated_faces[fid]["vid"].append(mid_vid)
        # new faces
        for vid in face.Vids:
            vert = self.mesh.Vertices[vid]
            neids = check_common_elements(vert.neighboring_Eids, face.Eids)
            new_face_vid = [vid]
            for i, ne in enumerate(neids):
                new_face_vid.append(self.interpolated_edges[ne]["vid"][0])
                if i == 0:
                    new_face_vid.append(mid_vid)
            # add
            new_fid = self.add_new_faces(new_face_vid)
            self.interpolated_faces[fid]["fid"].append(new_fid)

    def get_face_refined_eids(self, fid):
        face = self.mesh.Faces[fid]
        refined_eids = []
        for eid in face.Eids:
            if self.mesh.Edges[eid].need_refine:
                refined_eids.append(eid)
        return refined_eids

    # ----------------------------------------------------
    # cell need to be refined when
    # at least one edge need to be refined
    def update_cell_refine_flag(self):
        for cid, cell in self.mesh.Cells.items():
            cell.need_refine = False
            if not cell.is_hexa():
                continue
            for eid in cell.Eids:
                if self.mesh.Edges[eid].need_refine:
                    cell.need_refine = True
                    break

    def refine_hex_cell(self, cid):
        cell = self.mesh.Cells[cid]
        if not cell.is_hexa():
            return
        if not cell.need_refine:
            return
        # ------
        # hex cell refinement
        # ------
        # check duplicate new faces in a cell
        self.in_cell_new_fids = []
        # ----
        cell_refine_edge_groups = self.get_hex_parallel_group_refine_flag(cid)
        # if len(cell_refine_edge_groups) != 1:
        #     print("??????????????????????")
        #     print(cell_refine_edge_groups)
        if len(cell_refine_edge_groups) == 1:
            self.refine_cell_type_1(cell, cell_refine_edge_groups)
        if len(cell_refine_edge_groups) == 2:
            self.refine_cell_type_2(cell, cell_refine_edge_groups)
        if len(cell_refine_edge_groups) == 3:
            # print("------------------- splitting type 3 cell")
            self.refine_cell_type_3(cell, cell_refine_edge_groups)

    def get_hex_parallel_group_refine_flag(self, cid):
        pg = self.mesh.get_cell_parallel_groups(cid)
        refine_groups = []
        for g in pg:
            if len(g) != 4:
                print(f"a hex cell's refine group is not 4 .... cid : {cid}, group : {pg}")
                continue
            for eid in g:
                edge = self.mesh.Edges[eid]
                if edge.need_refine:
                    refine_groups.append(g)
                break
        return refine_groups

    def find_base_fids_type_1_cell(self, cell, edge_groups):
        # base_fid : no edge in edge groups
        base_fid = []
        all_grouped_eids = []
        for g in edge_groups:
            all_grouped_eids.extend(g)
        for fid in cell.Fids:
            face = self.mesh.Faces[fid]
            if check_common_elements(face.Eids, all_grouped_eids):
                continue
            base_fid.append(fid)
        return base_fid, all_grouped_eids

    def get_ordered_vids_type_1_cell(self, cell, edge_groups):
        base_fids, all_grouped_eids = self.find_base_fids_type_1_cell(cell, edge_groups)
        if len(base_fids) != 2:
            print("unable to find two base fid to split cells.")
            print(all_grouped_eids)
            print(base_fids)
            print(f"cell {cell.element_id} fids : {cell.Fids}")
            for fid in cell.Fids:
                print(f"face {fid} info")
                face = self.mesh.Faces[fid]
                print(face.Eids)
                print(face.Vids)
            print(cell.Eids)
            print(f"cell {cell.element_id} eids : {cell.Eids}")
            for eid in cell.Eids:
                print(f"edge {eid} info")
                edge = self.mesh.Edges[eid]
                print(edge.Vids)
            print(cell.Vids)
            print(f"cell {cell.element_id} vids : {cell.Vids}")

        # for fid in base_fids:
        fid = base_fids[0]
        face = self.mesh.Faces[fid]
        ordered_vids = []
        for vid in face.Vids:
            eid = check_common_elements(self.mesh.Vertices[vid].neighboring_Eids, all_grouped_eids)
            if len(eid) != 1:
                print(f"type 1 cell find {len(eid)} edges neighboring with a vertex")
            eid = eid.pop()
            ordered_vids.append(self.interpolated_edges[eid]["vid"][0])
        return base_fids, ordered_vids

    def add_new_cell(self, parent_cid, new_cell_fids):
        if len(new_cell_fids) != 6:
            print(f"----------------------- new cell in {parent_cid}")
            print(f"------------------------ not a hex cell, face num : {len(new_cell_fids)}")
        new_cid = len(self.mesh.Cells) + len(self.new_cell_fids)
        self.new_cell_fids.append(new_cell_fids)
        self.interpolated_cells[parent_cid]["cid"].append(new_cid)
        return new_cid

    def refine_cell_type_1(self, cell, edge_groups):
        base_fids, ordered_vids = self.get_ordered_vids_type_1_cell(cell, edge_groups)
        if len(ordered_vids) != 4:
            print(f"cell {cell.element_id} internal face vids is not 4: {ordered_vids}")
        # new face
        new_fid = self.add_new_faces(ordered_vids)
        self.interpolated_cells[cell.element_id]["fid"].append(new_fid)
        for i in base_fids:
            face_0 = self.mesh.Faces[i]
            # cell split
            cell_fids = [i, new_fid]
            for j in cell.Fids:
                if j in base_fids:
                    continue
                for jj in self.interpolated_faces[j]["fid"]:
                    face_1 = self.mesh.Faces[jj]
                    if check_common_elements(face_0.Vids, face_1.Vids):
                        cell_fids.append(jj)
            self.add_new_cell(cell.element_id, cell_fids)

    def is_face_created_in_cell(self, face_vids):
        for i in self.in_cell_new_fids:
            real_id = i - len(self.mesh.Faces)
            if set(self.new_faces[real_id]) == set(face_vids):
                return i
        return -1

    def get_sub_fids_for_edge_in_cell(self, edge, cell):
        new_fids = []
        base_fids = check_common_elements(cell.Fids, edge.neighboring_Fids)
        # outer faces
        for fid in base_fids:
            sub_fids = self.interpolated_faces[fid]["fid"]
            for f in sub_fids:
                face = self.mesh.Faces[f]
                if check_common_elements(edge.Vids, face.Vids):
                    new_fids.append(f)
        # top faces (type 2 faces)
        fids_type_2 = []
        # vids_inner_edge = []
        for vid in edge.Vids:
            for fid in check_common_elements(self.mesh.Vertices[vid].neighboring_Fids, cell.Fids):
                if fid in base_fids:
                    continue
                fids_type_2.append(fid)
                # center vid on top face
                # vid = self.interpolated_faces[fid]["vid"][0]
                # vids_inner_edge.append(vid)
                # top face's sub fid
                sub_fids = self.interpolated_faces[fid]["fid"]
                for f in sub_fids:
                    face = self.mesh.Faces[f]
                    if check_common_elements([vid], face.Vids):
                        new_fids.append(f)
        # inner faces
        for fid in base_fids:
            new_face_vids = []
            i = 0
            for eid in self.mesh.Faces[fid].Eids:
                if eid not in self.interpolated_edges:
                    continue
                nfid = check_common_elements(self.mesh.Edges[eid].neighboring_Fids, fids_type_2)
                nfid = nfid.pop()
                if i == 0:
                    i += 1
                    new_face_vids.append(self.interpolated_faces[nfid]["vid"][0])
                    new_face_vids.append(self.interpolated_edges[eid]["vid"][0])
                else:
                    new_face_vids.append(self.interpolated_edges[eid]["vid"][0])
                    new_face_vids.append(self.interpolated_faces[nfid]["vid"][0])
            new_fid = self.is_face_created_in_cell(new_face_vids)
            if new_fid < 0:
                new_fid = self.add_new_faces(new_face_vids)
                self.in_cell_new_fids.append(new_fid)
            new_fids.append(new_fid)
        return new_fids

    def refine_cell_type_2(self, cell, edge_groups):
        all_grouped_eids = []
        for g in edge_groups:
            all_grouped_eids.extend(g)
        for eid in cell.Eids:
            if eid in all_grouped_eids:
                continue
            cell_fids = self.get_sub_fids_for_edge_in_cell(self.mesh.Edges[eid], cell)
            # create new cell
            self.add_new_cell(cell.element_id, cell_fids)

    def create_new_cell_at_corner(self, vert, cell):
        vid = vert.element_id
        base_fids = check_common_elements(vert.neighboring_Fids, cell.Fids)
        new_cell_fids = []
        # sub face in exist faces
        for fid in base_fids:
            sub_fids = self.interpolated_faces[fid]["fid"]
            for sf in sub_fids:
                if vid in self.mesh.Faces[sf].Vids:
                    new_cell_fids.append(sf)
        # new faces in cell
        base_eids = check_common_elements(vert.neighboring_Eids, cell.Eids)
        for eid in base_eids:
            edge = self.mesh.Edges[eid]
            nfids = check_common_elements(edge.neighboring_Fids, base_fids)
            # new faces
            new_face_vids = [self.interpolated_edges[eid]["vid"][0]]
            for i, f in enumerate(nfids):
                new_face_vids.append(self.interpolated_faces[f]["vid"][0])
                if i == 0:
                    new_face_vids.append(self.interpolated_cells[cell.element_id]["vid"][0])
            new_fid = self.is_face_created_in_cell(new_face_vids)
            if new_fid < 0:
                new_fid = self.add_new_faces(new_face_vids)
                self.in_cell_new_fids.append(new_fid)
            self.interpolated_cells[cell.element_id]["fid"].append(new_fid)
            new_cell_fids.append(new_fid)
        # new cell
        new_cid = self.add_new_cell(cell.element_id, new_cell_fids)
        return new_cid

    def refine_cell_type_3(self, cell, edge_groups):
        # new vert
        mid_vid, new_xyz = self.get_center_vert_xyz(cell)
        self.mesh.add_vertex_element(mid_vid, new_xyz)
        self.interpolated_cells[cell.element_id]["vid"].append(mid_vid)
        for vid in cell.Vids:
            vert = self.mesh.Vertices[vid]
            self.create_new_cell_at_corner(vert, cell)

    # ----------------------------------
    #
    # build new mesh
    # return new mesh when all edge resolution are 1
    # ----------------------------------
    def mark_removed_elements(self):
        self.mesh.clean_removed()
        for fid in self.interpolated_faces:
            self.mesh.Faces[fid].removed = True
        new_face_ids = []
        i = 0
        for fid in self.mesh.Faces:
            if self.mesh.Faces[fid].removed:
                new_face_ids.append(-1)
            else:
                new_face_ids.append(i)
                i += 1

        for cid in self.interpolated_cells:
            self.mesh.Cells[cid].removed = True

        return new_face_ids

    # def remap_cell_fids(self, cell_fids, new_face_ids):
    #     for c in cell_fids:
    #         new_fids = set()
    #         is_hex = True
    #         for f in c[0]:
    #             fid = new_face_ids[f]
    #             if fid == -1:
    #                 if len(c[0]) != 6:
    #                     is_hex = False
    #                 if is_hex:
    #                     for ff in c[0]:
    #                         if len(self.mesh.Faces[ff].Vids) != 4:
    #                             is_hex = False
    #                             break
    #             if is_hex and (fid == -1):
    #                 print("still contain removed fids")
    #             if fid == -1:
    #                 for ff in self.interpolated_faces[f]["fid"]:
    #                     new_fids.add(new_face_ids[ff])
    #             else:
    #                 new_fids.add(fid)
    #         c[0] = list(new_fids)
    #         c[1] = [0] * len(c[0])
    #     return cell_fids

    def remap_cell_fids(self, cell_fids, new_face_ids):
        for c in cell_fids:
            new_fids = set()
            for f in c[0]:
                fid = new_face_ids[f]
                if fid == -1:
                    for ff in self.interpolated_faces[f]["fid"]:
                        new_fids.add(new_face_ids[ff])
                else:
                    new_fids.add(fid)
            c[0] = list(new_fids)
            c[1] = [0] * len(c[0])
        return cell_fids

    def find_high_resolution_edges(self, new_mesh):
        if len(self.high_resolution_new_edges) == 0:
            return False
        for eid in new_mesh.Edges:
            edge = new_mesh.Edges[eid]
            for high_edges in self.high_resolution_new_edges:
                if set(edge.Vids) == set(high_edges["vid"]):
                    edge.resolution = high_edges["resolution"]
                    edge.need_refine = True
        return True

    def create_mesh(self, multi_iteration_refinement=True):
        new_face_ids = self.mark_removed_elements()
        vertices = self.mesh.get_vertex_list(skipRemoved=True)
        faces = self.mesh.get_face_list(skipRemoved=True)
        cells = self.mesh.get_hybrid_cell_format_list(skipRemoved=True)
        # correct face ids in cell fid list
        cells = self.remap_cell_fids(cells, new_face_ids)
        # create new mesh
        new_mesh = MultiLevelHybridMesh(self.mesh.file_path, "Hybrid")
        new_mesh.build_mesh_from_vfc(vertices, faces, cells)
        # keep edges (for high resolution edges)
        # or use a for loop to find all edge that need to be further refined
        if multi_iteration_refinement and self.find_high_resolution_edges(new_mesh):
            new_mesh_refinement = MeshRefinement(new_mesh)
            new_mesh = new_mesh_refinement.get_refined_mesh()
            self.reset_all_parameters()
        # return new mesh
        return new_mesh
