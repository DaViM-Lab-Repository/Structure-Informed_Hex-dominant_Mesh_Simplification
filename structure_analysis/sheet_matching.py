from mesh_structure.mesh_common import check_common_elements, reduce_id_groups


# matching chain edge grouping
class SheetMatchingGroups:
    def __init__(self, mesh_sheet_builder):
        self.sheet_builder = mesh_sheet_builder
        self.mesh = mesh_sheet_builder.mesh
        self.sheet_objs = mesh_sheet_builder.sheet_objs
        # edges that in sheets that contain at least one hex
        self.edge_to_chain_map = {eid: set() for eid in self.mesh.Edges}
        # edge to edge map
        # perfect edge connect to other perfect edges in other sheet
        self.edge_to_edge_map = {eid: set() for eid in self.mesh.Edges}
        # each edge only in one chain
        self.matching_chains = []
        # test sheet
        self.sheet_surround = []

    # build chain by using sheet neighbor information
    # only for the perfect edge in perfect sheet
    def build_edge_to_edge_map(self):
        sheet_visited_flag = [0] * len(self.sheet_objs)
        for sheet in self.sheet_objs:
            # sheet and parallel edge only have one possible solution
            # so, pass visited sheet
            # sheet = self.sheet_objs[sid]
            sid = sheet.sheet_id
            if sheet_visited_flag[sid]:
                continue
            sheet_visited_flag[sid] = 1

            for nsid in sheet.neighbor_sheet_ids:
                # if sheet_visited_flag[nsid]:
                #     continue
                # if next edge is not perfect edge, two edge will not connect
                self.connect_perfect_edge_link_between_two_sheets(sid, nsid)

    def connect_perfect_edge_link_between_two_sheets(self, cur_sid_0, neighbor_sid_1):
        s_0 = self.sheet_objs[cur_sid_0]
        # must be the neighbor
        s_1 = self.sheet_objs[neighbor_sid_1]
        if not (s_0.is_perfect and s_1.is_perfect):
            return
        for eid in s_0.prefect_parallel_edge:
            neids = self.mesh.Edges[eid].neighboring_Eids
            tmp_eids = check_common_elements(neids, s_1.prefect_parallel_edge)
            # -----
            # neighboring sheet bug
            # some sheet's parallel edge
            # sharing cells with current parallel edge
            next_eids = []
            for i in tmp_eids:
                cell_1 = self.mesh.Edges[eid].neighboring_Cids
                cell_2 = self.mesh.Edges[i].neighboring_Cids
                if check_common_elements(cell_1, cell_2):
                    continue
                next_eids.append(i)
            # bug avoid section end
            # -----
            if len(next_eids) > 1:
                tmp = [eid]
                tmp.extend(next_eids)
                # print(neids)
                # print(s_1.prefect_parallel_edge)
                self.sheet_surround.append({"sids":[cur_sid_0, neighbor_sid_1], "eids" : tmp})
                print(f'sheet {cur_sid_0} - edge {eid} has '
                      f'multiple perfect edges {next_eids} in sheet {neighbor_sid_1} ...')
            self.edge_to_edge_map[eid].update(next_eids)
            # self.edge_to_edge_map[eid].remove(eid)

    # edge in each sheet
    # build edge chains
    def build_all_matching_chain(self):
        self.build_edge_to_edge_map()
        # visited_flags = {e: 0 for e in self.edge_to_edge_map}
        for eid in self.edge_to_edge_map:
            if len(self.edge_to_chain_map[eid]) != 0:
                continue
            chain_id = -1
            for next_eid in self.edge_to_edge_map[eid]:
                if len(self.edge_to_chain_map[next_eid]) != 0:
                    exist_chain_id = list(self.edge_to_chain_map[next_eid])[0]
                    if exist_chain_id != chain_id and chain_id != -1:
                        print(f'edge {eid} have two different neighboring chain {exist_chain_id} and {chain_id}')
                    chain_id = exist_chain_id
            if chain_id == -1:
                chain_id = len(self.matching_chains)
            edge_chain = self.matching_chain_builder(eid, chain_id)
            if chain_id == len(self.matching_chains):
                self.matching_chains.append(edge_chain)
            else:
                self.matching_chains[chain_id].update(edge_chain)

    # assume all edges in chain will be visited no matter started from any member edge
    def matching_chain_builder(self, eid, chain_id):
        chain = set()
        id_stack = [eid]
        while id_stack:
            eid = id_stack.pop()
            # edge is visited
            if len(self.edge_to_chain_map[eid]) != 0:
                continue
            # link = self.edge_to_edge_map
            self.edge_to_chain_map[eid].add(chain_id)
            chain.add(eid)
            id_stack.extend(list(self.edge_to_edge_map[eid]))
        return chain

    def find_sheet_by_edge(self, eid):
        for sheet in self.sheet_objs:
            if eid in sheet.parallel_eids:
                return sheet.sheet_id
        return -1

    def build_sheet_groups(self):
        # sheet_group_map = {i: -1 for i in range(self.sheet_objs)}
        sheet_groups = []
        for chain in self.matching_chains:
            g = set()
            # edge to sheet
            for eid in chain:
                sid = self.find_sheet_by_edge(eid)
                if sid < 0:
                    print(f'edge {eid} not in any sheet parallel edge.')
                    count = 0
                    for cid in self.mesh.Edges[eid].neighboring_Cids:
                        cell = self.mesh.Cells[cid]
                        if cell.is_hexa():
                            print("edge should in a parallel edge set")
                    continue
                g.add(sid)
            if g:
                sheet_groups.append(g)
        sheet_groups = reduce_id_groups(sheet_groups)
        return sheet_groups

    # def build_sheet_groups(self):
    #     sheet_groups = []
    #     for sheet in self.sheet_objs:
    #         if not sheet.is_perfect:
    #             continue
    #         g = set()
    #         for nsid in sheet.neighbor_sheet_ids:
    #             if nsid == sheet.sheet_id:
    #                 continue
    #             n_sheet = self.sheet_objs[nsid]
    #             if not n_sheet.is_perfect:
    #                 continue
    #             commone_fids = set()
    #             for wall_fids in sheet.separate_wall_fids:
    #                 for n_wall_fids in n_sheet.separate_wall_fids:
    #                     cf = check_common_elements(wall_fids, n_wall_fids)
    #                     if not cf:
    #                         continue
    #                     if len(wall_fids) >= 0.8 * len(n_wall_fids) and len(n_wall_fids) >= 0.8 * len(n_wall_fids)







