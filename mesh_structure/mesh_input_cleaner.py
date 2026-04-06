from mesh_structure.mesh_common import is_face_close


# check element existence in given new element list
# if exist return index
# else return -1
def check_element_existence(element, atom_dict, new_element_list):
    i = list(element)[0]
    if i not in atom_dict:
        return -1
    l = atom_dict[i]
    res = -1
    for j, k in enumerate(l):
        if set(element) == set(new_element_list[k]):
            res = k
            break
    return res


# works for
# edge = [vid0, vid1]
# face = [vid0, .., vidn]
# cell = [fid0, ..., fidn]
def clean_duplicated_elements(elements):
    id_map = {i: -1 for i in range(len(elements))}
    atom_element_ids = {}
    cleaned_list = []
    for i, element in enumerate(elements):
        res = check_element_existence(element, atom_element_ids, cleaned_list)
        if res != -1:
            id_map[i] = res
            continue
        new_id = len(cleaned_list)
        id_map[i] = new_id
        cleaned_list.append(element)
        for j in element:
            if j not in atom_element_ids:
                atom_element_ids[j] = set()
            atom_element_ids[j].add(new_id)
    return cleaned_list, id_map


def clean_duplicate_and_remap(elements, element_id_map):
    # check duplicate
    cleaned_elements, new_id_map = clean_duplicated_elements(elements)
    if len(cleaned_elements) == len(elements):
        return elements, element_id_map
    for key in element_id_map:
        if element_id_map[key] == -1:
            continue
        element_id_map[key] = new_id_map[element_id_map[key]]
    return cleaned_elements, element_id_map


def element_usage_clean(elements, element_usage_list):
    element_usage_flag = [False] * len(elements)
    new_element_id_map = {i: i for i in range(len(elements))}
    for row in element_usage_list:
        for i in row:
            element_usage_flag[i] = True
    if all(element_usage_flag):
        return elements, new_element_id_map
    new_elements = []
    for i, u in enumerate(element_usage_flag):
        if not u:
            new_element_id_map[i] = -1
            continue
        #
        new_id = len(new_elements)
        new_element_id_map[i] = new_id
        new_elements.append(elements[i])
    return new_elements, new_element_id_map


# input is no duplicate list
# element_id_map is element map to cleaned list id
# remap to usage cleaned list
# element[i] is the index of an element in the elements
def element_usage_clean_remap(elements, element_usage_list, element_id_map):
    new_elements, tmp_element_id_map = element_usage_clean(elements, element_usage_list)
    if len(new_elements) == len(elements):
        return elements, element_usage_list, element_id_map
    for k, v in element_id_map.items():
        if v == -1:
            continue
        new_id = tmp_element_id_map[v]
        element_id_map[k] = new_id
    # update id in usage list
    new_usage_list = []
    for row in element_usage_list:
        new_row = []
        for i in row:
            new_id = tmp_element_id_map[i]
            if new_id == -1:
                continue
            new_row.append(new_id)
        new_usage_list.append(new_row)
    return new_elements, new_usage_list, element_id_map

# 1
# def face_usage_clean(self, faces, polys)

# 2
# def vertex_usage_clean(self, vertices, faces)

# 3 edge
# def vertex_usage_clean(self, edges, face_eids)


# ref : https://www.geeksforgeeks.org/strongly-connected-components/
class GFG:
    def __init__(self, f_vids, vert_adj):
        self.f_vids = f_vids
        self.adj = vert_adj

    # dfs Function to reach destination
    # def dfs(self, curr, des, vis):
    #     # If current node is the destination, return True
    #     if curr == des:
    #         return True
    #     vis[curr] = 1
    #     for x in self.adj[curr]:
    #         if not vis[x]:
    #             if self.dfs(x, des, vis):
    #                 return True
    #     return False

    # To tell whether there is a path from source to destination
    # def is_path(self, src, des):
    #     return self.dfs(src, des)
    def is_path(self, src, des):
        vis = {vid: 0 for vid in self.f_vids}
        stack = [[src, des]]
        while stack:
            cur, des = stack.pop()
            if cur == des:
                return True
            vis[cur] = 1
            for i in self.adj[cur]:
                if vis[i]:
                    continue
                stack.append([i, des])
        return False

    # Function to return all the strongly connected components of a graph.
    def find_scc(self):
        # Stores all the strongly connected components.
        ans = []

        # Stores whether a vertex is a part of any Strongly Connected Component
        is_scc = {vid: 0 for vid in self.f_vids}

        # Traversing all the vertices
        visited_id = set()
        for i in self.f_vids:
            if is_scc[i]:
                continue
            # If a vertex i is not a part of any SCC, insert it into a new SCC list
            # and check for other vertices whether they can be part of this list.
            scc = [i]
            visited_id.add(i)
            for j in self.f_vids:
                if j in visited_id:
                    continue
                # If there is a path from vertex i to vertex j and vice versa,
                # put vertex j into the current SCC list.
                if not is_scc[j] and self.is_path(i, j) and self.is_path(j, i):
                # if not is_scc[j] and self.is_path(i, j):  # undirected graph
                    is_scc[j] = 1
                    scc.append(j)
            # Insert the SCC containing vertex i into the final list.
            ans.append(scc)
        return ans


def split_open_faces(face_vids, face_eids, edge_vids):
    # split faces
    splited_faces = []
    for i in range(len(face_vids)):
        adj_graph = {vid: set() for vid in face_vids[i]}
        for eid in face_eids[i]:
            u, v = edge_vids[eid]
            adj_graph[u].add(v)
            adj_graph[v].add(u)
        return adj_graph





