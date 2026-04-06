from tabnanny import check

import numpy as np

from mesh_analysis.non_hex_analysis import NonHexAnalysis
from mesh_structure.mesh_common import check_common_elements, reduce_id_groups
from structure_analysis.sheet_extraction import SheetExtraction


def get_entity_weight(entity_name):
    if "edge" in entity_name:
        return 1
    if "group" in entity_name:
        return 2
    if "sheet" in entity_name:
        return 3

class EdgeMatrixAnalysis(NonHexAnalysis, SheetExtraction):
    def __init__(self, mesh, split_sheets=True, build_flag=False):
        NonHexAnalysis.__init__(self, mesh)
        SheetExtraction.__init__(self, mesh, split_sheets=split_sheets, build_flag=build_flag)

        # edge in at least one non hex cell
        self.non_hex_eids = self.get_non_hex_eids()

        # edge in non hex and parallel with each other
        self.edge_parallel_groups = []

        # sheets from parent class
        # self.build()

        #
        self.entity_adj = dict()

        # matrix
        self.edge_matrix = None

    def get_non_hex_edge_score(self):
        edge_score, edge_collapse_group = self.calculate_edge_score(self.non_hex_eids)


    def build_edge_parallel_groups(self):
        # evf = EdgeValidationFiler(self.mesh, target_edge_len=self.target_edge_len, angle_threshold=30)
        edge_parallel_list = []
        for eid in self.non_hex_eids:
            edge = self.mesh.Edges[eid]
            tmp = check_common_elements(edge.parallels, self.non_hex_eids)
            tmp.add(eid)
            edge_parallel_list.append(tmp)
        self.edge_parallel_groups = reduce_id_groups(edge_parallel_list)

    # edge name : edge_xx
    # edge parallel group : group_xx
    # sheet id : sheet_xxx
    def build_entity_adj_dict(self, eids=None):
        self.entity_adj = dict()
        # edge
        if eids is None:
            self.add_edge_in_entity_adj(self.non_hex_eids)
        else:
            self.add_edge_in_entity_adj(eids)
        # group
        self.add_edge_parallel_group_in_entity_adj()
        # sheet
        self.add_sheet_in_entity_adj()
        # group to sheet
        self.add_sheet_group_relations()

    def create_new_entity(self, entity_name):
        self.entity_adj[entity_name] = {"edge": set(), "group": set(), "sheet": set()}

    def add_related_entity_to_entity_adj(self, entity_name, neighbor_name):
        pf = neighbor_name.split("_")[0]
        self.entity_adj[entity_name][pf].add(neighbor_name)
        if neighbor_name not in self.entity_adj:
            return
        # add to neighbor
        pf = entity_name.split("_")[0]
        self.entity_adj[neighbor_name][pf].add(entity_name)

    def add_edge_in_entity_adj(self, eids):
        name_prefix = "edge_"
        for eid in eids:
            entity_name = name_prefix + str(eid)
            self.create_new_entity(entity_name)
            edge = self.mesh.Edges[eid]
            for neid in edge.neighboring_Eids:
                if neid not in self.non_hex_eids:
                    continue
                neighbor_name = name_prefix + str(neid)
                self.add_related_entity_to_entity_adj(entity_name, neighbor_name)

    def add_edge_parallel_group_in_entity_adj(self):
        name_prefix = "group_"

        if len(self.edge_parallel_groups) == 0:
            self.build_edge_parallel_groups()

        for i, g in enumerate(self.edge_parallel_groups):
            entity_name = name_prefix + str(i)
            self.create_new_entity(entity_name)
            for eid in g:
                neighbor_name = "edge_" + str(eid)
                if neighbor_name not in self.entity_adj:
                    print(f"{neighbor_name} does not in entity_adj")
                    continue
                self.add_related_entity_to_entity_adj(entity_name, neighbor_name)

    def add_sheet_in_entity_adj(self):
        name_prefix = "sheet_"

        if len(self.sheet_objs) == 0:
            self.build_sheets()

        for sid, sheet in enumerate(self.sheet_objs):
            entity_name = name_prefix + str(sheet.sheet_id)
            self.create_new_entity(entity_name)
            for eid in sheet.parallel_eids:
                # if eid not in self.non_hex_eids:
                #     continue
                neighbor_name = "edge_" + str(eid)
                if neighbor_name not in self.entity_adj:
                    # print(f"{neighbor_name} does not in entity_adj")
                    continue
                self.add_related_entity_to_entity_adj(entity_name, neighbor_name)

    def add_sheet_group_relations(self):
        for eid in self.entity_adj:
            if "edge" not in eid:
                continue
            entity = self.entity_adj[eid]
            for seid in entity["sheet"]:
                for seid_2 in entity["sheet"]:
                    if seid == seid_2:
                        continue
                    self.add_related_entity_to_entity_adj(seid, seid_2)
                for geid in entity["group"]:
                    self.add_related_entity_to_entity_adj(seid, geid)
            for geid in entity["group"]:
                for geid_2 in entity["group"]:
                    if geid == geid_2:
                        continue
                    self.add_related_entity_to_entity_adj(geid, geid_2)

    def calculate_score_for_given_labels(self, labels):
        # opacity = opacity

        all_edge_entities = set()
        for entity_name in labels:
            if 'edge' in entity_name:
                all_edge_entities.add(entity_name)
                continue
            entity = self.entity_adj[entity_name]
            all_edge_entities.update(entity["edge"])

        eids = set()
        for entity_name in all_edge_entities:
            if 'edge' not in entity_name:
                print("edge entity contain non edge elements ...")
                continue
            entity_type, entity_id = entity_name.split("_")
            eids.add(int(entity_id))

        # all edge scores
        edge_score, eid_collapse_groups = self.calculate_edge_score(eids)

        # build entity dict
        # edge score in matrix is from 0 to 1,
        # as high as possible
        # should close to 1
        entity_score = dict()
        for entity_name in labels:
            entity_score[entity_name] = 0
            if 'edge' in entity_name:
                entity_type, entity_id = entity_name.split("_")
                entity_id = int(entity_id)
                if entity_id in edge_score:
                    entity_score[entity_name] = edge_score[entity_id]

        # for other entity
        for entity_name in labels:
            if 'edge' in entity_name:
                continue
            entity = self.entity_adj[entity_name]
            edge_count = 0
            edge_score = 0
            for edge_entity in entity["edge"]:
                if edge_entity not in labels:
                    continue
                edge_score += entity_score[edge_entity]
                edge_count += 1
            if edge_count == 0:
                continue
            entity_score[entity_name] = edge_score / edge_count
        return entity_score

    def create_matrix_by_given_labels(self, labels, with_score=False):
        data = []
        opacity_data = []
        if with_score:
            entity_score = self.calculate_score_for_given_labels(labels)
        else:
            entity_score = {en:1.0 for en in labels}

        for entity_name in labels:
            entity = self.entity_adj[entity_name]
            line_data = [0.0] * len(labels)
            line_opacity = [0.0] * len(labels)

            # self value
            i = list(labels).index(entity_name)

            entity_weight = get_entity_weight(entity_name)

            line_data[i] = entity_weight
            score = max(0.1, entity_score[entity_name])
            line_opacity[i] = score

            group_or_sheet_entity_flag = False
            if ("group" in entity_name) or ("sheet" in entity_name):
                group_or_sheet_entity_flag = True

            # neighbor value
            for ne_name in entity["edge"]:
                if ne_name not in labels:
                    continue
                i = list(labels).index(ne_name)
                n_entity_weight = get_entity_weight(ne_name)
                line_data[i] = max(entity_weight, n_entity_weight)
                line_opacity[i] = max(entity_score[ne_name], score)

            for ne_name in entity["group"]:
                if ne_name not in labels:
                    continue
                i = list(labels).index(ne_name)
                n_entity_weight = get_entity_weight(ne_name)
                line_data[i] = max(entity_weight, n_entity_weight)
                line_opacity[i] = max(entity_score[ne_name], score)

            for ne_name in entity["sheet"]:
                if ne_name not in labels:
                    continue
                i = list(labels).index(ne_name)
                n_entity_weight = get_entity_weight(ne_name)
                line_data[i] = max(entity_weight, n_entity_weight)
                line_opacity[i] = max(entity_score[ne_name], score)

            data.append(line_data)
            opacity_data.append(line_opacity)
        return data, opacity_data

    # dfs searching
    def order_labels_based_on_adj(self, labels, neighbor_prefix):
        new_labels = []
        for l_name in labels:
            if l_name in new_labels:
                continue
            new_labels.append(l_name)
            for ne_name in self.entity_adj[l_name][neighbor_prefix]:
                if ne_name not in labels:
                    continue
                if ne_name not in new_labels:
                    new_labels.append(ne_name)
        return new_labels

    def get_label_lists_based_given_prefix(self, labels, given_prefix):
        if len(labels) == 0:
            return []
        self_prefix = list(labels)[0].split("_")[0]
        # get given prefix names
        edge_names = []
        for l_name in labels:
            for e in self.entity_adj[l_name][given_prefix]:
                if e in edge_names:
                    continue
                edge_names.append(e)
        # get adj element
        labels_for_each_entity = []
        for g in edge_names:
            g_labels = []
            g_entity = self.entity_adj[g]
            for n in g_entity[self_prefix]:
                if n not in labels:
                    continue
                if n in g_labels:
                    continue
                g_labels.append(n)
            labels_for_each_entity.append(g_labels)
        return labels_for_each_entity

    def order_labels_based_on_edge(self, labels):
        adj_label_list = self.get_label_lists_based_given_prefix(labels, "edge")
        new_labels = []
        for l in adj_label_list:
            for i in l:
                if i not in new_labels:
                    new_labels.append(i)

        # add not visited labels
        for l_name in labels:
            if l_name in new_labels:
                continue
            new_labels.append(l_name)
        return new_labels

    def order_labels_based_on_group(self, labels):
        labels_list = self.get_label_lists_based_given_prefix(labels, "group")
        new_labels = []
        for l in labels_list:
            nl = self.order_labels_based_on_edge(l)
            for i in nl:
                if i not in new_labels:
                    new_labels.append(i)

        # add not visited labels
        for l_name in labels:
            if l_name in new_labels:
                continue
            new_labels.append(l_name)
        return new_labels

    # just random edge order
    def create_edge_matrix_1(self, with_score=False):
        if len(self.edge_parallel_groups) == 0:
            self.build_edge_parallel_groups()
        if len(self.sheet_objs) == 0:
            self.build_sheets()
        self.build_entity_adj_dict()

        labels = self.entity_adj.keys()
        data = self.create_matrix_by_given_labels(labels, with_score=with_score)

        return list(labels), data

    # order edge by sheets
    def create_edge_matrix_2(self, with_score=False):
        if len(self.edge_parallel_groups) == 0:
            self.build_edge_parallel_groups()
        if len(self.sheet_objs) == 0:
            self.build_sheets()
        self.build_entity_adj_dict()

        edge_labels = []
        sheet_labels = []
        group_labels = []
        for entity_name in self.entity_adj:

            if "sheet" not in entity_name:
                continue

            if "sheet" in entity_name:
                sheet_labels.append(entity_name)

            entity = self.entity_adj[entity_name]

            sheet_edges = self.order_labels_based_on_group(entity["edge"])

            for eid in sheet_edges:
                if eid in edge_labels:
                    continue
                edge_labels.append(eid)

            sheet_groups = self.order_labels_based_on_adj(entity["group"], "group")
            for eid in sheet_groups:
                if eid in group_labels:
                    continue
                group_labels.append(eid)


        for entity_name in self.entity_adj:
            if "group" in entity_name and entity_name not in group_labels:
                group_labels.append(entity_name)

            if "sheet" in entity_name and entity_name not in sheet_labels:
                sheet_labels.append(entity_name)

            if "edge" in entity_name and entity_name not in edge_labels:
                edge_labels.append(entity_name)

        # combine labels
        labels = []
        labels.extend(edge_labels)
        labels.extend(sheet_labels)
        labels.extend(group_labels)

        data = self.create_matrix_by_given_labels(labels)

        return list(labels),data

    # order edge by group
    def create_edge_matrix_3(self, with_score=False):
        if len(self.edge_parallel_groups) == 0:
            self.build_edge_parallel_groups()
        if len(self.sheet_objs) == 0:
            self.build_sheets()
        self.build_entity_adj_dict()

        labels = self.entity_adj.keys()
        data = self.create_matrix_by_given_labels(labels)
        return list(labels),data

    def create_edge_matrix_for_sheet(self, sheet_id, add_group=True,
                                     add_sheet=True, with_score=False,
                                     with_sheet_parallel=False):
        if len(self.edge_parallel_groups) == 0:
            self.build_edge_parallel_groups()
        if len(self.sheet_objs) == 0:
            self.build_sheets()
        parallel_eids = self.sheet_objs[sheet_id].parallel_eids
        all_eids = set()
        if with_sheet_parallel:
            all_eids.update(parallel_eids)
        all_eids.update(self.non_hex_eids)
        self.build_entity_adj_dict(all_eids)

        edge_labels = []
        sheet_labels = set()
        group_labels = []

        entity_name = f"sheet_{sheet_id}"

        if "sheet" in entity_name:
            sheet_labels.add(entity_name)

        entity = self.entity_adj[entity_name]

        sheet_edges = self.order_labels_based_on_group(entity["edge"])
        for eid in sheet_edges:
            if eid in edge_labels:
                continue
            edge_labels.append(eid)
            # add sheet to sheet label list
            sheet_labels.update(self.entity_adj[eid]["sheet"])

        sheet_groups = self.order_labels_based_on_adj(entity["group"], "group")
        for eid in sheet_groups:
            if eid in group_labels:
                continue
            group_labels.append(eid)
            # add sheet to sheet label list
            sheet_labels.update(self.entity_adj[eid]["sheet"])

        sheet_labels = self.order_labels_based_on_adj(sheet_labels, "sheet")

        # combine labels
        labels = []
        labels.extend(edge_labels)
        if add_sheet:
            labels.extend(sheet_labels)
        if add_group:
            labels.extend(group_labels)

        data = self.create_matrix_by_given_labels(labels, with_score=with_score)

        return list(labels),data

    # group indicating non hex sub-structure - not exactlly same, check later.
    def create_edge_matrix_for_group(self, group_parallel_eids, add_group=True,
                                     add_sheet=True, with_score=False):
        if len(self.edge_parallel_groups) == 0:
            self.build_edge_parallel_groups()
        if len(self.sheet_objs) == 0:
            self.build_sheets()

        all_eids = set()
        all_eids.update(self.non_hex_eids)
        self.build_entity_adj_dict(all_eids)

        edge_labels = []
        sheet_labels = set()
        group_labels = []

        all_group_ids = set()
        for i, g in enumerate(self.edge_parallel_groups):
            if check_common_elements(g, group_parallel_eids):
                all_group_ids.add(i)

        group_entity_names = []
        for i in all_group_ids:
            entity_name = f"group_{i}"
            group_entity_names.append(entity_name)


        entity_edge_labels = set()
        entity_group_labels = set(group_entity_names)
        for ge in group_entity_names:
            entity = self.entity_adj[ge]
            entity_edge_labels.update(entity["edge"])
            entity_group_labels.update(entity["group"])
            sheet_labels.update(entity["sheet"])

        sheet_edges = self.order_labels_based_on_group(entity_edge_labels)
        for eid in sheet_edges:
            if eid in edge_labels:
                continue
            edge_labels.append(eid)
            # add sheet to sheet label list
            sheet_labels.update(self.entity_adj[eid]["sheet"])


        sheet_groups = self.order_labels_based_on_adj(entity_group_labels, "group")
        for eid in sheet_groups:
            if eid in group_labels:
                continue
            group_labels.append(eid)
            # add sheet to sheet label list
            sheet_labels.update(self.entity_adj[eid]["sheet"])

        sheet_labels = self.order_labels_based_on_adj(sheet_labels, "sheet")

        # combine labels
        labels = []
        labels.extend(edge_labels)
        if add_sheet:
            labels.extend(sheet_labels)
        if add_group:
            labels.extend(group_labels)

        data = self.create_matrix_by_given_labels(labels, with_score=with_score)

        return list(labels),data

    def show_edge_matrix(self, title="Mesh Edge Matrix", with_score=False):
        import plotly.graph_objects as go

        import plotly.io as pio
        pio.renderers.default = "browser"

        colors = ['#FFFFFF', '#FF4136', '#0074D9', '#2ECC40']  # Red, Blue, Green

        labels, data = self.create_edge_matrix_2(with_score=with_score)

        plot_heat_map_by_scatter(np.array(data[0]), np.array(data[1]), labels, fig_title=title)

        # # labels_rev = list(reversed(labels))
        # fig = go.Figure(data=go.Heatmap(
        #     z = np.array(data[0]),
        #     colorscale=colors,
        #     x=labels,
        #     y=labels,
        #     showscale=False
        # ))
        # fig.update_layout(xaxis_side='bottom',
        #                   showlegend=False,
        #                   yaxis_scaleanchor="x",
        #                   width=1080,
        #                   height=1080,
        #                   title_text=title,
        #                   )
        # fig.show()

    def show_sheet_edge_matrix(self, sheet_id, title="Sheet Edge Matrix", with_score=False):
        import plotly.graph_objects as go

        import plotly.io as pio
        pio.renderers.default = "browser"

        colors = ['#FFFFFF', '#FF4136', '#0074D9', '#2ECC40']  # Red, Blue, Green

        labels, data = self.create_edge_matrix_for_sheet(sheet_id, with_score=with_score)

        plot_heat_map_by_scatter(np.array(data[0]), np.array(data[1]), labels, fig_title=title)


    def show_group_matrix(self, group_eids, title="Edge Group Matrix", with_score=False):
        import plotly.graph_objects as go
        import plotly.io as pio
        pio.renderers.default = "browser"

        colors = ['#FFFFFF', '#FF4136', '#0074D9', '#2ECC40']  # Red, Blue, Green

        labels, data = self.create_edge_matrix_for_group(group_eids, with_score=with_score)

        plot_heat_map_by_scatter(np.array(data[0]), np.array(data[1]), labels, fig_title=title)


# Define marker symbols based on values
def get_symbol(value):
    if value == 2:
        return 'circle'
    elif value == 3:
        return 'square'
    else:
        return 'diamond'  # default

def get_color(value):
    if value == 2:
        return '#0074D9'
    elif value == 3:
        return '#2ECC40'
    else:
        return '#FF4136'

def plot_heat_map_by_scatter(matrix, opacity, data_labels, fig_title):
    import plotly.graph_objects as go

    img_size = 1080
    mark_size = img_size / (2 * len(data_labels))
    mini_mark = 4
    if mark_size <= mini_mark:
        mark_size = mini_mark

    # Create coordinates for each cell
    rows, cols = matrix.shape
    y, x = np.indices((rows, cols))
    x = x.flatten()
    # y = rows - 1 - y.flatten()  # Flip y-coordinates
    y = y.flatten()
    values = matrix.flatten()
    opacities_flat = opacity.flatten()

    labels_rev = list(reversed(data_labels))

    # Create the scatter plot
    fig = go.Figure()

    for v in np.unique(values):
        if v == 0:
            continue
        non_zero_mask = values == v
        x_non_zero = x[non_zero_mask]
        y_non_zero = y[non_zero_mask]

        x_non_zero_category = np.array(data_labels)[x_non_zero]
        y_non_zero_category = np.array(data_labels)[y_non_zero]

        values_non_zero = values[non_zero_mask]
        opacities_non_zero = opacities_flat[non_zero_mask]

        symbols = [get_symbol(v) for v in values_non_zero]
        colors = [get_color(v) for v in values_non_zero]
        mark_sizes = [(0.5 + v * 0.5) * mark_size for v in opacities_non_zero]

        fig.add_trace(go.Scatter(
            x=x_non_zero_category,
            y=y_non_zero_category,
            mode='markers',
            marker=dict(
                size=mark_sizes,
                color=colors,
                colorscale='Viridis',
                symbol=symbols,
                opacity=opacities_non_zero,
                sizemode='diameter',
                sizeref=1,
                sizemin=mini_mark,
                line=dict(width=0, color='black')  # Add outline to markers for better visibility
            ),
            text=[f'Value: {v}' for v in values_non_zero],  # Hover text
            hoverinfo='text'
        ))

    fig.update_layout(
        title=fig_title,
        xaxis=dict(
            categoryorder='array',
            categoryarray=data_labels,
            type='category',
            range=[-0.5, cols - 0.5]
        ),
        yaxis=dict(
            categoryorder='array',
            categoryarray=labels_rev,
            range=[-0.5, rows - 0.5],
            type='category',
            scaleanchor='x',
            scaleratio=1,
            # autorange=False  # Disable autorange
        ),
        showlegend=True,
        width=img_size,
        height=img_size
    )

    fig.update_layout(legend_title_text='Values')

    fig.show()