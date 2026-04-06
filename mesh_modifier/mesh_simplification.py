# from os import path
# from pathlib import Path
# from hybrid_meshio.hybrid_file_loader import MeshLoader
import random

from mesh_modifier.sheet_merger import SheetMerger
from mesh_modifier.mesh_refinement import MeshRefinement
from mesh_modifier.mesh_merger import MeshMerger

from hybrid_base_complex.hybrid_singularity_structure import HybridSingularityGraph
from hybrid_base_complex.hybrid_base_complex import BaseComplex
from base_complex.bc_to_mesh_converter import BaseComplexToMeshConverter
from mesh_optimization.mesh_smoothing_laplacian import MeshSmoothing
from mesh_optimization.mesh_smoothing_bisection import MeshBisectionSmoothing
from structure_analysis.parallel_entity_ranking import ParallelEntityRanking
from mesh_analysis.local_edge_analyzer import LocalEdgeAnalyzer
from mesh_optimization.find_closest_point_on_ref import FindClosedPointOnRef

smooth_iter_in_step = 2
smooth_step_ratio = 0.05

class MeshSimplification:
    def __init__(self, mesh, target_edge_length, target_cell_num,
                 split_sheet=True, ref_surface_projector=None):
        self.input_mesh = mesh
        self.current_mesh = mesh
        if ref_surface_projector is not None:
            self.ref_surface_projector = ref_surface_projector
        else:
            self.ref_surface_projector = FindClosedPointOnRef(mesh)
        self.output_mesh = None
        # only save sg for current stage
        self.singular_graph = None

        # flag for tiny edge
        self.single_edge_merged_mesh = None
        self.single_edge_merged_flag = False

        # flag for merge local edge
        self.local_edge_merged_mesh = None
        self.local_edge_merged_flag = False
        # flag for find candidate sheets
        self.split_sheet = split_sheet
        self.sheet_merged_mesh = None
        self.sheet_merged_flag = False
        # refined mesh
        self.target_edge_length = target_edge_length
        self.target_cell_size = target_cell_num
        self.refined_mesh = None
        self.refined_flag = False
        self.smoothed_flag = False
        # smooth flag used as the following flag
        self.negative_sj_flag = False

        # sheet
        self.edge_identifier = None
        self.sheet_merger = None
        self.mesh_merger = None
        self.mesh_refinement = None

        # stage stop flag
        self.stage_stop_flag = False

        # avoid infinity loop
        self.mesh_keep_count = 0
        self.require_smooth_flag = False

        # feature and volume threshold
        # self.volume_threshold = 0.03
        # self.angle_threshold = 30

    def get_singularity_graph(self):
        cur_mesh = self.input_mesh
        if (self.single_edge_merged_flag or
                self.local_edge_merged_flag or
                self.sheet_merged_flag or
                self.refined_flag):
            cur_mesh = self.output_mesh
        hybrid_sg = HybridSingularityGraph(cur_mesh)
        hybrid_sg.build()
        self.singular_graph = hybrid_sg
        return hybrid_sg

    def get_hybrid_base_complex(self):
        hybrid_sg = self.get_singularity_graph()
        # base complex can accept hex dominant mesh by update the singular edges
        bc = BaseComplex(hybrid_sg, iteration_num=0)
        bc.build()
        # convert from component DS to mesh DS
        bcmc = BaseComplexToMeshConverter(bc)
        bcmc.covert()
        return bcmc.new_mesh

    def merge_local_edge_single(self, iter_num=0):
        print(f"merging single local edges ...")
        if (self.single_edge_merged_flag or
            self.local_edge_merged_flag or
            self.sheet_merged_flag or
            self.refined_flag):
            cur_mesh = self.output_mesh
        else:
            cur_mesh = self.input_mesh

        self.output_mesh = cur_mesh
        non_hex_cell_num = cur_mesh.get_non_hexa_cell_id_list()
        non_hex_cell_num = len(non_hex_cell_num)
        self.stage_stop_flag = True
        self.require_smooth_flag = False

        lea = LocalEdgeAnalyzer(cur_mesh)

        # ranking edges
        edges = lea.get_selected_single_local_eid()

        # randomly select edges
        # single_edge = set()
        # for i in lea.local_edge_groups:
        #     if len(i) != 1:
        #         continue
        #     eid = list(i)[0]
        #     single_edge.add(eid)
        # edges = [random.choice(list(single_edge))]

        # local edge merge operation
        if len(edges) == 0:
            self.output_mesh = cur_mesh
            return cur_mesh

        for eid in edges:
            self.mesh_merger = MeshMerger(cur_mesh, ref_surface_projector=self.ref_surface_projector)
            self.mesh_merger.set_merge_edge_ids([eid])
            self.output_mesh = self.mesh_merger.merge()
            if self.mesh_merger.merge_success_flag:
                self.single_edge_merged_mesh = self.output_mesh

                # check non hex
                non_hex_cell_num_1 = self.single_edge_merged_mesh.get_non_hexa_cell_id_list()
                non_hex_cell_num_1 = len(non_hex_cell_num_1)
                if non_hex_cell_num_1 > non_hex_cell_num:
                    self.output_mesh = cur_mesh
                    continue

                # smooth
                self.require_smooth_flag = True
                self.output_mesh = self.smooth_mesh(max_iters=smooth_iter_in_step,
                                                    lambda_factor=smooth_step_ratio)
                if (not self.smoothed_flag) and self.negative_sj_flag:
                    self.output_mesh = cur_mesh
                else:
                    self.stage_stop_flag = False
                    self.single_edge_merged_flag = True
                    break
            else:
                self.output_mesh = cur_mesh

        print("merging single local edges ... done")
        return self.output_mesh

    # new approach with non hex analysis
    def merge_local_edge_groups(self, build_base_complex=False, run_parallel=False, iter_num=0):
        #
        if (self.single_edge_merged_flag or
            self.local_edge_merged_flag or
            self.sheet_merged_flag or
            self.refined_flag):
            cur_mesh = self.output_mesh
        else:
            cur_mesh = self.input_mesh

        if build_base_complex:
            cur_mesh = self.get_hybrid_base_complex()

        print(f"analyzing non hex cells and merging local edges ...")
        # self.local_edge_merged_flag = False
        self.stage_stop_flag = True
        self.require_smooth_flag = False

        non_hex_cell_num = cur_mesh.get_non_hexa_cell_id_list()
        non_hex_cell_num = len(non_hex_cell_num)

        nha = LocalEdgeAnalyzer(cur_mesh, self.target_edge_length)

        all_top_eids = nha.get_selected_local_eids_new()

        # randomly select edges
        # all_top_eids = []
        # for i in nha.local_edge_groups:
        #     if len(i) == 1:
        #         continue
        #     all_top_eids.append(i)

        print("finished local edge filtering ... done")
        if len(all_top_eids) == 0:
            self.output_mesh = cur_mesh
            return cur_mesh

        for eg in all_top_eids:
            print("collapsing local edge in input mesh ...")
            self.mesh_merger = MeshMerger(cur_mesh, ref_surface_projector=self.ref_surface_projector,
                                          target_edge_len=nha.target_edge_len)
            self.mesh_merger.set_merge_edge_ids(eg)
            self.output_mesh = self.mesh_merger.merge()

            if self.mesh_merger.merge_success_flag:
                self.local_edge_merged_mesh = self.output_mesh

                # check non hex
                non_hex_cell_num_1 = self.local_edge_merged_mesh.get_non_hexa_cell_id_list()
                non_hex_cell_num_1 = len(non_hex_cell_num_1)
                if non_hex_cell_num_1 > non_hex_cell_num:
                    self.output_mesh = cur_mesh
                    continue

                # smooth
                self.require_smooth_flag = True
                self.output_mesh = self.smooth_mesh(max_iters=smooth_iter_in_step,
                                                    lambda_factor=smooth_step_ratio)
                if (not self.smoothed_flag) and self.negative_sj_flag:
                    self.output_mesh = cur_mesh
                else:
                    self.local_edge_merged_flag = True
                    self.stage_stop_flag = False
                    break
            else:
                self.output_mesh = cur_mesh

        print("analyzing non hex cells and collapsing local edges ... done")
        return self.output_mesh

    def merge_candidate_sheet(self, build_base_complex=False):
        #
        # cur_mesh = self.input_mesh
        # if build_base_complex:
        #     cur_mesh = self.get_hybrid_base_complex()
        # elif
        if (self.single_edge_merged_flag or
            self.local_edge_merged_flag or
            self.sheet_merged_flag or
            self.refined_flag):
            cur_mesh = self.output_mesh
        else:
            cur_mesh = self.input_mesh

        non_hex_cell_num = cur_mesh.get_non_hexa_cell_id_list()
        non_hex_cell_num = len(non_hex_cell_num)

        # self.sheet_merged_flag = False
        self.stage_stop_flag = True
        self.require_smooth_flag = False
        self.sheet_merger = SheetMerger(cur_mesh,
                                        ref_surface_projector=self.ref_surface_projector,
                                        split_sheets=self.split_sheet)

        # two sheet fully neighboring with each other and connected to same non hex are in a list
        # idx = self.sheet_merger.get_candidate_sheet_idx()
        # idx = [1]
        # all equivalent sheets are merged at same time.
        # return candidate sheet lists
        per = ParallelEntityRanking(cur_mesh, split_sheets=self.split_sheet,
                                    build_flag=True)

        idx = per.get_candidate_sheet_ids()
        # idx = per.get_random_sheet_ids()

        # idx = range(0, 20)
        if len(idx) == 0:
            self.output_mesh = cur_mesh
            return self.output_mesh

        for sid in idx:
            self.output_mesh = self.sheet_merger.merge_sheets([sid])

            if not self.sheet_merger.mesh_merger.merge_success_flag:
                self.output_mesh = cur_mesh
                continue

            self.sheet_merged_mesh = self.output_mesh

            # check non hex
            non_hex_cell_num_1 = self.sheet_merged_mesh.get_non_hexa_cell_id_list()
            non_hex_cell_num_1 = len(non_hex_cell_num_1)
            if non_hex_cell_num_1 > non_hex_cell_num:
                self.output_mesh = cur_mesh
                continue

            # smooth
            self.require_smooth_flag = True
            self.output_mesh = self.smooth_mesh(max_iters=smooth_iter_in_step,
                                                lambda_factor=smooth_step_ratio)
            if (not self.smoothed_flag) and self.negative_sj_flag:
                self.output_mesh = cur_mesh
                continue

            self.sheet_merged_flag = True
            self.stage_stop_flag = False
            break
            
        return self.output_mesh

    def refine_merged_mesh(self):
        cur_mesh = self.input_mesh
        if (self.single_edge_merged_flag or
                self.local_edge_merged_flag or
                self.sheet_merged_flag):
            cur_mesh = self.output_mesh

        self.refined_flag = False

        self.mesh_refinement = MeshRefinement(cur_mesh, self.target_edge_length, self.target_cell_size)
        self.output_mesh = self.mesh_refinement.get_refined_mesh()

        self.refined_mesh = self.output_mesh
        self.refined_flag = True
        return self.output_mesh

    def smooth_mesh(self, max_iters=10, target_edge_len=0.1, lambda_factor=0.5):
        if (self.single_edge_merged_flag or
                self.local_edge_merged_flag or
                self.sheet_merged_flag or
                self.refined_flag or
                self.require_smooth_flag):
            cur_mesh = self.output_mesh
        else:
            cur_mesh = self.input_mesh
        # ms = MeshSmoothing(cur_mesh, volume_threshold=0.01)
        self.smoothed_flag = False
        # ms = MeshBisectionSmoothing(cur_mesh, ref_surface_projector=self.ref_surface_projector,
        #                             volume_threshold=volume_threshold)
        ms = MeshSmoothing(cur_mesh, ref_surface_projector=self.ref_surface_projector,
                           target_edge_len=target_edge_len)
        ms.run(iters=max_iters, eps=0.01, lambda_factor=lambda_factor)
        # ms = MeshPerpendicularSmoothing(ms.mesh)
        # ms.run(iters=20, eps=0.01)
        # checking quality
        cur_mesh.get_mesh_scaled_jacobian(True)
        cur_mesh_hsj = cur_mesh.hex_quality

        ms.mesh.get_mesh_scaled_jacobian(True)
        hsj = ms.mesh.hex_quality

        self.smoothed_flag = True

        # cur_mesh is the input
        # ms.mesh is the output after smooth
        # self.output_mesh = ms.mesh # for debug
        # for real result
        # if cur_mesh_hsj.min_jacobian >= 0:
        #     if hsj.min_jacobian >= cur_mesh_hsj.min_jacobian:
        #         self.output_mesh = ms.mesh
        #     else:
        #         self.output_mesh = cur_mesh
        # else:
        #     if hsj.min_jacobian >= cur_mesh_hsj.min_jacobian:
        #         self.output_mesh = ms.mesh
        #     else:
        #         self.output_mesh = cur_mesh
        # does not allow negative scaled ja at all
        if cur_mesh_hsj.min_jacobian >= 0:
            self.negative_sj_flag = False
        else:
            self.negative_sj_flag = True
        if cur_mesh_hsj.min_jacobian >= 0:
            self.negative_sj_flag = False
            if hsj.min_jacobian >= cur_mesh_hsj.min_jacobian:
                self.output_mesh = ms.mesh
            else:
                self.smoothed_flag = False
                self.output_mesh = cur_mesh
        else:
            # not accept negative scale jacobian
            self.smoothed_flag = False
            if hsj.min_jacobian >= cur_mesh_hsj.min_jacobian:
                self.output_mesh = ms.mesh
            else:
                self.output_mesh = cur_mesh
        return self.output_mesh
