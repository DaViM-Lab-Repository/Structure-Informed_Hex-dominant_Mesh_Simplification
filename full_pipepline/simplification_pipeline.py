'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-03 16:06:13
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-03 16:06:14
FilePath: full_pipepline/simplification_pipeline.py
'''
from pathlib import Path

from hybrid_meshio import hybrid_file_loader
from mesh_modifier.mesh_simplification import MeshSimplification, smooth_step_ratio
from mesh_structure.mesh_common import create_new_dict
import time
from copy import deepcopy
import pandas as pd
import os
from mesh_optimization.find_closest_point_on_ref import FindClosedPointOnRef

class SimplificationPipeline:
    def __init__(self, file_path, file_name, simplify_max_iteration=10,
                 smooth_max_iter=10, is_hybrid_mesh=True):
        self.file_path = file_path
        self.file_name = file_name

        #
        new_file_name = file_name.split(".")
        self.file_name_no_extension = new_file_name[0]
        # create new file folder
        file_folder = Path(file_path)
        file_folder = file_folder.joinpath('simplified_files')
        if not os.path.exists(file_folder):
            os.mkdir(file_folder)
        file_folder = file_folder.joinpath(self.file_name_no_extension)
        if not os.path.exists(file_folder):
            os.mkdir(file_folder)
        self.file_folder = file_folder

        self.is_hybrid = is_hybrid_mesh
        self.target_edge_length = 0
        self.cell_num = 0
        self.simplify_max_iteration = simplify_max_iteration
        self.smooth_max_iter = smooth_max_iter
        self.cur_statistic_dict = None
        self.cur_iter = 0
        self.init_statistic_flag = True
        self.mesh_loader = None
        self.ref_surface_projection = None
        self.simplification_start_time = time.time()
        self.step_start_time = time.time()
        self.use_timer = True

    def load_mesh(self):
        hybrid_mesh_loader = hybrid_file_loader.MeshLoader(file_path=Path(self.file_path, self.file_name),
                                                           load_as_hybrid=self.is_hybrid)

        if not hybrid_mesh_loader.load():
            return None

        self.mesh_loader = hybrid_mesh_loader
        cur_mesh = hybrid_mesh_loader.mesh
        self.target_edge_length = cur_mesh.get_average_edge_length()
        self.cell_num = len(cur_mesh.Cells)

        return deepcopy(cur_mesh)

    def run_simplification(self, save_each_step_mesh=False,
                           local_edge_parallel=False,
                           module_flags=None,
                           use_timer=False):
        if module_flags is None:
            module_flags = [1, 2, 3, 4, 5]
        mesh = self.load_mesh()
        if mesh is None:
            return None

        # init ref pointer
        self.ref_surface_projection = FindClosedPointOnRef(mesh)

        self.use_timer = use_timer
        self.simplification_start_time = time.time()

        for i in range(self.smooth_max_iter):

            if self.time_watchdog():
                break

            self.cur_iter = i

            # step_flags
            step_1_flag = False
            step_2_flag = False
            step_3_flag = False
            step_4_flag = False
            step_5_flag = False

            mf = self.init_mesh_simplification(mesh)
            # step 1 collapse SINGLE local edges
            if 1 in module_flags:
                self.step_start_time = time.time()
                mf.stage_stop_flag = False
                j = 0
                while not mf.stage_stop_flag:
                    self.single_edge_collapse(mf, save_mesh=save_each_step_mesh,
                                              self_iter_num=j)

                    if mf.single_edge_merged_flag:
                        step_1_flag = True
                    if self.time_watchdog(step_flag=True):
                        break
                    j += 1
            if step_1_flag:
                mf.single_edge_merged_flag = True

            # step 2 collapse GROUP local edges
            if 2 in module_flags:
                self.step_start_time = time.time()
                mf.stage_stop_flag = False
                j = 0
                while not mf.stage_stop_flag:
                    self.local_edge_collapse(mf, save_mesh=save_each_step_mesh,
                                             run_parallel=local_edge_parallel,
                                             self_iter_num=j)

                    if mf.local_edge_merged_flag:
                        step_2_flag = True
                    if self.time_watchdog(step_flag=True):
                        break
                    j += 1
            if step_2_flag:
                mf.local_edge_merged_flag = True

            # step 3 collapse sheets
            if 3 in module_flags:
                self.step_start_time = time.time()
                mf.stage_stop_flag = False
                j = 0
                while not mf.stage_stop_flag:
                    self.collapse_sheet(mf,
                                        save_mesh=save_each_step_mesh,
                                        self_iter_num=j)

                    if mf.sheet_merged_flag:
                        step_3_flag = True
                    if self.time_watchdog(step_flag=True):
                        break
                    j += 1
            if step_3_flag:
                mf.sheet_merged_flag = True

            # step 4 refine mesh
            # if 4 in module_flags:
                # self.refine_mesh(mf, save_mesh=save_each_step_mesh)

            # step 5 smoothing
            if 5 in module_flags:
                self.smooth_mesh(mf, save_mesh=save_each_step_mesh)
            # save mesh
            self.save_mesh(mf.output_mesh)

            if ((not step_1_flag)
                 and (not step_2_flag)
                 and (not step_3_flag)):
                print("no further action can be operated.")
                print("simplification process end ...")
                break

            mesh = deepcopy(mf.output_mesh)
        return mesh

    def init_mesh_simplification(self, mesh):
        self.add_statistic_info(mesh, str(self.cur_iter), first_step=True)
        mf = MeshSimplification(mesh, target_edge_length=self.target_edge_length, 
                                target_cell_num=self.cell_num, ref_surface_projector=self.ref_surface_projection)
        return mf

    def single_edge_collapse(self, mesh_simplification,
                            step_str="single_collapse", save_mesh=False,
                             self_iter_num=0):
        # can base on mesh level or base complex level
        start_time = time.time()

        new_mesh = mesh_simplification.merge_local_edge_single()
        end_time = time.time()

        time_gap = end_time - start_time

        if mesh_simplification.stage_stop_flag:
            print("no single edge been collapsed.")
            return new_mesh

        self.add_statistic_info(new_mesh, f"{self.cur_iter}_{self_iter_num}", first_step=False,
                                prefix_str=step_str,
                                time_gap=time_gap)
        if save_mesh:
            self.save_mesh(new_mesh, step_str, mini_iter_num=self_iter_num)
        return new_mesh

    def local_edge_collapse(self, mesh_simplification,
                            step_str="local_collapse", save_mesh=False,
                            run_parallel=False, self_iter_num=0):
        # can base on mesh level or base complex level
        start_time = time.time()

        new_mesh = mesh_simplification.merge_local_edge_groups(build_base_complex=False,
                                                               run_parallel=run_parallel)
        end_time = time.time()

        time_gap = end_time - start_time

        if mesh_simplification.stage_stop_flag:
            print("no edge group been collapsed.")
            return new_mesh

        self.add_statistic_info(new_mesh, f"{self.cur_iter}_{self_iter_num}", first_step=False,
                                prefix_str=step_str,
                                time_gap=time_gap)
        if save_mesh:
            self.save_mesh(new_mesh, step_str, mini_iter_num=self_iter_num)
        return new_mesh

    def collapse_sheet(self, mesh_simplification, step_str="sheet_collapse",
                       save_mesh=False, self_iter_num=0):
        start_time = time.time()

        new_mesh = mesh_simplification.merge_candidate_sheet(build_base_complex=False)

        end_time = time.time()
        time_gap = end_time - start_time

        if mesh_simplification.stage_stop_flag:
            print("no valid sheet")
            return new_mesh

        self.add_statistic_info(new_mesh, f"{self.cur_iter}_{self_iter_num}", first_step=False,
                                prefix_str=step_str,
                                time_gap=time_gap)
        if save_mesh:
            self.save_mesh(new_mesh, step_str, mini_iter_num=self_iter_num)

        return new_mesh

    def refine_mesh(self, mesh_simplification, step_str="refine", save_mesh=False):
        start_time = time.time()

        new_mesh = mesh_simplification.refine_merged_mesh()
        # new_mesh = cur_mesh

        end_time = time.time()
        time_gap = end_time - start_time
        self.add_statistic_info(new_mesh, str(self.cur_iter), first_step=False,
                                prefix_str=step_str,
                                time_gap=time_gap)
        if save_mesh:
            self.save_mesh(new_mesh, step_str)
        return new_mesh

    def smooth_mesh(self, mesh_simplification, step_str="smooth", save_mesh=False):
        # 6. smooth mesh
        start_time = time.time()

        new_mesh = mesh_simplification.smooth_mesh(max_iters=self.smooth_max_iter,
                                                   lambda_factor=smooth_step_ratio)

        end_time = time.time()
        time_gap = end_time - start_time
        self.add_statistic_info(new_mesh, str(self.cur_iter), first_step=False,
                                prefix_str=step_str,
                                time_gap=time_gap)
        if save_mesh:
            self.save_mesh(new_mesh, step_str)
        return new_mesh

    # iter_num : (main_iteration)_(mini_iteration)
    def add_statistic_info(self, cur_mesh, iter_num='0',
                           first_step=False, prefix_str="",
                           time_gap=0.0):
        clean_prefix_str = prefix_str.replace("_", " ")
        if first_step:
            self.cur_statistic_dict = create_new_dict()
            self.cur_statistic_dict["Mesh Path"] = self.file_name + f"_iter {iter_num}"

        self.cur_statistic_dict["iter"] = iter_num
        self.cur_statistic_dict["step"] = prefix_str

        statis_dict = cur_mesh.get_mesh_statistic_dict()
        for k, v in statis_dict.items():
            if (not first_step) and (k == "Mesh Path"):
                continue
            if first_step:
                self.cur_statistic_dict[k] = v
            else:
                self.cur_statistic_dict[f"{k}"] = v
        if not first_step:
            self.cur_statistic_dict[f"time"] = time_gap
        # save each step into a new line
        self.save_statistics(self.cur_statistic_dict)

    def save_mesh(self, mesh, step_str="simplified", mini_iter_num=0):
        #
        new_file_name = f"{self.file_name_no_extension}_{step_str}_iter_{self.cur_iter}_{mini_iter_num}.HYBRID"

        mesh.save_to_hybrid(self.file_folder, new_file_name)

    def save_statistics(self, statistic_dict):
        # use pandas to save data into csv
        new_info_dict = create_new_dict()
        for k in new_info_dict:
            new_info_dict[k] = []
        for k in statistic_dict:
            v = statistic_dict[k]
            new_info_dict[k].append(v)
        pd_df = pd.DataFrame.from_dict(new_info_dict)
        if self.init_statistic_flag:
            pd_df.to_csv(f"{self.file_folder}\\{self.file_name_no_extension}_statistic_mesh.csv")
            self.init_statistic_flag = False
        else:
            pd_df.to_csv(f"{self.file_folder}\\{self.file_name_no_extension}_statistic_mesh.csv",
                         mode="a", header=False)

    def time_watchdog(self, step_flag = False):
        if not self.use_timer:
            return False
        simplification_end_time = time.time()
        if step_flag:
            time_difference = abs(simplification_end_time - self.step_start_time)  # Difference in seconds
            hours_difference = time_difference / 3600  # Convert to hours
            if hours_difference > 3:  # spend more than 3 hour
                return True
        else:
            time_difference = abs(simplification_end_time - self.simplification_start_time)  # Difference in seconds
            hours_difference = time_difference / 3600  # Convert to hours
            if hours_difference > 9:  # spend more than 9 hour
                return True
        return False