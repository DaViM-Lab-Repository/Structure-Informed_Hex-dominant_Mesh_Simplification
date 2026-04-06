import sys
import os
from pathlib import Path

# to load model in same dir
file_dir = Path(__file__).resolve().parent.parent
file_dir = f'{file_dir}{os.sep}'
if file_dir not in sys.path:
    sys.path.append(file_dir)

from hybrid_meshio import hybrid_file_loader

from mesh_modifier.mesh_simplification import MeshSimplification

from mesh_structure.mesh_common import create_new_dict
import pandas as pd
import time


def mesh_simplification_pipeline():
    # file_path = input("please give a file path : ")
    file_path = None
    if not file_path:
        file_path = file_dir + "test_data/test_folder/"
        print("file path is : ")
        print(file_path)
    # file_name = input("please give a file name : ")
    file_name = None
    if not file_name:
        # file_name = "cube_twist-comp.obj.HYBRID"
        file_name = "hanger_output.HYBRID"
        # file_name = "deckel.hedra"
        # file_name = "twistcube_s.mesh"
        # file_name = "cylinder_n.mesh"
    hybrid_mesh_loader = hybrid_file_loader.MeshLoader(file_path=Path(file_path, file_name),
                                                       load_as_hybrid=True)

    if not hybrid_mesh_loader.load():
        return

    cur_mesh = hybrid_mesh_loader.mesh

    target_edge_length = cur_mesh.get_average_edge_length()
    cell_num = len(cur_mesh.Cells)

    for i in range(2):
        print(f"-------------------------- iter {i} ---------------------------------")
        # statistic
        all_statistic_dict = create_new_dict()
        statis_dict = cur_mesh.get_mesh_statistic_dict()
        for k, v in statis_dict.items():
            all_statistic_dict[k] = v
        all_statistic_dict["Mesh Path"] = file_name + f"_iter {i}"
        # done

        # 0. simplification pipeline start
        mf = MeshSimplification(cur_mesh, target_edge_length, target_cell_num=cell_num)

        # 1. local edge merge
        # can base on mesh level or base complex level
        start_time = time.time()

        new_mesh = mf.merge_tiny_edge()

        # new_mesh = mf.input_mesh

        end_time = time.time()
        statis_dict = new_mesh.get_mesh_statistic_dict()
        for k, v in statis_dict.items():
            if k == "Mesh Path":
                continue
            all_statistic_dict[f"tiny {k}"] = v
        all_statistic_dict["tiny time"] = end_time - start_time


        # 2. local edge merge
        # can base on mesh level or base complex level
        start_time = time.time()

        new_mesh = mf.merge_type_1_local_edges(build_base_complex=False)

        end_time = time.time()
        statis_dict = new_mesh.get_mesh_statistic_dict()
        for k, v in statis_dict.items():
            if k == "Mesh Path":
                continue
            all_statistic_dict[f"local collapse {k}"] = v
        all_statistic_dict["local collapse time"] = end_time - start_time

        # 4. merge sheet
        start_time = time.time()

        new_mesh = mf.merge_candidate_sheet(build_base_complex=True)
        if not new_mesh:
            print("no valid sheet")
            break

        end_time = time.time()
        statis_dict = new_mesh.get_mesh_statistic_dict()
        for k, v in statis_dict.items():
            if k == "Mesh Path":
                continue
            all_statistic_dict[f"sheet collapse {k}"] = v
        all_statistic_dict["sheet collapse time"] = end_time - start_time
        # ================================================= main section ===============================================
        # 5. refine mesh
        start_time = time.time()

        new_mesh = mf.refine_merged_mesh()

        end_time = time.time()
        statis_dict = new_mesh.get_mesh_statistic_dict()
        for k, v in statis_dict.items():
            if k == "Mesh Path":
                continue
            all_statistic_dict[f"refine {k}"] = v
        all_statistic_dict["refine time"] = end_time - start_time
        # ================================================= main section ===============================================

        # save data
        cur_mesh = new_mesh
        #
        new_file_name = file_name.split(".")
        only_file_name = new_file_name[0]
        new_file_name = f"{new_file_name[0]}_simplified_iter_{i}.HYBRID"

        file_folder = Path(file_path)
        file_folder = file_folder.joinpath('simplified_files')
        if not os.path.exists(file_folder):
            os.mkdir(file_folder)
        file_folder = file_folder.joinpath(only_file_name)
        if not os.path.exists(file_folder):
            os.mkdir(file_folder)

        cur_mesh.save_to_hybrid(file_folder, new_file_name)

        # save to file
        # use pandas to save data into csv
        new_info_dict = create_new_dict()
        for k in new_info_dict:
            new_info_dict[k] = []
        for k in all_statistic_dict:
            v = all_statistic_dict[k]
            new_info_dict[k].append(v)
        pd_df = pd.DataFrame.from_dict(new_info_dict)
        if i == 0:
            pd_df.to_csv(f"{file_folder}\\{only_file_name}_statistic_mesh.csv")
        else:
            pd_df.to_csv(f"{file_folder}\\{only_file_name}_statistic_mesh.csv",
                         mode="a", header=False)


mesh_simplification_pipeline()


