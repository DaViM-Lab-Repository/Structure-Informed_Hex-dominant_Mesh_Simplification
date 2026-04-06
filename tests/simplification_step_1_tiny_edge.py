import sys
import os
from pathlib import Path

# to load model in same dir
file_dir = Path(__file__).resolve().parent.parent
file_dir = f'{file_dir}{os.sep}'
if file_dir not in sys.path:
    sys.path.append(file_dir)

from hybrid_meshio import hybrid_file_loader

from full_pipepline.simplification_pipeline import SimplificationPipeline

def mesh_simplification_pipeline():
    # file_path = input("please give a file path : ")
    file_path = None
    if not file_path:
        # file_path = file_dir + "test_data/test_folder/"
        file_path = file_dir + "test_data/debug_files/"
        print("file path is : ")
        print(file_path)
    # file_name = input("please give a file name : ")
    file_name = None
    if not file_name:
        # file_name = "hanger_output.HYBRID"
        file_name = "cube_twist-comp.obj.HYBRID"
        # file_name = "hanger_output_simplified_iter_3_0.HYBRID"
        # file_name = "mechanical05_mm.hedra"

    sp = SimplificationPipeline(
        file_path=file_path,
        file_name=file_name,
        simplify_max_iteration=10,
        smooth_max_iter=15,
        is_hybrid_mesh=True
    )

    # sp.run_simplification(save_each_step_mesh=True,
    #                       local_edge_parallel=False,
    #                       module_flags=[1])

    sp.run_simplification(save_each_step_mesh=True,
                          local_edge_parallel=False)


mesh_simplification_pipeline()


