'''
Author: MarsVegetables adanos0@hotmail.com
Date: 2024-09-03 16:06:13
LastEditors: MarsVegetables adanos0@hotmail.com
LastEditTime: 2024-09-03 16:06:14
FilePath: full_pipepline/simplification_pipeline.py
'''
from full_pipepline.simplification_pipeline import SimplificationPipeline
from base_complex.base_complex_common import create_hybrid_base_complex
from blender_viz.mesh_visualizer import BlenderMeshVisualizer
from blender_viz.blender_auto_capture import CameraCapture
from blender_viz.blender_viz_basic_op import remove_collection, collection_render_control

render_enable = True


def render_wireframe_and_face(capture_obj, target_mesh, img_name):
    bmv = BlenderMeshVisualizer(target_mesh)
    wireframe_collection_name = "mesh wireframe"
    wireframe_obj_name = bmv.show_wireframe(collection_name=wireframe_collection_name)

    # show HBC color
    hbc_mesh = create_hybrid_base_complex(target_mesh)
    bmv = BlenderMeshVisualizer(hbc_mesh)
    face_collection_name = "HBC mesh faces"
    bmv.show_cells(cids=hbc_mesh.Cells, collection_name=face_collection_name)

    # save
    capture_obj.update_camera_and_light(target_name=wireframe_obj_name)
    capture_obj.render_view(img_name=None, target_info=target_mesh.__str__() + img_name)
    if render_enable:
        remove_collection(face_collection_name)
    return wireframe_obj_name, wireframe_collection_name, face_collection_name


class SimplificationPipelineViz(SimplificationPipeline):
    def __init__(self, file_path, file_name, simplify_max_iteration=10,
                 smooth_max_iter=10, is_hybrid_mesh=True):
        SimplificationPipeline.__init__(self, file_path, file_name,
                                        simplify_max_iteration, smooth_max_iter, is_hybrid_mesh)

        # create camera capture object
        # specific the file path and file name
        # the capture obj will create a render folder under the file path
        # and a fold with file_name will also created in render folder
        self.cc = CameraCapture(file_path, file_name)
        if not render_enable:
            self.cc.disable_auto_render()

    def init_mesh_simplification(self, mesh):
        # 1. show input mesh shape and faces
        self.render_mesh_wireframe(mesh, f"iter_{self.cur_iter}_step_0_start",
                                   clean_view_flag=False)
        return SimplificationPipeline.init_mesh_simplification(self, mesh)

    def single_edge_collapse(self, mesh_simplification,
                            step_str="single_collapse",
                            save_mesh=False,
                            self_iter_num=0):
        new_mesh = SimplificationPipeline.single_edge_collapse(self,
                                                               mesh_simplification,
                                                               step_str=step_str,
                                                               save_mesh=save_mesh,
                                                               self_iter_num=self_iter_num)

        if not mesh_simplification.single_edge_merged_flag:
            return

        local_edges = mesh_simplification.mesh_merger.accepted_edge_ids
        bmv = BlenderMeshVisualizer(mesh_simplification.mesh_merger.mesh)
        bmv.show_transparent_boundary()

        # render local edge
        bmv.show_edges(eids=local_edges, collection_name=f"iter_{self.cur_iter}_{step_str}")
        # render
        # only wireframe and cells
        self.cc.render_view(img_name=None,
                            target_info=new_mesh.__str__() +
                                        f"iter_{self.cur_iter}_{self_iter_num}_{step_str}_num_{len(local_edges)}")

        self.render_mesh_wireframe(new_mesh, step_str=f"step_1_{step_str}", sub_iter_num = self_iter_num)

    def local_edge_collapse(self, mesh_simplification,
                            step_str="local_collapse",
                            save_mesh=False, run_parallel=False,
                            self_iter_num=0):
        new_mesh = SimplificationPipeline.local_edge_collapse(self,
                                                              mesh_simplification,
                                                              step_str=step_str,
                                                              save_mesh=save_mesh, run_parallel=run_parallel,
                                                              self_iter_num=self_iter_num)

        if not mesh_simplification.local_edge_merged_flag:
            return

        local_edges = mesh_simplification.mesh_merger.accepted_edge_ids
        bmv = BlenderMeshVisualizer(mesh_simplification.mesh_merger.mesh)
        bmv.show_transparent_boundary()

        # render local edge
        bmv.show_edges(eids=local_edges, collection_name=f"iter_{self.cur_iter}_{step_str}")
        # render
        # only wireframe and cells
        self.cc.render_view(img_name=None,
                            target_info=new_mesh.__str__() +
                                        f"iter_{self.cur_iter}_{self_iter_num}_{step_str}_num_{len(local_edges)}")

        self.render_mesh_wireframe(new_mesh, step_str=f"step_2_{step_str}", sub_iter_num = self_iter_num)
    
    def collapse_sheet(self, mesh_simplification, step_str="sheet_collapse",
                       save_mesh=False, self_iter_num=0):
        new_mesh = SimplificationPipeline.collapse_sheet(self,
                                                         mesh_simplification,
                                                         step_str,
                                                         save_mesh,
                                                         self_iter_num=self_iter_num)

        if not mesh_simplification.sheet_merged_flag:
            return

        # show sheet
        bmv = BlenderMeshVisualizer(mesh_simplification.sheet_merger.mesh)
        bmv.show_transparent_boundary()
        for sid in mesh_simplification.sheet_merger.merge_sids:
            idx = sid
            cell_collection_name = f"sheet {sid}"
            bmv.show_cells(cids=mesh_simplification.sheet_merger.sheet_objs[idx].cells,
                           collection_name=cell_collection_name)

        # render
        # only wireframe and cells
        self.cc.render_view(img_name=None,
                            target_info=
                            new_mesh.__str__() +
                            f"iter_{self.cur_iter}_{self_iter_num}_sheet_{mesh_simplification.sheet_merger.merge_sids}")

        # neighbor cells
        cell_collection = "collapse to sheet"
        for sid in mesh_simplification.sheet_merger.refine_nsid:
            bmv.show_cells(cids=mesh_simplification.sheet_merger.sheet_objs[sid].cells,
                           collection_name=cell_collection)
        self.cc.render_view(img_name=None,
                            target_info=new_mesh.__str__() + f"iter_{self.cur_iter}_{self_iter_num}_"
                                                             f"sheet_{mesh_simplification.sheet_merger.merge_sids}_"
                                                             f"collapse_to_sheet_"
                                                             f"{mesh_simplification.sheet_merger.refine_nsid}")

        self.cc.clean_old_collection(reset_img_idx=False)

        # hide it for later usage
        _, w, _ = self.render_mesh_wireframe(new_mesh, f"step_3_{step_str}", sub_iter_num = self_iter_num)
        self.cc.clean_old_collection(reset_img_idx=False)

    def refine_mesh(self, mesh_simplification, step_str="refine", save_mesh=False):
        new_mesh = SimplificationPipeline.refine_mesh(self, mesh_simplification,
                                                      step_str, save_mesh)

        # show refined edges
        refine_eids = mesh_simplification.mesh_refinement.mesh.get_refine_edge_ids()
        bmv = BlenderMeshVisualizer(mesh_simplification.mesh_refinement.mesh)
        bmv.show_transparent_boundary()

        edge_collection_name = "edges"
        bmv.show_edges(eids=refine_eids, collection_name=edge_collection_name)
        self.cc.render_view(img_name=None, target_info=new_mesh.__str__() +
                                                       f"iter_{self.cur_iter}_show_after_merge_refine_edges")
        # hide edges, remove them later
        collection_render_control(edge_collection_name, hide_render=True)
        mesh_simplification.clean_old_collection(reset_img_idx=False)

        # render mesh after refine
        render_wireframe_and_face(mesh_simplification, new_mesh, f"iter_{self.cur_iter}_step_4_refined")
        self.cc.clean_old_collection()

    def smooth_mesh(self, mesh_simplification, step_str="smooth", save_mesh=False):
        new_mesh = SimplificationPipeline.smooth_mesh(self, mesh_simplification, step_str, save_mesh)

        _, w, _ = self.render_mesh_wireframe(new_mesh, f"step_5_{step_str}")
        self.cc.clean_old_collection(reset_img_idx=False)

    def render_mesh_wireframe(self, mesh, step_str="step_1_local",
                              sub_iter_num = 0, clean_view_flag=True):
        # remove all previous collection
        self.cc.clean_old_collection(reset_img_idx=False)
        # mesh after local edge merge
        (wireframe_obj_name,
         wireframe_collection_name,
         face_collection_name) = render_wireframe_and_face(self.cc,
                                                           mesh,
                                                           f"iter_{self.cur_iter}_{sub_iter_num}_{step_str}")
        if clean_view_flag:
            self.cc.clean_old_collection(reset_img_idx=False)
        return wireframe_obj_name, wireframe_collection_name, face_collection_name
