# Structure-Informed Hex-dominant Mesh Simplification

## Abstract
Hex-dominant mesh generation has recently received increasing attention from researchers and the simulation community due to its robustness compared to pure hex-mesh generation techniques. In this work, we present a first structure-informed simplification framework, aiming to reduce the number of non-hex cells from the hex-dominant meshes. Our framework extracts individual sub-structures via parallel relations from the input hex-dominant mesh, decomposes self-tangent and self-intersecting sub-structures for structure complexity control, and collapses certain sets of edges that are adjacent to particular non-hex cells to remove them. We design a filtering and ranking strategy to select edges and sub-structures for collapsing. To better understand the complexity of sub-structure configurations, we introduced a novel relation graph that captures the connections between edges and between edges and sub-structures. Additionally, we designed a smoothing algorithm for hex-dominant meshes that enhances hex cell quality, even in meshes containing various cell types. We evaluate the effectiveness of our framework by applying it to many hex-dominant meshes produced by three state-of-the-art hex-dominant meshing techniques. Our results achieve various levels of reduction in the number of non-hex cells of the input meshes, affirming the applicability of our framework for improving the hex-dominant meshes.

## Project Components
- [x] Mesh Data Structure for both Hex and Hex-dominant Mesh
- [x] Hybrid Base Complex Extraction Algorithm
- [x] Structure Simplification Algorithm
- [x] Example Codes

### ToDo
- [ ] Blender Visualization Utilities

## Dependences

- numpy
- tqdm
- libigl
- trimesh
- rtree
- networkx
- pandas

### Example Results
[Examples](https://structure-informed-hex-dom-simplification.pages.dev)

## Cite

```
@ARTICLE{11408942,
  author={Si, Lei and Deng, Qixin and Jin, Aobo and Chen, Guoning},
  journal={IEEE Transactions on Visualization and Computer Graphics}, 
  title={Structure-Informed Hex-dominant Mesh Simplification}, 
  year={2026},
  volume={},
  number={},
  pages={1-13},
  keywords={Faces;Three-dimensional displays;Motorcycles;Mesh generation;Complexity theory;Smoothing methods;Topology;Solid modeling;Silicon;Periodic structures;Hex-dominant meshes;structure-informed;simplification},
  doi={10.1109/TVCG.2026.3667544}}
```

