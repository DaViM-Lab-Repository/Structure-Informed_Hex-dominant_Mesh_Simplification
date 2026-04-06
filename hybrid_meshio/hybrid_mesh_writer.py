
def save_into_hybrid_format(file_path, vertices, faces, hybrid_cells):
    nv = len(vertices)
    nf = len(faces)
    nc = len(hybrid_cells) * 3
    with open(file_path, 'w') as f:
        # first line
        f.write(f"{nv} {nf} {nc}\n")
        # vertices
        for xyz in vertices:
            f.write(f"{xyz[0]} {xyz[1]} {xyz[2]}\n")
        # faces
        for face in faces:
            f_nv = len(face)
            f.write(f"{f_nv} ")
            for v in face:
                f.write(f"{v} ")
            f.write("\n")
        # cells
        for cell in hybrid_cells:
            c_nf = len(cell[0])
            # fids
            f.write(f"{c_nf} ")
            for fid in cell[0]:
                f.write(f"{fid} ")
            f.write("\n")
            # face orientation
            f.write(f"{c_nf} ")
            for fo in cell[1]:
                f.write(f"{fo} ")
            f.write("\n")
        # cell orientation
        for cell in hybrid_cells:
            f.write(f"{cell[2]}\n")
    return
