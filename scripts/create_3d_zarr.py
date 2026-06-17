#!/usr/bin/env python

# Create a 3D stack from 2D resampled images
import sys


def main():
    nargs = len(sys.argv)-1
    if nargs<4:
        print("\nUsage: create_3d_zarr <input_dir> <ref_slice> <output_zarr> <slice_axis>\n")
        exit(1)
    
    # Do the imports after the help
    from pathlib import Path
    import re
    import zarr
    import numpy as np
    import nibabel as nib

    slice_dir = Path(sys.argv[1])
    ref_file = Path(sys.argv[2])
    output_file = Path(sys.argv[3])
    slice_axis = sys.argv[4].lower()

    def natural_key(path):
        parts = re.split(r'(\d+)', path.name)
        return [int(p) if p.isdigit() else p.lower() for p in parts]

    slice_files = sorted(slice_dir.glob('*.nii.gz'), key=natural_key)

    if len(slice_files) == 0:
        raise ValueError(f'No slices found in {slice_dir}')

    # Load reference metadata once
    ref_img_nib = nib.load(str(ref_file))
    ref_affine = ref_img_nib.affine.copy()

    # Create output Zarr group
    root = zarr.open_group(str(output_file), mode='w', zarr_format=2)

    # Input slices are stored as 3D volumes; a 4th dimension is allowed only as a singleton axis or a 3-vector channel axis.
    first_img = nib.load(str(slice_files[0]))
    fshape = first_img.shape
    if len(fshape) == 4:
        if fshape[3] == 1:
            vector_channels = 1
            spatial_shape = fshape[:3]
        elif fshape[3] == 3:
            vector_channels = 3
            spatial_shape = fshape[:3]
        else:
            raise ValueError(f'4D input is only supported when the last dimension has length 3, got {fshape[3]}')
    elif len(fshape) == 3:
        vector_channels = 1
        spatial_shape = fshape
    else:
        raise ValueError(f'Unsupported input rank: {len(fshape)}. Expected 3D or 4D with a 3-vector channel axis.')

    if slice_axis == 'sagittal':
        y, z = spatial_shape[1], spatial_shape[2]
        slices_per_file = spatial_shape[0]
        x = len(slice_files) * slices_per_file
        chunks = (spatial_shape[2], spatial_shape[1], 1)
    elif slice_axis == 'coronal':
        x, z = spatial_shape[0], spatial_shape[2]
        slices_per_file = spatial_shape[1]
        y = len(slice_files) * slices_per_file
        chunks = (spatial_shape[2], 1, spatial_shape[0])
    elif slice_axis == 'axial':
        x, y = spatial_shape[0], spatial_shape[1]
        slices_per_file = spatial_shape[2]
        z = len(slice_files) * slices_per_file
        chunks = (1, spatial_shape[1], spatial_shape[0])
    else:
        raise ValueError(f"Unknown slice axis: {slice_axis}, expecting 'coronal', 'sagittal', or 'axial'.")

    # Store as (Z, Y, X[, C]) to match axis annotation [z, y, x, c]
    arr0_shape = (z, y, x) + ((vector_channels,) if vector_channels == 3 else ())
    arr0_chunks = tuple(min(1024, c) for c in chunks) + ((3,) if vector_channels == 3 else ())

    arr0 = root.create_array(
        '0',
        shape=arr0_shape,
        chunks=arr0_chunks,
        dtype='float32',
    )

    # Extract voxel size and origin
    voxel_x = float(np.linalg.norm(ref_affine[:3, 0]))
    voxel_y = float(np.linalg.norm(ref_affine[:3, 1]))
    voxel_z = float(np.linalg.norm(ref_affine[:3, 2]))
    origin = ref_affine[:3, 3].copy()

    # Build diagonal affine
    affine_xyz = np.array([
        [voxel_x, 0.0, 0.0, float(origin[0])],
        [0.0, voxel_y, 0.0, float(origin[1])],
        [0.0, 0.0, voxel_z, float(origin[2])],
    ], dtype=np.float64)

    # Orientation metadata
    orientation = {'x': 'l', 'y': 'a', 'z': 's'}

    # Initialise multiscales
    max_levels = 6
    switch_threshold = 512
    min_plane_size = 32

    levels = []
    cum_fx, cum_fy, cum_fz = 1, 1, 1
    cur_x, cur_y, cur_z = x, y, z

    for level_idx in range(1, max_levels + 1):
        # Determine main axis (stacking) and the two in-plane axes
        main_axis = {'sagittal': 'x', 'coronal': 'y', 'axial': 'z'}[slice_axis]
        axes_cur = {'x': cur_x, 'y': cur_y, 'z': cur_z}
        in_axes = [a for a in ('x', 'y', 'z') if a != main_axis]

        plane_min = min(axes_cur[in_axes[0]], axes_cur[in_axes[1]])
        if plane_min < min_plane_size:
            break

        use_main_downsample = (plane_min <= switch_threshold) and (axes_cur[main_axis] >= 2)

        step = {}
        for a in ('x', 'y', 'z'):
            if a == main_axis:
                step[a] = 2 if use_main_downsample else 1
            else:
                step[a] = 2 if axes_cur[a] >= 2 else 1

        if (step['x'], step['y'], step['z']) == (1, 1, 1):
            break

        cum_fx *= step['x']
        cum_fy *= step['y']
        cum_fz *= step['z']

        out_x = x // cum_fx
        out_y = y // cum_fy
        out_z = z // cum_fz
        if out_x == 0 or out_y == 0 or out_z == 0:
            break

        level_name = str(level_idx)
        if slice_axis == 'sagittal':
            level_chunks = (min(512, out_z), min(512, out_y), 1)
        elif slice_axis == 'coronal':
            level_chunks = (min(512, out_z), 1, min(512, out_x))
        elif slice_axis == 'axial':
            level_chunks = (1, min(512, out_y), min(512, out_x))
        else:
            raise ValueError(f"Unknown slice axis: {slice_axis}, expecting 'coronal', 'sagittal', or 'axial'.")

        # Level arrays: include channel axis when present
        level_shape = (out_z, out_y, out_x) + ((vector_channels,) if vector_channels == 3 else ())
        level_chunks_full = level_chunks + ((3,) if vector_channels == 3 else ())

        level_array = root.create_array(
            level_name,
            shape=level_shape,
            chunks=level_chunks_full,
            dtype='float32',
        )

        # buffer shape depends on which plane is produced per slice
        if main_axis == 'x':
            buffer_shape = (out_z, out_y)
        elif main_axis == 'y':
            buffer_shape = (out_z, out_x)
        else:
            buffer_shape = (out_y, out_x)
        if vector_channels == 3:
            buffer_shape = buffer_shape + (3,)

        levels.append({
            'name': level_name,
            'array': level_array,
            'cum_fx': cum_fx,
            'cum_fy': cum_fy,
            'cum_fz': cum_fz,
            'out_x': out_x,
            'out_y': out_y,
            'out_z': out_z,
            'x_trim': out_x * cum_fx,
            'y_trim': out_y * cum_fy,
            'z_trim': out_z * cum_fz,
            'buffer': np.zeros(buffer_shape, dtype=np.float32),
            'buffer_count': 0,
            'slice_out_idx': 0,
        })

        cur_x, cur_y, cur_z = out_x, out_y, out_z

    # ==== Main loop: load slices and update zarr ====
    overall_min = float('inf')
    overall_max = float('-inf')

    for i, p in enumerate(slice_files):
        img = nib.load(str(p))

        # iterate over all slices contained in this file along the stacking axis
        for s in range(slices_per_file):
            global_idx = i * slices_per_file + s

            if slice_axis == 'sagittal':
                data_plane = np.asarray(img.dataobj[s, :, :, ...], dtype=np.float32)
                expected_shape = (y, z)
                main_axis = 'x'
            elif slice_axis == 'coronal':
                data_plane = np.asarray(img.dataobj[:, s, :, ...], dtype=np.float32)
                expected_shape = (x, z)
                main_axis = 'y'
            elif slice_axis == 'axial':
                data_plane = np.asarray(img.dataobj[:, :, s, ...], dtype=np.float32)
                expected_shape = (x, y)
                main_axis = 'z'
            else:
                raise ValueError(f"Unknown slice axis: {slice_axis}, expecting 'coronal', 'sagittal', or 'axial'.")

            if len(fshape) == 4 and fshape[3] == 1:
                data_plane = np.squeeze(data_plane, axis=-1)

            if vector_channels == 3:
                if data_plane.ndim != 3 or data_plane.shape[2] != 3:
                    raise ValueError(f'4D input must expose a trailing channel axis of length 3; got {data_plane.shape} for {p.name} slice {s}')
                spatial_plane = data_plane[..., :3]
            else:
                if data_plane.ndim != 2:
                    raise ValueError(f'shape mismatch for {p.name} slice {s}: expected 2D data, got {data_plane.shape}')
                spatial_plane = data_plane

            if spatial_plane.shape[:2] != expected_shape:
                raise ValueError(f'shape mismatch for {p.name} slice {s}: {spatial_plane.shape[:2]} != {expected_shape}')

            # write into the full-resolution array (transpose so data aligns Z,Y,X)
            if vector_channels == 3:
                plane_for_store = spatial_plane.transpose(1, 0, 2)
                if main_axis == 'x':
                    arr0[:, :, global_idx, :] = plane_for_store
                elif main_axis == 'y':
                    arr0[:, global_idx, :, :] = plane_for_store
                else:
                    arr0[global_idx, :, :, :] = plane_for_store
            else:
                plane_for_store = spatial_plane.T
                if main_axis == 'x':
                    arr0[:, :, global_idx] = plane_for_store
                elif main_axis == 'y':
                    arr0[:, global_idx, :] = plane_for_store
                else:
                    arr0[global_idx, :, :] = plane_for_store

            # Track min/max
            smin = float(spatial_plane.min())
            smax = float(spatial_plane.max())
            if smin < overall_min:
                overall_min = smin
            if smax > overall_max:
                overall_max = smax

            # Write pyramid levels from the same slice
            for lvl in levels:
                if main_axis == 'x' and global_idx >= lvl['x_trim']:
                    continue
                if main_axis == 'y' and global_idx >= lvl['y_trim']:
                    continue
                if main_axis == 'z' and global_idx >= lvl['z_trim']:
                    continue

                dims = {'x': ('y', 'z'), 'y': ('x', 'z'), 'z': ('x', 'y')}[main_axis]
                cum0 = lvl[f'cum_f{dims[0]}']
                cum1 = lvl[f'cum_f{dims[1]}']
                out0 = lvl[f'out_{dims[0]}']
                out1 = lvl[f'out_{dims[1]}']
                trim0 = out0 * cum0
                trim1 = out1 * cum1
                d2 = spatial_plane[:trim0, :trim1]

                if vector_channels == 3:
                    plane_down = d2.reshape(out0, cum0, out1, cum1, 3).mean(axis=(1, 3), dtype=np.float32).transpose(1, 0, 2)
                else:
                    plane_down = d2.reshape(out0, cum0, out1, cum1).mean(axis=(1, 3), dtype=np.float32).T

                main_steps = lvl[f'cum_f{main_axis}']

                if main_steps == 1:
                    if vector_channels == 3:
                        if main_axis == 'x':
                            lvl['array'][:, :, global_idx, :] = plane_down
                        elif main_axis == 'y':
                            lvl['array'][:, global_idx, :, :] = plane_down
                        else:
                            lvl['array'][global_idx, :, :, :] = plane_down
                    else:
                        if main_axis == 'x':
                            lvl['array'][:, :, global_idx] = plane_down
                        elif main_axis == 'y':
                            lvl['array'][:, global_idx, :] = plane_down
                        else:
                            lvl['array'][global_idx, :, :] = plane_down
                else:
                    lvl['buffer'] += plane_down
                    lvl['buffer_count'] += 1
                    if lvl['buffer_count'] == main_steps:
                        averaged = (lvl['buffer'] / main_steps).astype(np.float32, copy=False)
                        if vector_channels == 3:
                            if main_axis == 'x':
                                lvl['array'][:, :, lvl['slice_out_idx'], :] = averaged
                            elif main_axis == 'y':
                                lvl['array'][:, lvl['slice_out_idx'], :, :] = averaged
                            else:
                                lvl['array'][lvl['slice_out_idx'], :, :, :] = averaged
                        else:
                            if main_axis == 'x':
                                lvl['array'][:, :, lvl['slice_out_idx']] = averaged
                            elif main_axis == 'y':
                                lvl['array'][:, lvl['slice_out_idx'], :] = averaged
                            else:
                                lvl['array'][lvl['slice_out_idx'], :, :] = averaged
                        lvl['slice_out_idx'] += 1
                        lvl['buffer'].fill(0)
                        lvl['buffer_count'] = 0

    # Metadata
    root.attrs['data_min'] = float(overall_min)
    root.attrs['data_max'] = float(overall_max)

    datasets = []
    for idx in range(0, len(levels) + 1):
        if idx == 0:
            fx = fy = fz = 1
            path = '0'
        else:
            lvl = levels[idx - 1]
            fx, fy, fz = lvl['cum_fx'], lvl['cum_fy'], lvl['cum_fz']
            path = lvl['name']

        sx = voxel_x * fx
        sy = voxel_y * fy
        sz = voxel_z * fz

        tx = 0.5 * (fx - 1) * voxel_x
        ty = 0.5 * (fy - 1) * voxel_y
        tz = 0.5 * (fz - 1) * voxel_z

        if vector_channels == 3:
            datasets.append({
                'path': path,
                'coordinateTransformations': [
                    {'type': 'scale', 'scale': [sz, sy, sx, 1.0]},
                    {'type': 'translation', 'translation': [tz, ty, tx, 0.0]},
                ],
            })
        else:
            datasets.append({
                'path': path,
                'coordinateTransformations': [
                    {'type': 'scale', 'scale': [sz, sy, sx]},
                    {'type': 'translation', 'translation': [tz, ty, tx]},
                ],
            })

    axes_list = [
        {'name': 'z', 'type': 'space', 'unit': 'millimeter'},
        {'name': 'y', 'type': 'space', 'unit': 'millimeter'},
        {'name': 'x', 'type': 'space', 'unit': 'millimeter'},
    ]
    if vector_channels == 3:
        axes_list.append({'name': 'c', 'type': 'channel'})

    coord_scale = [1.0, 1.0, 1.0] + ([1.0] if vector_channels == 3 else [])

    root.attrs['multiscales'] = [{
        'axes': axes_list,
        'coordinateTransformations': [
            {'type': 'scale', 'scale': coord_scale}
        ],
        'datasets': datasets,
        'name': '',
        'type': 'median window 2x2x2',
        'version': '0.4',
    }]

    # Store nifti metadata
    nifti_group = root.create_group('nifti')
    nifti_group.create_array('0', shape=(348,), chunks=(348,), dtype='uint8')

    dim_list = [int(x), int(y), int(z)]
    if vector_channels == 3:
        dim_list.append(3)

    nifti_group.attrs.update({
        'Affine': affine_xyz[:3, :4].tolist(),
        'Dim': dim_list,
        'VoxelSize': [voxel_x, voxel_y, voxel_z],
        'Orientation': orientation,
        'SForm': 'aligned_anat',
        'QForm': '',
        'QuaternOffset': {
            'x': float(origin[0]),
            'y': float(origin[1]),
            'z': float(origin[2]),
        },
        'Unit': {'L': 'mm', 'T': 's'},
        'DataType': 'single',
        'BitDepth': 32,
        'NIIHeaderSize': 348,
    })


if __name__ == "__main__":
    main()
