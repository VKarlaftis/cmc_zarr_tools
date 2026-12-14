#!/usr/bin/env python

### Resample 2D slices to reference grid (retain high resolution)
import sys

def main():
    nargs = len(sys.argv)-1
    if nargs<3:
        print("\nUsage: resample_to_ref <input_slice> <ref_slice> <output_slice>\n")
        exit(1)

    # Do the imports after the help
    from pathlib import Path
    from fsl.data.image import Image
    from scipy.ndimage import map_coordinates
    import numpy as np

    slice_file = Path(sys.argv[1])
    ref_file = Path(sys.argv[2])
    output_file = Path(sys.argv[3])

    # Load reference once
    ref_img_nib = Image(str(ref_file))
    ref_affine = ref_img_nib.getAffine('voxel', 'world')
    ref_shape = ref_img_nib.shape
    if len(ref_shape) != 3:
        raise ValueError(f'Reference must be 3D, got shape={ref_shape}')
    # Find singleton axis
    ref_axes = []
    ref_singleton_axis = []
    for axis, size in enumerate(ref_shape):
        if size == 1:
            ref_singleton_axis.append(axis)
        else:
            ref_axes.append(axis)
    if len(ref_axes) != 2 or len(ref_singleton_axis) != 1:
        raise ValueError(f'Reference must have exactly one singleton axis, got shape={ref_shape}')
    ref_singleton_axis = ref_singleton_axis[0]

    # Build reference 2D grid once (slice at the singleton axis), then convert to world coords once
    ref_2d_shape = tuple(ref_shape[axis] for axis in ref_axes)
    ref_coords = np.meshgrid(
        np.arange(ref_2d_shape[0], dtype=np.float32),
        np.arange(ref_2d_shape[1], dtype=np.float32),
        indexing='ij'
    )
    coords_ref = [np.zeros_like(ref_coords[0]) for _ in range(3)]
    for axis, coords in zip(ref_axes, ref_coords):
        coords_ref[axis] = coords
    coords_ref_flat = np.array(coords_ref + [np.ones_like(ref_coords[0])], dtype=np.float32).reshape(4, -1)
    coords_world = ref_affine @ coords_ref_flat

    slice_img_nib = Image(str(slice_file))
    slice_data = np.asarray(slice_img_nib.data, dtype=np.float32).squeeze()
    slice_shape = slice_img_nib.shape
    if len(slice_shape) != 3:
        raise ValueError(f'Slice must be 3D, got shape={slice_shape}')
    slice_axes = [axis for axis, size in enumerate(slice_shape) if size != 1]
    if len(slice_axes) != 2:
        raise ValueError(f'Slice must have exactly one singleton axis, got shape={slice_axes}')

    # Convert world coords to this slice voxel space
    slice_affine_inv = slice_img_nib.getAffine("world", "voxel")
    coords_slice_flat = slice_affine_inv @ coords_world
    coords_slice_2d = coords_slice_flat[slice_axes, :].reshape(2, *ref_2d_shape)

    output_array_2d = map_coordinates(
                        slice_data,
                        coords_slice_2d,
                        order=3,
                        mode='constant',
                        cval=0.0,
                      ).astype(np.float32, copy=False)

    # Expand back to 3D for output (with the singleton axis at 0)
    output_array_3d = np.zeros(ref_shape, dtype=np.float32)
    output_slice = [slice(None)] * 3
    output_slice[ref_singleton_axis] = 0
    output_array_3d[tuple(output_slice)] = output_array_2d

    output_img = Image(output_array_3d, header=ref_img_nib.header)
    output_img.save(str(output_file))


if __name__ == "__main__":
    main()
