# Tomogram reconstruction

[`ts_reconstruct`](./api/tilt_series.md#ts_reconstruct), and **Reconstruct Full Tomograms** in Warp, reconstruct each
tilt series by weighted backprojection in real space. The tomogram has the dimensions set in the settings, at the pixel
size given by `--angpix`. [Template matching](./template_matching_refinement.md) builds its volume the same way.

## Tilt images

Each tilt is scaled to the reconstruction's pixel size. Masked areas are filled with noise, unless `--dont_mask` is
given.

Unless `--dont_normalize` is given, each tilt is converted to contrast, I/Ī − 1, where Ī is the median of its central 50%
in each dimension. All tilts then share one signal scale, which requires averages proportional to electron counts,
without an offset or high-pass. Each tilt is high-passed at a wavelength equal to the tomogram's thickness. One factor
per tilt series then brings the RMS standard deviation of its tilts to 1.

Unless `--dont_invert` is given, the contrast is inverted.

## Weighted backprojection

Each used tilt is filtered by:

- its density weight: the reciprocal of the number of used tilts' slices that overlap each frequency in 3D Fourier
  space, with each slice 1/thickness wide along z;
- its dose and tilt weights;
- the sign of its CTF (phase flipping), at a series of defoci spaced so that the CTF phase at Nyquist changes by 0.2 rad
  between neighbors.

The filtered tilts are interpolated to twice their pixel density. Every voxel samples them at its own image position,
with cubic B-spline interpolation whose kernel is divided out in the filter, and at its own defocus, interpolating
linearly between neighboring defoci. Positions and defoci follow Warp's full geometry, including image shifts, specimen
deformation and defocus handedness. They are evaluated every 16 voxels and interpolated in between.

Voxel values are densities: at the frequencies where all tilts overlap, the tomogram's sum along z equals the
projections. With white noise in the tilts, the noise standard deviation therefore scales with 1/thickness in voxels.
The CTF magnitude is not corrected. `--deconv` also writes a copy filtered by a deconvolution for the CTF at the defocus
of the middle tilt, in *reconstruction/deconv*.

## Half-tomograms

`--halfmap_frames` also reconstructs two tomograms from all tilts' odd and even frame averages, and `--halfmap_tilts`
from alternating tilts, whose density weights count only that half's tilts. They are written to *reconstruction/odd* and
*reconstruction/even*. With `--deconv`, only their deconvolved versions are written.
