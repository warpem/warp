# EER handling

Rudimentary support for Thermo Fisher Scientific's Electron Event Registration (EER) format is implemented in Warp & M `>=1.0.9`. 
EER supports very fine exposure fractionation, which can be subjected to *in silico* exposure grouping later when the data are processed. 
EER's compression efficiency is similar to TIFF.

EER is available as input format in Warp. 
When selected, a new setting will appear in the UI: **EER frame group**. 
This determines how many consecutive frames will be summed up without taking into account any alignment when an EER frame series is read. 
Set a smaller value if you expect fast motion at the beginning of an exposure, e.g. because you're collecting on a tilted sample. 
If the overall number of frames isn't divisible by the group size, the last incomplete group will be dropped.

The **Exposure** setting in Warp refers to the cumulative exposure of 1 group of frames, i.e. you will likely need to adjust it if you change the group size. 
Please note that the group size currently can't be changed for M's processing later. 
M also doesn't implement any optimizations for finely fractionated data yet, so if you set the group size too small, you might run out of memory.

## Detector references in WarpWorker2

For EER, specify the pixel size of the 4096 × 4096 physical detector. The gain can be
4096, 8192 or 16384 pixels square. Each event uses its own subpixel position and the
corresponding gain value.

The optional defect map is always **4096 × 4096** (0 for good pixels, 1 for defects).
The same flips and transpose apply to both references. For each frame group the renderer
discards events from masked pixels and estimates their signal from nearby good pixels
after gain correction. It distributes that estimate evenly across each masked pixel's
4 × 4 subpixels before Fourier cropping to the output size.
