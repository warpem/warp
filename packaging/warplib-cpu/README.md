# warplib-cpu

WarpLib, the core library of [Warp](https://github.com/warpem/warp), as managed
.NET assemblies (net10.0, framework-dependent) for applications that load WarpLib
into their own process. The wheel contains no native code: anything that calls
Warp's GPU libraries, libtorch or SkiaSharp needs those from elsewhere.

```python
import warplib_cpu

warplib_cpu.ASSEMBLY_DIR  # pathlib.Path to the folder with WarpLib.dll
```

Bundled assemblies:

- WarpLib (GPL-3.0-only)
- TorchSharp, Warp's fork of the managed bindings (MIT)
- Accord, Accord.Math, Accord.Math.Core (LGPL-2.1)
- MathNet.Numerics, CommandLineParser, Newtonsoft.Json, ZLinq (MIT)
- BitMiracle.LibTiff.NET (BSD-3-Clause)

See `THIRD_PARTY_NOTICES.md` in the distribution for their notices.

If you use Warp in your research, please cite
[10.5281/zenodo.13982246](https://doi.org/10.5281/zenodo.13982246).
