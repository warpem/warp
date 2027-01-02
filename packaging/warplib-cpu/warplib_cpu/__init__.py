"""Warp's managed WarpLib assemblies (net10.0, framework-dependent).

The package contains only managed .NET assemblies. Load them into a .NET
process, for example through an AssemblyLoadContext resolver that probes
``ASSEMBLY_DIR``. Code paths that call Warp's native libraries, libtorch or
SkiaSharp need those libraries from elsewhere.
"""

from pathlib import Path

from ._version import __version__

ASSEMBLY_DIR: Path = Path(__file__).resolve().parent / "lib"
"""Folder containing WarpLib.dll and the managed assemblies it references."""

__all__ = ["ASSEMBLY_DIR", "__version__"]
