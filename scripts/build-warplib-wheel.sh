#!/usr/bin/env bash
# Build the warplib-cpu wheel: WarpLib and the managed assemblies it references
# (net10.0, framework-dependent, AnyCPU), with no native libraries.
#
# Usage: scripts/build-warplib-wheel.sh OUT_DIR
#
# Stdout is the wheel's path and nothing else; build output and the version go to
# stderr. The version comes from `git describe --tags` on v* tags: exactly on
# v2.0.0dev41 it is 2.0.0.dev41, N commits later 2.0.0.dev41+N.g<sha>.
# WARPLIB_VERSION overrides it (needed where no tag is reachable, e.g. shallow clones).
#
# Requires git, the .NET 10 SDK and uv. Packaging files: packaging/warplib-cpu/.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUT_DIR" >&2
  exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$1"
out_dir=$(cd "$1" && pwd)

# Assemblies shipped beside WarpLib.dll. Keep in sync with
# packaging/warplib-cpu/THIRD_PARTY_NOTICES.md; the build fails if WarpLib's
# runtime references change. SkiaSharp is referenced only inside image-export
# method bodies, so loading WarpLib does not need it and the host provides it.
bundled=(WarpLib TorchSharp Accord Accord.Math Accord.Math.Core MathNet.Numerics
  BitMiracle.LibTiff.NET CommandLine Newtonsoft.Json ZLinq)
host_provided=(SkiaSharp)

if [[ -n "${WARPLIB_VERSION:-}" ]]; then
  version=$WARPLIB_VERSION
else
  if ! describe=$(git -C "$repo" describe --tags --match 'v*' --long --abbrev=12 2>/dev/null); then
    echo "error: no v* tag is reachable from HEAD (shallow clone?); set WARPLIB_VERSION" >&2
    exit 1
  fi
  # <tag>-<distance>-g<sha>; the tag itself may contain dashes.
  sha=${describe##*-g}
  rest=${describe%-g*}
  distance=${rest##*-}
  tag=${rest%-*}
  # PEP 440 spelling of the tag: v2.0.0dev41 -> 2.0.0.dev41
  base=$(sed -E 's/^v//; s/([0-9])(dev|post)([0-9]+)/\1.\2\3/g' <<<"$tag")
  if [[ $distance == 0 ]]; then
    version=$base
  else
    version="$base+$distance.g$sha"
  fi
fi
echo "warplib-cpu version: $version" >&2

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Intermediate and output folders live in $work so the build neither reads nor
# disturbs the repository's bin/, Release/ and obj/ folders. Warp's Release
# configuration targets x64 for TorchSharp; the wheel must load on any platform.
# Embedded PDBs give stack traces line numbers; mapping the checkout and the
# temporary folder (generated sources) keeps build-machine paths out of them, so
# the assemblies depend only on the sources.
dotnet build "$repo/WarpLib/WarpLib.csproj" -c Release -nologo -v:q -clp:ErrorsOnly \
  -nodeReuse:false -p:UseSharedCompilation=false \
  --artifacts-path "$work/artifacts" -p:OutputPath="$work/bin/" \
  -p:PlatformTarget=AnyCPU -p:CopyLocalLockFileAssemblies=true \
  -p:DebugType=embedded -p:PathMap="$repo=/_/warp%2C$work=/_/build" >&2

# Compare the managed runtime assemblies recorded in WarpLib.deps.json with the
# bundled list, so a new or dropped dependency cannot silently change the wheel.
actual=$(uv run --no-project --quiet python -I -c '
import json, pathlib, sys
deps = json.loads(pathlib.Path(sys.argv[1]).read_text())
names = set()
for target in deps["targets"].values():
    for library in target.values():
        for asset in library.get("runtime", {}):
            names.add(pathlib.PurePosixPath(asset).stem)
print("\n".join(sorted(names)))
' "$work/bin/WarpLib.deps.json")
expected=$(printf '%s\n' "${bundled[@]}" "${host_provided[@]}" | LC_ALL=C sort)
actual=$(LC_ALL=C sort <<<"$actual")
if [[ "$actual" != "$expected" ]]; then
  echo "error: WarpLib's managed dependencies changed; update the bundled list and notices" >&2
  diff <(echo "$expected") <(echo "$actual") >&2 || true
  exit 1
fi

stage="$work/stage"
cp -R "$repo/packaging/warplib-cpu" "$stage"
find "$stage" -name __pycache__ -prune -exec rm -rf {} +
cp "$repo/LICENSE" "$stage/LICENSE"
mkdir "$stage/warplib_cpu/lib"
for name in "${bundled[@]}"; do
  cp "$work/bin/$name.dll" "$stage/warplib_cpu/lib/"
done
printf '__version__ = "%s"\n' "$version" > "$stage/warplib_cpu/_version.py"

# Zip entry timestamps follow the commit, so rebuilding a commit repeats them.
if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
  SOURCE_DATE_EPOCH=$(git -C "$repo" log -1 --format=%ct)
  export SOURCE_DATE_EPOCH
fi
uv build --wheel --quiet --out-dir "$work/dist" "$stage" >&2

wheels=("$work"/dist/*.whl)
if [[ ${#wheels[@]} -ne 1 || ! -f ${wheels[0]} ]]; then
  echo "error: expected one wheel, found: ${wheels[*]}" >&2
  exit 1
fi
wheel="$out_dir/$(basename "${wheels[0]}")"
mv -f "${wheels[0]}" "$wheel"
echo "$wheel"
