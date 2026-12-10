#include "Functions.h"
#include <math_constants.h>

namespace {
// Slab footprint of slice s at 3D frequency k (cycles/px): slices are 1/thickness wide along z, the axis the
// reconstructed volume is bounded in, so the width along the slice normal shrinks with cos(tilt).
__device__ float Footprint(float distance, float normalZ, float thickness)
{
    return fmaxf(0.f, 1.f - thickness * fabsf(distance) / fmaxf(fabsf(normalZ), .1f));
}
// Exact WBP weight of tilt t at 2D frequency (u, v): 1 / the number of slices overlapping that point, 0 from the
// Nyquist circle on. r holds column-major specimen-to-image rotations; R_t^T (u, v, 0) places the point in 3D and the
// third row of R_s is the normal of slice s.
__global__ void Density(float* w, int2 im, int tilts, const float* r, const float* used, float thickness)
{
    size_t slice = size_t(im.x / 2 + 1) * im.y, total = slice * tilts;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total; i += gridDim.x * size_t(blockDim.x))
    {
        int t = int(i / slice), j = int(i % slice), x = j % (im.x / 2 + 1), y = j / (im.x / 2 + 1);
        if (y > im.y / 2) y -= im.y;
        float u = x / float(im.x), v = y / float(im.y);
        if (u * u + v * v >= .25f) { w[i] = 0; continue; }
        const float* a = r + t * 9;
        float kx = a[0] * u + a[1] * v, ky = a[3] * u + a[4] * v, kz = a[6] * u + a[7] * v;
        float rho = 0;
        for (int s = 0; s < tilts; s++)
        {
            if (used[s] == 0) continue;
            const float* b = r + s * 9;
            rho += Footprint(kx * b[2] + ky * b[5] + kz * b[8], b[8], thickness);
        }
        w[i] = rho > 0 ? 1 / rho : 0;
    }
}
__device__ float SincPi(float x) { return x == 0 ? 1.f : sinpif(x) / (CUDART_PI_F * x); }
// The spectrum of an image of `big` pixels holding the tilt's `im` pixels interpolated, at each defocus bin:
// out[b] = ft * weight * sign(ctf[b]) * scale / (sinc^4(fx) sinc^4(fy)), zero at frequencies the tilt does not hold.
// The sign flips phases; weight holds the tilt's density, dose and tilt weights. fx and fy are in cycles per big
// pixel, so the last factor combines the B-spline prefilter with the inverse of the cubic B-spline kernel at the
// sampled pixel size, giving BackprojectStacks unit transfer on average. scale = big pixels / im pixels keeps the
// values through an inverse transform normalized by the big image's size.
__global__ void FilterStack(const float2* ft, const float* weight, const float* ctf, float2* out, int2 im, int2 big, int bins)
{
    size_t slice = size_t(im.x / 2 + 1) * im.y, bigSlice = size_t(big.x / 2 + 1) * big.y, total = bigSlice * bins;
    float scale = float(big.x) * big.y / (float(im.x) * im.y);
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total; i += gridDim.x * size_t(blockDim.x))
    {
        size_t b = i / bigSlice, o = i % bigSlice;
        int x = int(o % (big.x / 2 + 1)), y = int(o / (big.x / 2 + 1));
        if (y > big.y / 2) y -= big.y;
        // The tilt's Nyquist row and column are left out; the density weights are zero there.
        if (2 * x >= im.x || 2 * abs(y) >= im.y) { out[i] = make_float2(0, 0); continue; }
        size_t j = size_t((y + im.y) % im.y) * (im.x / 2 + 1) + x;
        float c = SincPi(x / float(big.x)) * SincPi(y / float(big.y));
        c *= c; c *= c;
        float value = ctf[b * slice + j];
        float flip = value > 0 ? 1.f : (value < 0 ? -1.f : 0.f);
        float factor = weight[j] * flip * scale / c;
        out[i] = make_float2(ft[j].x * factor, ft[j].y * factor);
    }
}
// Cubic B-spline in x and y from four hardware-filtered fetches (Ruijters et al. 2008), linear across the
// defocus layers z. Coordinates are unnormalized texel coordinates.
__device__ float SampleStack(cudaTextureObject_t tex, float x, float y, float z)
{
    float cx = x - .5f, cy = y - .5f, ix = floorf(cx), iy = floorf(cy), fx = cx - ix, fy = cy - iy;
    float ox = 1 - fx, oy = 1 - fy;
    float wx0 = ox * ox * ox / 6, wx1 = 2.f / 3 - .5f * fx * fx * (2 - fx), wx2 = 2.f / 3 - .5f * ox * ox * (2 - ox), wx3 = fx * fx * fx / 6;
    float wy0 = oy * oy * oy / 6, wy1 = 2.f / 3 - .5f * fy * fy * (2 - fy), wy2 = 2.f / 3 - .5f * oy * oy * (2 - oy), wy3 = fy * fy * fy / 6;
    float gx0 = wx0 + wx1, gx1 = wx2 + wx3, gy0 = wy0 + wy1, gy1 = wy2 + wy3;
    float hx0 = wx1 / gx0 - .5f + ix, hx1 = wx3 / gx1 + 1.5f + ix;
    float hy0 = wy1 / gy0 - .5f + iy, hy1 = wy3 / gy1 + 1.5f + iy;
    return gy0 * (gx0 * tex3D<float>(tex, hx0, hy0, z) + gx1 * tex3D<float>(tex, hx1, hy0, z)) +
           gy1 * (gx0 * tex3D<float>(tex, hx0, hy1, z) + gx1 * tex3D<float>(tex, hx1, hy1, z));
}
// Defocus layers of one tilt within a batch's 3D texture.
struct StackTilt { float first; int bins, layer; };
constexpr int MaxStackTilts = 128;
struct StackTilts { StackTilt tilt[MaxStackTilts]; };
// Each voxel interpolates its image position (tilt px) and defocus (um) in every tilt of the batch from that tilt's
// lattice of the full geometry, `spacing` voxels apart, samples the tilt's CTF-filtered stack there, and adds the
// batch's sum to the volume once. The stacks hold `big` pixels per tilt's `im`, so stack pixel 0 is tilt pixel 0 and
// the stack advances by big/im pixels per tilt pixel.
__global__ void BackprojectStacks(cudaTextureObject_t stacks, StackTilts tilts, int count, float step, int2 im, float2 density,
                                  float* volume, int3 d, const float3* __restrict__ geom, int3 grid, int spacing)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z;
    if (x >= d.x || y >= d.y) return;
    int ix = min(x / spacing, grid.x - 2), iy = min(y / spacing, grid.y - 2), iz = min(z / spacing, grid.z - 2);
    float fx = float(x) / spacing - ix, fy = float(y) / spacing - iy, fz = float(z) / spacing - iz;
    size_t lattice = size_t(grid.x) * grid.y * grid.z;
    const float3* cell = geom + (size_t(iz) * grid.y + iy) * grid.x + ix;
    float sum = 0;
    for (int t = 0; t < count; t++, cell += lattice)
    {
        float3 pos = make_float3(0, 0, 0);
        for (int k = 0; k < 2; ++k) for (int j = 0; j < 2; ++j) for (int h = 0; h < 2; ++h)
        {
            float w = (h ? fx : 1 - fx) * (j ? fy : 1 - fy) * (k ? fz : 1 - fz);
            float3 g = cell[(size_t(k) * grid.y + j) * grid.x + h];
            pos.x += w * g.x; pos.y += w * g.y; pos.z += w * g.z;
        }
        if (pos.x < 0 || pos.y < 0 || pos.x > im.x - 1 || pos.y > im.y - 1) continue;
        StackTilt s = tilts.tilt[t];
        float layer = s.layer + fminf(fmaxf((pos.z - s.first) / step, 0.f), s.bins - 1.f);
        sum += SampleStack(stacks, pos.x * density.x + .5f, pos.y * density.y + .5f, layer + .5f);
    }
    volume[(size_t(z) * d.y + y) * d.x + x] += sum;
}
__device__ float SliceAt(const float* c, int n, int x, int y)
{
    if (x < 0) { x = -x; y = -y; }
    if (x > n / 2) return 0;
    return c[((y % n + n) % n) * (n / 2 + 1) + x];
}
// The 3D transfer of the backprojection on an n^3 grid: every slice adds its 2D filter with the same slab
// footprint the density weights assume. r holds column-major specimen-to-image rotations.
__global__ void SliceTransfer(const float* c, float* o, int n, int tilts, const float* r, float thickness)
{
    size_t count = size_t(n) * (n / 2 + 1) * n;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += gridDim.x * size_t(blockDim.x))
    {
        int x = i % (n / 2 + 1), y = (i / (n / 2 + 1)) % n, z = i / (size_t(n) * (n / 2 + 1));
        if (y > n / 2) y -= n;
        if (z > n / 2) z -= n;
        float sum = 0;
        size_t slice = size_t(n) * (n / 2 + 1);
        for (int t = 0; t < tilts; t++)
        {
            const float* a = r + t * 9;
            float u = a[0] * x + a[3] * y + a[6] * z, v = a[1] * x + a[4] * y + a[7] * z, w = a[2] * x + a[5] * y + a[8] * z;
            float hat = Footprint(w / n, a[8], thickness);
            if (hat == 0) continue;
            int ix = floorf(u), iy = floorf(v);
            float fx = u - ix, fy = v - iy;
            const float* ct = c + t * slice;
            float h = (1 - fy) * ((1 - fx) * SliceAt(ct, n, ix, iy) + fx * SliceAt(ct, n, ix + 1, iy)) +
                      fy * ((1 - fx) * SliceAt(ct, n, ix, iy + 1) + fx * SliceAt(ct, n, ix + 1, iy + 1));
            sum += hat * h;
        }
        o[i] = (x == 0 && y == 0 && z == 0) ? 0 : sum;
    }
}
}

extern "C" __declspec(dllexport) int WbpDensityWeights(float* weights, int2 dims, int tilts, const float* rotations, const float* used, float thickness)
{
    float *r = nullptr, *u = nullptr;
    cudaError_t status = cudaMalloc(&r, tilts * 9 * sizeof(float));
    if (status == cudaSuccess) status = cudaMalloc(&u, tilts * sizeof(float));
    if (status == cudaSuccess) status = cudaMemcpy(r, rotations, tilts * 9 * sizeof(float), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(u, used, tilts * sizeof(float), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) { Density<<<1024, 128>>>(weights, dims, tilts, r, u, thickness); status = cudaGetLastError(); }
    cudaFree(r); cudaFree(u);
    return status;
}

// output holds `bins` spectra of stackDims images, which must be at least as large as dims.
extern "C" __declspec(dllexport) int WbpFilterStack(const float2* ft, const float* weights, const float* ctfs, float2* output,
    int2 dims, int2 stackDims, int bins)
{
    if (stackDims.x < dims.x || stackDims.y < dims.y) return cudaErrorInvalidValue;
    FilterStack<<<1024, 256>>>(ft, weights, ctfs, output, dims, stackDims, bins);
    return cudaGetLastError();
}

// stacks holds the CTF-filtered stacks of `count` tilts, one after another along z, as stackDims images of tilts with
// dims pixels: tilt t occupies bins[t] layers, the first at defocus firsts[t] (um), spaced by step. geometry holds each
// tilt's lattice of image positions (tilt px) and defoci (um), in the same order.
extern "C" __declspec(dllexport) int WbpBackprojectStacks(const float* stacks, int2 stackDims, int layers, int count,
    const float* firsts, const int* bins, float step, int2 dims, float* volume, int3 volumeDims, const float3* geometry, int3 grid, int spacing)
{
    if (count < 1 || count > MaxStackTilts) return cudaErrorInvalidValue;
    StackTilts tilts = {};
    int total = 0;
    for (int t = 0; t < count; total += bins[t], t++)
        tilts.tilt[t] = { firsts[t], bins[t], total };
    if (total != layers) return cudaErrorInvalidValue;

    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
    cudaExtent extent = make_cudaExtent(stackDims.x, stackDims.y, layers);
    cudaError_t status = cudaMalloc3DArray(&array, &desc, extent);
    if (status == cudaSuccess)
    {
        cudaMemcpy3DParms p = {};
        p.srcPtr = make_cudaPitchedPtr((void*)stacks, stackDims.x * sizeof(float), stackDims.x, stackDims.y);
        p.dstArray = array;
        p.extent = extent;
        p.kind = cudaMemcpyDeviceToDevice;
        status = cudaMemcpy3D(&p);
    }
    if (status == cudaSuccess)
    {
        cudaResourceDesc resource = {};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        cudaTextureDesc texDesc = {};
        texDesc.addressMode[0] = texDesc.addressMode[1] = texDesc.addressMode[2] = cudaAddressModeClamp;
        texDesc.filterMode = cudaFilterModeLinear;
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 0;
        status = cudaCreateTextureObject(&texture, &resource, &texDesc, nullptr);
    }
    if (status == cudaSuccess)
    {
        float2 density = make_float2(float(stackDims.x) / dims.x, float(stackDims.y) / dims.y);
        dim3 block(32, 8), blocks((volumeDims.x + 31) / 32, (volumeDims.y + 7) / 8, volumeDims.z);
        BackprojectStacks<<<blocks, block>>>(texture, tilts, count, step, dims, density, volume, volumeDims, geometry, grid, spacing);
        status = cudaGetLastError();
    }
    if (texture) cudaDestroyTextureObject(texture);
    if (array) cudaFreeArray(array);
    return status;
}

extern "C" __declspec(dllexport) int WbpSliceTransfer(const float* slices, float* output, int size, int tilts, const float* rotations, float thickness)
{
    float* r = nullptr;
    cudaError_t status = cudaMalloc(&r, tilts * 9 * sizeof(float));
    if (status == cudaSuccess) status = cudaMemcpy(r, rotations, tilts * 9 * sizeof(float), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) { SliceTransfer<<<1024, 128>>>(slices, output, size, tilts, r, thickness); status = cudaGetLastError(); }
    cudaFree(r);
    return status;
}
