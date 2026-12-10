#include "Functions.h"

namespace {
// One block per patch. Subtract the observed mean before zero-padding so a
// detector boundary never introduces a sharp constant-background edge.
__global__ void ExtractCentered(const float* input, int2 dims, const int3* origins, int box, float* output, int* invalid)
{
    __shared__ float sums[256];
    int3 origin=origins[blockIdx.x];
    int left=max(0,origin.x),top=max(0,origin.y),right=min(dims.x,origin.x+box),bottom=min(dims.y,origin.y+box);
    float sum=0;
    for(int i=threadIdx.x;i<box*box;i+=blockDim.x)
    {
        int x=origin.x+i%box,y=origin.y+i/box;
        if(x>=left && x<right && y>=top && y<bottom)sum+=input[(size_t)y*dims.x+x];
    }
    sums[threadIdx.x]=sum;__syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2)
    {if(threadIdx.x<stride)sums[threadIdx.x]+=sums[threadIdx.x+stride];__syncthreads();}
    float mean=sums[0]/max(1,max(0,right-left)*max(0,bottom-top));
    if(threadIdx.x==0 && !isfinite(mean)) atomicExch(invalid,1);
    for(int i=threadIdx.x;i<box*box;i+=blockDim.x)
    {
        int x=origin.x+i%box,y=origin.y+i/box;
        output[(size_t)origin.z*box*box+i]=(x>=left && x<right && y>=top && y<bottom)?input[(size_t)y*dims.x+x]-mean:0;
    }
}
// Accumulate background power on device; transfer one spectrum per tilt, not
// every complex FFT of every sampled patch. Frequency-wise sums use FP32.
__global__ void AccumulatePower(const float2* spectra, float* power, int elements, int count, float scale)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x)
    {
        float sum = 0;
        for (int p = 0; p < count; p++)
        {
            float2 v = spectra[(size_t)p * elements + i];
            sum += v.x*v.x + v.y*v.y;
        }
        power[i] += sum * scale;
    }
}
__global__ void Hybrid(float* w, int box, int particles, int tilts, const float* r,
                       const float* noise, float pixel, float diameter)
{
    size_t f = size_t(box) * (box / 2 + 1), total = f * particles * tilts;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total; i += gridDim.x * size_t(blockDim.x)) {
        if (!(w[i] > 0)) continue;
        int view = int(i / f), t = view % tilts, p = view / tilts;
        int x = int(i % f) % (box / 2 + 1), y = int(i % f) / (box / 2 + 1);
        if (y > box / 2) y -= box;
        if (x == 0 && y == 0) { w[i] = 0; continue; }
        const float* a = r + view * 9; // column-major image-to-specimen rotation
        float kx = (a[0]*x + a[3]*y)/(box*pixel);
        float ky = (a[1]*x + a[4]*y)/(box*pixel);
        float kz = (a[2]*x + a[5]*y)/(box*pixel);
        float c = 0;
        for (int u = 0; u < tilts; ++u) {
            const float* b = r + (p*tilts+u)*9;
            // Missing views have an all-zero rotation; never count them as evidence.
            if (b[6]*b[6]+b[7]*b[7]+b[8]*b[8] < .5f) continue;
            c += fmaxf(0, 1-diameter*fabsf(kx*b[6]+ky*b[7]+kz*b[8]));
        }
        float P = 2 / w[i], N = noise[t];
        w[i] = 2 / fmaxf(1e-30f, N + fmaxf(1,c)*fmaxf(0,P-N));
    }
}
__global__ void Window(float* a, int3 d, float scale) {
    size_t n = size_t(d.x)*d.y*d.z;
    for(size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;i<n;i+=gridDim.x*size_t(blockDim.x)) {
        int x=i%d.x,y=(i/d.x)%d.y,z=i/(size_t(d.x)*d.y);
        x=min(x,d.x-x); y=min(y,d.y-y); z=min(z,d.z-z);
        a[i] *= expf(-scale*(float(x)*x+float(y)*y+float(z)*z));
    }
}
__device__ float At(const float* a,int3 d,int x,int y,int z) {
    if(x<0) {x=-x;y=-y;z=-z;}
    x=min(x,d.x/2);y=(y%d.y+d.y)%d.y;z=(z%d.z+d.z)%d.z;
    return a[(size_t(z)*d.y+y)*(d.x/2+1)+x];
}
__global__ void Resample(const float* a,int3 d,float* o,int n) {
    size_t count=size_t(n)*(n/2+1)*n;
    for(size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;i<count;i+=gridDim.x*size_t(blockDim.x)) {
        int x=i%(n/2+1),y=(i/(n/2+1))%n,z=i/(size_t(n)*(n/2+1));
        if(y>n/2)y-=n;if(z>n/2)z-=n;
        float fx=float(x)*d.x/n,fy=float(y)*d.y/n,fz=float(z)*d.z/n;
        int ix=floorf(fx),iy=floorf(fy),iz=floorf(fz);fx-=ix;fy-=iy;fz-=iz;
        float v=0;
        for(int k=0;k<2;++k)for(int j=0;j<2;++j)for(int h=0;h<2;++h)
            v+=At(a,d,ix+h,iy+j,iz+k)*(h?fx:1-fx)*(j?fy:1-fy)*(k?fz:1-fz);
        o[i]=v;
    }
}
}
extern "C" __declspec(dllexport) void MatchHybridWeights(float* w,int box,int particles,int tilts,
    const float* rotations,const float* noise,float pixel,float diameter) {
    float *r,*n;cudaMalloc(&r,size_t(particles)*tilts*9*sizeof(float));cudaMalloc(&n,tilts*sizeof(float));
    cudaMemcpy(r,rotations,size_t(particles)*tilts*9*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(n,noise,tilts*sizeof(float),cudaMemcpyHostToDevice);
    Hybrid<<<512,128>>>(w,box,particles,tilts,r,n,pixel,diameter);cudaFree(r);cudaFree(n);
}
extern "C" __declspec(dllexport) void MatchAutocorrelationWindow(float* a,int3 d,float pixel,float length) {
    Window<<<512,128>>>(a,d,.5f*pixel*pixel/(length*length));
}
extern "C" __declspec(dllexport) void MatchSpectrumResample(const float* a,int3 d,float* o,int n) {
    Resample<<<512,128>>>(a,d,o,n);
}
extern "C" __declspec(dllexport) void MatchAccumulatePower(const float2* spectra, float* power, int elements, int count, float scale)
{
    AccumulatePower<<<(elements+255)/256,256>>>(spectra,power,elements,count,scale);
}

extern "C" __declspec(dllexport) int MatchExtractCentered(const float* input,int2 dims,const int3* origins,int box,int count,float* output)
{
    if(count==0)return cudaSuccess;
    if(count<0 || box<1 || dims.x<1 || dims.y<1)return cudaErrorInvalidValue;
    int3* deviceOrigins=nullptr;
    cudaError_t status=cudaMalloc(&deviceOrigins,(size_t)count*sizeof(int3)+sizeof(int));
    int* invalid=reinterpret_cast<int*>(deviceOrigins ? deviceOrigins+count : nullptr);
    int hostInvalid=0;
    if(status==cudaSuccess)status=cudaMemcpy(deviceOrigins,origins,(size_t)count*sizeof(int3),cudaMemcpyHostToDevice);
    if(status==cudaSuccess)status=cudaMemset(invalid,0,sizeof(int));
    if(status==cudaSuccess){ExtractCentered<<<count,256>>>(input,dims,deviceOrigins,box,output,invalid);status=cudaGetLastError();}
    if(status==cudaSuccess)status=cudaMemcpy(&hostInvalid,invalid,sizeof(int),cudaMemcpyDeviceToHost);
    if(deviceOrigins){cudaError_t released=cudaFree(deviceOrigins);if(status==cudaSuccess)status=released;}
    if(status==cudaSuccess && hostInvalid)status=cudaErrorInvalidValue;
    return status;
}
