// Continuous line measures. Input buffers and the CUDA stream belong to torch.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using Key = uint64_t;
constexpr int Side=16, Pixels=256, Batch=64, Channels=6;
struct Fiber { float ax,ay,bx,by,r,m,f[Channels]; };
struct Box { int x,y,w,h; };
__device__ Box box(Fiber e, int nx, int ny, float cutoff){
    float s=e.r*cutoff;
    int x=min(nx,max(0,__float2int_rd((fminf(e.ax,e.bx)-s)/Side)));
    int y=min(ny,max(0,__float2int_rd((fminf(e.ay,e.by)-s)/Side)));
    int u=min(nx,max(0,__float2int_ru((fmaxf(e.ax,e.bx)+s)/Side)));
    int v=min(ny,max(0,__float2int_ru((fmaxf(e.ay,e.by)+s)/Side)));
    return {x,y,max(0,u-x),max(0,v-y)};
}
__global__ void bin(const Fiber* data,const float* depth,int n,int nx,int ny,float cutoff,
                    int* counts,Key* keys,int* ids){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Box b=box(data[i],nx,ny,cutoff);
    if(!keys){counts[i]=b.w*b.h; return;}
    int start=counts[i]-b.w*b.h;
    for(int j=0;j<b.w*b.h;++j){
        unsigned tile=(b.y+j/b.w)*nx+b.x+j%b.w;
        keys[start+j]=(Key(tile)<<32)|__float_as_uint(depth[i]);
        ids[start+j]=i;
    }
}
__global__ void ranges(int n,const Key* keys,int2* span){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int tile=int(keys[i]>>32);
    if(!i || int(keys[i-1]>>32)!=tile) span[tile].x=i;
    if(i==n-1 || int(keys[i+1]>>32)!=tile) span[tile].y=i+1;
}
__device__ float fourth(float x){float a=x*x;return a*a;}
__device__ float primitive(float x){
    x=fminf(1.f,fmaxf(-1.f,x));
    float z=x*x;
    return x*(1+z*(-4.f/3+z*(1.2f+z*(-4.f/7+z/9))));
}
struct Slope {float ax,ay,bx,by,r;};
// In the edge frame, the pixel has signed coordinates d along and h across.
// Differentiate integral limits and the chord radius, then rotate the frame.
template<bool Beta,bool Back>
__device__ float line(Fiber e,float x,float y,Slope& g){
    float vx=e.bx-e.ax,vy=e.by-e.ay,r=e.r;
    float l2=vx*vx+vy*vy, inv=1.f/r;
    float qx=x-e.ax,qy=y-e.ay;
    if(l2<1.e-6f*r*r){
        qx-=vx*.5f; qy-=vy*.5f;
        float z=(qx*qx+qy*qy)*inv*inv,k=fmaxf(0.f,1-z);
        float val=Beta?fourth(k):__expf(-.5f*z);
        if(Back){
            float c=(Beta?8*k*k*k:val)*inv*inv;
            g={.5f*c*qx,.5f*c*qy,.5f*c*qx,.5f*c*qy,c*z*r};
        }
        return val;
    }
    float il=rsqrtf(l2),len=l2*il,ex=vx*il,ey=vy*il;
    float d=qx*ex+qy*ey,h=qy*ex-qx*ey,tail=len-d;
    float val,dd,dh,dl;
    if(Beta){
        float k=1-h*h*inv*inv;
        if(k<=1.e-8f) return 0;
        float s=r*sqrtf(k);
        if(d<=-s || tail<=-s) return 0;
        float a=d/s,b=tail/s,base=il*fourth(k);
        val=base*s*(primitive(a)+primitive(b));
        if(Back){
            float u=base*fourth(fmaxf(0.f,1-a*a)),v=base*fourth(fmaxf(0.f,1-b*b));
            dd=u-v; dl=v-val*il;
            dh=(u*d+v*tail-9*val)*h/(r*r*k);
        }
    }else{
        float k=il*__expf(-.5f*h*h*inv*inv);
        val=k*1.2533141373f*r*(erff(d*inv*.7071067812f)+erff(tail*inv*.7071067812f));
        if(Back){
            float v=k*__expf(-.5f*tail*tail*inv*inv);
            dd=k*__expf(-.5f*d*d*inv*inv)-v; dl=v-val*il;dh=-h*val*inv*inv;
        }
    }
    if(Back){
        float omega=(dd*h-dh*d)*il;
        float bx=ex*dl-ey*omega,by=ey*dl+ex*omega;
        g={-ex*dd+ey*dh-bx,-ey*dd-ex*dh-by,bx,by,-(d*dd+h*dh+len*dl)*inv};
    }
    return fmaxf(0.f,val);
}
// Save the transmission and nonconstant feature prefixes at each bucket.
// Reverse blocks replay one bucket independently, with no per-hit tape.
template<bool Beta,bool Back>
__global__ void shade(int w,int h,int nx,const Fiber* data,const float* depth,const float* wall,
        const int* ids,const int2* span,int2* tasks,float* saved,float* image,const float* grad,Fiber* dest){
    int lane=threadIdx.x, bucket=blockIdx.x;
    int tile=Back?tasks[bucket].x:bucket;
    if(tile<0) return;
    int2 s=span[tile];
    if(s.y<=s.x) return;
    int x=(tile%nx)*Side+lane%Side, y=(tile/nx)*Side+lane/Side;
    int pixel=y*w+x;
    bool live=x<w&&y<h;
    float limit=live && wall?wall[pixel]:CUDART_INF_F;
    float px=x+.5f,py=y+.5f;
    float sum[Channels]={},di[Channels]={};
    float tr=1,remaining=0;
    int start=Back?tasks[bucket].y:s.x;
    int stop=Back?min(start+Batch,s.y):s.y;
    if(Back && live){
        const float* pref=saved+(size_t(bucket)*Pixels+lane)*Channels;
        tr=pref[0];
        #pragma unroll
        for(int c=0;c<Channels;c++){
            di[c]=grad[pixel*Channels+c];
            remaining+=di[c]*(image[pixel*Channels+c]-(c?pref[c]:1-tr));
        }
    }
    __shared__ Fiber pack[Batch];
    __shared__ int original[Batch];
    __shared__ float z[Batch];
    for(int offset=start;offset<stop;offset+=Batch){
        if(!__syncthreads_or(live&&tr>1.e-6f)) break;
        int count=min(Batch,stop-offset);
        if(!Back && saved){
            int slot=s.x/Batch+tile+(offset-start)/Batch;
            if(!lane) tasks[slot]=make_int2(tile,offset);
            float* pref=saved+(size_t(slot)*Pixels+lane)*Channels;
            pref[0]=tr;
            #pragma unroll
            for(int c=1;c<Channels;c++) pref[c]=sum[c];
        }
        if(lane<count){
            int k=ids[offset+lane];
            pack[lane]=data[k];original[lane]=k;z[lane]=depth[k];
        }
        __syncthreads();
        if(!live) continue;
        for(int j=0;j<count && tr>1.e-6f;j++){
            if(z[j]>limit) continue;
            const Fiber& f=pack[j];
            float extent=f.r*(Beta?1.f:6.f);
            if(px<fminf(f.ax,f.bx)-extent-.5f || px>fmaxf(f.ax,f.bx)+extent+.5f ||
               py<fminf(f.ay,f.by)-extent-.5f || py>fmaxf(f.ay,f.by)+extent+.5f) continue;
            Slope g;
            float v=line<Beta,Back>(f,px,py,g);
            if(v<=0) continue;
            float weight=tr*(-expm1f(-v*f.m));
            if(Back){
                float dot=0;
                Fiber* out=dest+original[j];
                #pragma unroll
                for(int c=0;c<Channels;c++){
                    dot+=di[c]*f.f[c];
                    atomicAdd(out->f+c,di[c]*weight);
                }
                float dt=tr*dot-remaining;
                remaining-=weight*dot;
                atomicAdd(&out->m,v*dt);
                float gain=f.m*dt;
                atomicAdd(&out->ax,gain*g.ax);atomicAdd(&out->ay,gain*g.ay);
                atomicAdd(&out->bx,gain*g.bx);atomicAdd(&out->by,gain*g.by);
                atomicAdd(&out->r,gain*g.r);
            }else{
                #pragma unroll
                for(int c=1;c<Channels;c++) sum[c]+=weight*f.f[c];
            }
            tr-=weight;
        }
    }
    if(!Back && live){
        sum[0]=1-tr;
        #pragma unroll
        for(int c=0;c<Channels;c++) image[pixel*Channels+c]=sum[c];
    }
}
API int count_bins(cudaStream_t stream,int n,int nx,int ny,int beta,Fiber* data,int* count){
    bin<<<(n+255)/256,256,0,stream>>>(data,nullptr,n,nx,ny,beta?1.f:6.f,count,nullptr,nullptr);
    return cudaGetLastError();
}
API int sort_bins(cudaStream_t stream,int n,int m,int nx,int ny,int beta,Fiber* data,float* z,
     int* count,Key* keys,Key* sorted,int* indices,int* ids,int2* span,void* tmp,size_t* bytes){
    if(tmp) bin<<<(n+255)/256,256,0,stream>>>(data,z,n,nx,ny,beta?1.f:6.f,count,keys,indices);
    int rc=cub::DeviceRadixSort::SortPairs(tmp,*bytes,keys,sorted,indices,ids,m,0,64,stream);
    if(rc || !tmp) return rc;
    ranges<<<(m+255)/256,256,0,stream>>>(m,sorted,span);
    return cudaGetLastError();
}
API int paint(cudaStream_t stream,int w,int h,int nb,int beta,Fiber* data,float* z,float* wall,
    int* ids,int2* span,int2* tasks,float* saved,float* image,float* grad,Fiber* dest){
    int nx=(w+15)/16,ny=(h+15)/16;
    int blocks=grad?nb:nx*ny;
    #define CALL(B,D) shade<B,D><<<blocks,Pixels,0,stream>>>(w,h,nx,data,z,wall,ids,span,tasks,saved,image,grad,dest)
    if(grad){if(beta){CALL(true,true);}else{CALL(false,true);}}
    else{if(beta){CALL(true,false);}else{CALL(false,false);}}
    return cudaGetLastError();
}
