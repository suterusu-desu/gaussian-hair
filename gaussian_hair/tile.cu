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
// Side outputs are optional. Forward: expected depth, its variance and the final
// transmittance of every pixel. Reverse: for every segment, an error image summed
// under its blending weight, and the largest of these weights.
template<bool Beta,bool Back>
__global__ void shade(int w,int h,int nx,const Fiber* data,const float* depth,const float* wall,
        const int* ids,const int2* span,int2* tasks,float* saved,float* image,const float* grad,Fiber* dest,
        float* moments,const float* error,float* score){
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
    // Depths count from the first hit, or the variance would drown in rounding.
    float origin=0,first=0,second=0;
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
                if(score){
                    float* own=score+2*original[j];
                    if(error) atomicAdd(own,weight*error[pixel]);
                    // Positive floats keep their order as integers.
                    atomicMax(reinterpret_cast<int*>(own+1),__float_as_int(weight));
                }
            }else{
                if(moments){
                    if(tr==1.f) origin=z[j];
                    float dz=z[j]-origin;
                    first+=weight*dz; second+=weight*dz*dz;
                }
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
        if(moments && tr<1.f){
            float mean=first/(1-tr);
            moments[3*pixel]=origin+mean;
            moments[3*pixel+1]=fmaxf(0.f,second/(1-tr)-mean*mean);
            moments[3*pixel+2]=tr;
        }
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
    int* ids,int2* span,int2* tasks,float* saved,float* image,float* grad,Fiber* dest,
    float* moments,float* error,float* score){
    int nx=(w+15)/16,ny=(h+15)/16;
    int blocks=grad?nb:nx*ny;
    #define CALL(B,D) shade<B,D><<<blocks,Pixels,0,stream>>>(w,h,nx,data,z,wall,ids,span,tasks,saved,image,grad,dest,moments,error,score)
    if(grad){if(beta){CALL(true,true);}else{CALL(false,true);}}
    else{if(beta){CALL(true,false);}else{CALL(false,false);}}
    return cudaGetLastError();
}

// Evaluate the three cuticle cones once per segment and view. The same
// radiance is used by every tile touched by that segment, including its
// partial pixels. Gradients arrive after reducing all those fragments.
template<bool Back>
__global__ void cuticle(int n, const float* t, const float* v, const float* m,
    const float* sh, float* color, const float* grad, float* dm, float* dsh,
    float* dt, float* dv) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    t+=3*i; v+=3*i; m+=5*i;
    constexpr float eta=1.55f, f0=(eta-1)*(eta-1)/((eta+1)*(eta+1));
    const float raw=t[0]*v[0]+t[1]*v[1]+t[2]*v[2];
    const float s=fmaxf(-1.f,fminf(raw,1.f)), c=sqrtf(fmaxf(1e-6f,1.000001f-s*s));
    const float d=2.f*rsqrtf(1.f-s*s/(eta*eta));
    const float f=f0+(1-f0)*fourth(1-c)*(1-c), h=(1-f)*(1-f);
    const float direct=expf(-.49f*m[4]), through=expf(-.88f*m[4]);
    float a[3],rho[3],ext[3],sky[3],multi[3],b[3];
    float light[3][3],rgb[3]={},gm[5]={},gt[3]={},gb[3]={},gs=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        b[k]=(v[k]-s*t[k])/c;
        ext[k]=m[k];
        a[k]=expf(-d*ext[k]);
        rho[k]=f+h*a[k]*(1+f*a[k]);
        sky[k]=expf(fminf(7.f,fmaxf(-11.f,sh[k])));
        multi[k]=sky[k]*.46f*rho[k]*rho[k]/(1-.48f*rho[k]);
        rgb[k]=(1-direct)*multi[k];
        if(Back){
            dsh[27*i+k]=(sh[k]>=-11.f && sh[k]<=7.f)?grad[3*i+k]*rgb[k]:0.f;
            #pragma unroll
            for(int l=1;l<9;l++) dsh[27*i+3*l+k]=0;
        }
    }
    #pragma unroll
    for(int j=0;j<3;j++){
        const float angle=(j==0?-12.f:(j==1?6.f:24.f))*(CUDART_PI_F/180.f);
        const float az=j==1?-1.f:1.f, sn=sinf(angle), cs=cosf(angle);
        const float spread=j==0?1.f:(j==1?.38f:2.4f);
        const float r=expf(-(j==0?.09f:(j==1?.025f:.07f))-spread*m[3]*m[3]), r3=r*r*r;
        const float u=c*sn-s*cs, w=az*(c*cs+s*sn);
        const float x=u*t[0]+w*b[0],y=u*t[1]+w*b[1],z=u*t[2]+w*b[2];
        const float q[]={1.f,r*x,r*y,r*z,r3*x*y,r3*y*z,r3*z*x,r3*(x*x-y*y),r3*(3*z*z-1)};
        float g[9]={};
        #pragma unroll
        for(int k=0;k<3;k++){
            float first=0,second=0;
            #pragma unroll
            for(int l=1;l<4;l++) first+=sh[3*l+k]*q[l];
            #pragma unroll
            for(int l=4;l<9;l++) second+=sh[3*l+k]*q[l];
            const float logval=sh[k]+first+second;
            light[j][k]=expf(fminf(7.f,fmaxf(-11.f,logval)));
            const float energy=j==0?direct*f:(j==1?through*h*a[k]:direct*h*f*a[k]*a[k]);
            const float term=light[j][k]*energy;
            rgb[k]+=term;
            if(Back && logval>=-11.f && logval<=7.f){
                const float coeff=grad[3*i+k]*term;
                gm[3]-=coeff*2*spread*m[3]*(first+3*second);
                #pragma unroll
                for(int l=0;l<9;l++){
                    dsh[27*i+3*l+k]+=coeff*q[l];
                    g[l]+=coeff*sh[3*l+k];
                }
            }
        }
        if(Back){
            const float ray[]={r*g[1]+r3*(g[4]*y+g[6]*z+2*x*g[7]),
                              r*g[2]+r3*(g[4]*x+g[5]*z-2*y*g[7]),
                              r*g[3]+r3*(g[5]*y+g[6]*x+6*z*g[8])};
            #pragma unroll
            for(int k=0;k<3;k++){
                gt[k]+=ray[k]*u;
                gb[k]+=ray[k]*w;
                gs+=ray[k]*((-s/c*sn-cs)*t[k]+az*(sn-s/c*cs)*b[k]);
            }
        }
    }
    #pragma unroll
    for(int k=0;k<3;k++){
        if(!Back){color[3*i+k]=rgb[k];continue;}
        const float fwd=grad[3*i+k], A=a[k], rr=rho[k], den=1-.48f*rr;
        const float gr=sky[k]*(1-direct)*.46f*(2*rr-.48f*rr*rr)/(den*den);
        const float R=direct*light[0][k], TT=through*light[1][k], TRT=direct*light[2][k];
        const float ga=h*(TT+2*TRT*f*A+gr*(1+2*f*A));
        const float gf=R-2*(1-f)*A*(TT+TRT*f*A)+TRT*h*A*A+gr*(1-2*(1-f)*A*(1+f*A)+h*A*A);
        gm[k]=-fwd*ga*d*A;
        gm[4]+=fwd*(.49f*(direct*multi[k]-R*f-TRT*h*f*A*A)-.88f*TT*h*A);
        gs+=fwd*(gf*5*(1-f0)*fourth(1-c)*s/c-ga*A*ext[k]*d*s/(eta*eta-s*s));
        gs+=gb[k]*(-t[k]/c+b[k]*s/(c*c));
    }
    if(Back){
        if(raw>1 || raw< -1) gs=0;
        #pragma unroll
        for(int k=0;k<3;k++){
            dt[3*i+k]=gt[k]-s/c*gb[k]+gs*v[k];
            dv[3*i+k]=gb[k]/c+gs*t[k];
        }
        #pragma unroll
        for(int k=0;k<5;k++) dm[5*i+k]=gm[k];
    }
}
API int fiber_shader(cudaStream_t stream,int n,float* t,float* v,float* m,float* sh,
                     float* color,float* grad,float* dm,float* dsh,float* dt,float* dv){
    if(grad) cuticle<true><<<(n+127)/128,128,0,stream>>>(n,t,v,m,sh,color,grad,dm,dsh,dt,dv);
    else cuticle<false><<<(n+127)/128,128,0,stream>>>(n,t,v,m,sh,color,grad,dm,dsh,dt,dv);
    return cudaGetLastError();
}

// Optical depth of ellipsoids that carry the errors of another model. The sum does
// not depend on their order, so every ellipsoid visits its own pixels and nothing is
// sorted. In the camera frame x=(z-mz)d-e lies on the ray, with d.z=1 and e the offset
// of the mean at its own depth. The precision matrix G then gives the closest
// approach r2=e'Ge-(e'Gd)^2/k2 at depth mz+e'Gd/k2, with k2=d'Gd.
constexpr float Reach=11.0825270903f; // 2 ln 255, where the falloff is 1/255.
__device__ float falloff(bool gauss,float r2,float& slope){
    if(gauss){
        float h=sqrtf(fmaxf(0.f,Reach-r2));
        float val=2.5066282746f*expf(-.5f*r2)*erff(h*.7071067812f);
        slope=-.5f*val-(1.f/255)/fmaxf(h,1e-3f);
        return val;
    }
    float h=sqrtf(fmaxf(0.f,7.f-r2));
    slope=-2.f/7*h;
    return 4.f/21*h*h*h;
}
template<bool Back>
__global__ void cast(int n,int w,int h,int gauss,float beta,const float* inv,const float* blob,
        const int4* boxes,const float* moments,const float* wall,float* image,const float* grad,
        const float* error,float* dest,float* share){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float* p=blob+10*i;
    const float mx=p[0],my=p[1],mz=p[2],g0=p[3],g1=p[4],g2=p[5],g3=p[6],g4=p[7],g5=p[8],rho=p[9];
    const float cutoff=gauss?Reach:7.f;
    int4 b=boxes[i];
    float out[10]={},known=0;
    for(int y=max(0,b.y);y<min(h,b.w);++y) for(int x=max(0,b.x);x<min(w,b.z);++x){
        int pixel=y*w+x;
        float u=x+.5f,v=y+.5f;
        float dx=inv[0]*u+inv[1]*v+inv[2],dy=inv[3]*u+inv[4]*v+inv[5];
        float ex=mx-mz*dx,ey=my-mz*dy;
        float hx=g0*dx+g1*dy+g2,hy=g1*dx+g3*dy+g4,hz=g2*dx+g4*dy+g5;
        float fx=g0*ex+g1*ey,fy=g1*ex+g3*ey,fz=g2*ex+g4*ey;
        float k2=dx*hx+dy*hy+hz,ik=1.f/k2,a=ex*hx+ey*hy,q=ex*fx+ey*fy;
        float r2=q-a*a*ik;
        if(!(r2<cutoff)) continue;
        float z=mz+a*ik;
        if(wall && z>wall[pixel]) continue;
        float slope,val=falloff(gauss,r2,slope);
        float size=rho*sqrtf((dx*dx+dy*dy+1)*ik);
        float weight=1,dz=0,dk=0;
        if(moments){
            float E=moments[3*pixel],T=moments[3*pixel+2];
            float band=moments[3*pixel+1]+beta*beta*E*E;
            if(T<1.f){
                float D=ik+band,off=z-E;
                float held=(1-T)*sqrtf(band/D)*expf(-.5f*off*off/D);
                weight=held+T;
                dz=-held*off/D;
                dk=held*.5f*(1-off*off/D)/D*ik*ik;
            }
        }
        float s=size*val*weight;
        if(!Back){atomicAdd(image+pixel,s); continue;}
        float back=grad[pixel];
        if(error) known+=s*fminf(1.f,error[pixel]/fmaxf(image[pixel],1e-6f));
        float A=back*size*weight*slope,B=back*size*val*dz;
        float C=back*(size*val*dk-.5f*s*ik);
        float ca=ik*(B-2*a*A),ck=C+a*ik*ik*(A*a-B);
        float ge0=2*A*fx+ca*hx,ge1=2*A*fy+ca*hy;
        out[0]+=ge0; out[1]+=ge1;
        out[2]+=B-ge0*dx-ge1*dy;
        out[3]+=A*ex*ex+ca*dx*ex+ck*dx*dx;
        out[4]+=2*A*ex*ey+ca*(dx*ey+dy*ex)+2*ck*dx*dy;
        out[5]+=ca*ex+2*ck*dx;
        out[6]+=A*ey*ey+ca*dy*ey+ck*dy*dy;
        out[7]+=ca*ey+2*ck*dy;
        out[8]+=ck;
        out[9]+=back*size*val*weight/rho;
    }
    if(Back){
        for(int c=0;c<10;c++) dest[10*i+c]=out[c];
        if(share) share[i]=known;
    }
}
API int cast_errors(cudaStream_t stream,int n,int w,int h,int gauss,float beta,float* inv,float* blob,
    int4* boxes,float* moments,float* wall,float* image,float* grad,float* error,float* dest,float* share){
    #define CAST(B) cast<B><<<(n+63)/64,64,0,stream>>>(n,w,h,gauss,beta,inv,blob,boxes,moments,wall,image,grad,error,dest,share)
    if(grad) CAST(true); else CAST(false);
    return cudaGetLastError();
}
