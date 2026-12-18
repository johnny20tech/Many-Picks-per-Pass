// Exact FPS on GPU: base, triangle-inequality pruning, candidate-pool batching, and both combined.
#include <cstdio>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
using namespace std;
static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
#define BT 16
#define SAFE 1.001f   // margin so float rounding can never prune a point that should be updated
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){printf("CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
int N,D,MM; float *dX,*dd,*dk,*dCM,*dcc,*dP,*dMat; int *da,*dI; unsigned long long *dcnt;
// center j stored column-major in CM[k*MM+j]
__global__ void addC(const float*X,const int*I,float*CM,int N,int MM,int m0,int nb,int D){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=nb*D)return;int b=id%nb,k=id/nb;CM[(size_t)k*MM+m0+b]=X[(size_t)k*N+I[b]];}
// base: one center c (index cj in CM)
__global__ void upd1(const float*X,const float*CM,float*d,int*a,int N,int D,int MM,int cj){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;float s=0;for(int k=0;k<D;k++){float t=X[(size_t)k*N+i]-CM[(size_t)k*MM+cj];s=fmaf(t,t,s);}if(s<d[i]){d[i]=s;a[i]=cj;}}
// cc[j*nbp+b] = |center j - center (m0+b)|^2 for j<m0
__global__ void ccMat(const float*CM,float*cc,int MM,int m0,int nb,int nbp,int D){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=m0*nb)return;int j=id%m0,b=id/m0;float s=0;for(int k=0;k<D;k++){float t=CM[(size_t)k*MM+j]-CM[(size_t)k*MM+m0+b];s=fmaf(t,t,s);}cc[(size_t)j*nbp+b]=s;}
// pruned single center
__global__ void updP(const float*X,const float*CM,const float*cc,float*d,int*a,int N,int D,int MM,int cj,unsigned long long*cnt){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;float di=d[i];
 if(cj>0 && cc[a[i]]>4.f*di*SAFE)return; if(cnt)atomicAdd(cnt,1ULL);
 float s=0;for(int k=0;k<D;k++){float t=X[(size_t)k*N+i]-CM[(size_t)k*MM+cj];s=fmaf(t,t,s);}if(s<di){d[i]=s;a[i]=cj;}}
// batched flush of nb centers m0..m0+nb-1 (padded to multiple of BT by repeating the last); optional pruning
template<bool PR> __global__ void updB(const float*X,const float*CM,const float*cc,float*d,int*a,int N,int D,int MM,int m0,int nb,int nbp,unsigned long long*cnt){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;float d0=d[i],m=d0;int a0=a[i],am=a0;
 for(int o=0;o<nbp;o+=BT){
  if(PR&&m0>0){bool any=false;for(int j=0;j<BT;j++){int b=min(o+j,nb-1);if(!(cc[(size_t)a0*nbp+b]>4.f*d0*SAFE)){any=true;break;}}if(!any)continue;}
  if(cnt)atomicAdd(cnt,1ULL);
  float s[BT];for(int j=0;j<BT;j++)s[j]=0;
  for(int k=0;k<D;k++){float x=X[(size_t)k*N+i];const float*c=CM+(size_t)k*MM+m0+o;
#pragma unroll
   for(int j=0;j<BT;j++){int b=min(o+j,nb-1)-o;float t=x-c[b];s[j]=fmaf(t,t,s[j]);}}
  for(int j=0;j<BT;j++)if(o+j<nb&&s[j]<m){m=s[j];am=m0+o+j;}}
 d[i]=m;a[i]=am;}
__global__ void gather(const float*X,const int*I,float*P,int N,int K,int D){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=K*D)return;P[id]=X[(size_t)(id/K)*N+I[id%K]];}
__global__ void pairK(const float*P,float*M,int K,int D){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=K*K)return;int a=id/K,b=id%K;float s=0;for(int k=0;k<D;k++){float t=P[k*K+a]-P[k*K+b];s=fmaf(t,t,s);}M[id]=s;}
static int G(long n){return (int)((n+255)/256);}
void reset(){vector<float> inf(N,INFINITY);CK(cudaMemcpy(dd,inf.data(),(size_t)N*4,cudaMemcpyHostToDevice));CK(cudaMemset(da,0,(size_t)N*4));CK(cudaDeviceSynchronize());}
long long CNT;
vector<int> runBase(int M,bool prune,bool stats){reset();thrust::device_ptr<float>td(dd);vector<int>S{0};unsigned long long*cnt=stats?dcnt:nullptr;if(stats)cudaMemset(dcnt,0,8);
 for(int m=0;;m++){int c=S[m];CK(cudaMemcpy(dI,&c,4,cudaMemcpyHostToDevice));addC<<<G(D),256>>>(dX,dI,dCM,N,MM,m,1,D);
  if(prune){if(m>0)ccMat<<<G(m),256>>>(dCM,dcc,MM,m,1,1,D);updP<<<G(N),256>>>(dX,dCM,dcc,dd,da,N,D,MM,m,cnt);}else upd1<<<G(N),256>>>(dX,dCM,dd,da,N,D,MM,m);
  if((int)S.size()==M)break;S.push_back((int)(thrust::max_element(td,td+N)-td));}
 CK(cudaDeviceSynchronize());if(stats){unsigned long long h;cudaMemcpy(&h,dcnt,8,cudaMemcpyDeviceToHost);CNT=h;}return S;}
int ROUNDS;
vector<int> runPool(int M,int K,bool prune,bool stats){reset();thrust::device_ptr<float>tk(dk);thrust::device_ptr<int>ti(dI);vector<int>S{0},B{0};int m0=0;ROUNDS=0;
 vector<float>val(K+1),mat((size_t)K*K);vector<int>idx(K+1);unsigned long long*cnt=stats?dcnt:nullptr;if(stats)cudaMemset(dcnt,0,8);
 while(1){ROUNDS++;int nb=B.size(),nbp=(nb+BT-1)/BT*BT;CK(cudaMemcpy(dI,B.data(),nb*4,cudaMemcpyHostToDevice));addC<<<G((long)nb*D),256>>>(dX,dI,dCM,N,MM,m0,nb,D);
  if(prune){if(m0>0)ccMat<<<G((long)m0*nb),256>>>(dCM,dcc,MM,m0,nb,nbp,D);updB<true><<<G(N),256>>>(dX,dCM,dcc,dd,da,N,D,MM,m0,nb,nbp,cnt);}
  else updB<false><<<G(N),256>>>(dX,dCM,dcc,dd,da,N,D,MM,m0,nb,nbp,cnt);
  m0+=nb;if((int)S.size()==M)break;
  CK(cudaMemcpy(dk,dd,(size_t)N*4,cudaMemcpyDeviceToDevice));thrust::sequence(ti,ti+N);thrust::stable_sort_by_key(tk,tk+N,ti,thrust::greater<float>());
  CK(cudaMemcpy(val.data(),dk,(K+1)*4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(idx.data(),dI,(K+1)*4,cudaMemcpyDeviceToHost));
  gather<<<G((long)K*D),256>>>(dX,dI,dP,N,K,D);pairK<<<G((long)K*K),256>>>(dP,dMat,K,D);CK(cudaMemcpy(mat.data(),dMat,(size_t)K*K*4,cudaMemcpyDeviceToHost));
  float tv=val[K];int tx=idx[K];B.clear();
  while((int)S.size()<M){int b=0;for(int j=1;j<K;j++)if(val[j]>val[b]||(val[j]==val[b]&&idx[j]<idx[b]))b=j;if(!(val[b]>tv||(val[b]==tv&&idx[b]<tx)))break;
   S.push_back(idx[b]);B.push_back(idx[b]);for(int j=0;j<K;j++)val[j]=min(val[j],mat[(size_t)j*K+b]);}}
 CK(cudaDeviceSynchronize());if(stats){unsigned long long h;cudaMemcpy(&h,dcnt,8,cudaMemcpyDeviceToHost);CNT=h;}return S;}
template<class F> double timeit(int reps,F f,vector<int>&out){vector<double>t;for(int r=0;r<reps;r++){double a=now();out=f();t.push_back(now()-a);}sort(t.begin(),t.end());return t[t.size()/2];}
int main(int c,char**v){FILE*f=fopen(v[1],"rb");int hd[2];fread(hd,4,2,f);N=hd[0];D=hd[1];int M=atoi(v[2]);int reps=c>3?atoi(v[3]):3;MM=M;
 vector<float>X((size_t)N*D);fread(X.data(),4,X.size(),f);fclose(f);
 CK(cudaMalloc(&dX,X.size()*4));CK(cudaMemcpy(dX,X.data(),X.size()*4,cudaMemcpyHostToDevice));vector<float>().swap(X);
 int KM=1024;CK(cudaMalloc(&dd,(size_t)N*4));CK(cudaMalloc(&dk,(size_t)N*4));CK(cudaMalloc(&da,(size_t)N*4));CK(cudaMalloc(&dI,(size_t)N*4));CK(cudaMalloc(&dcnt,8));
 CK(cudaMalloc(&dCM,(size_t)MM*D*4));CK(cudaMalloc(&dcc,(size_t)MM*(M+BT)*4));CK(cudaMalloc(&dP,(size_t)KM*D*4));CK(cudaMalloc(&dMat,(size_t)KM*KM*4));
 runBase(64,false,false); // warm-up / JIT
 vector<int>S0,S;double tb=timeit(reps,[&]{return runBase(M,false,false);},S0);
 printf("%s N=%d D=%d M=%d | base %.3fs (%.0f GB/s)\n",v[1],N,D,M,tb,(double)N*D*4*M/tb/1e9);
 double tp=timeit(reps,[&]{return runBase(M,true,false);},S);runBase(M,true,true);
 printf("  prune        %.3fs %5.2fx  evals %.1f%% %s\n",tp,tb/tp,100.0*CNT/((double)N*M),S==S0?"IDENTICAL":"DIFF");
 for(int K:{256,1024}){double t=timeit(reps,[&]{return runPool(M,K,false,false);},S);int r=ROUNDS;
  printf("  pool K=%-5d %.3fs %5.2fx  rounds %d %s\n",K,t,tb/t,r,S==S0?"IDENTICAL":"DIFF");
  double t2=timeit(reps,[&]{return runPool(M,K,true,false);},S);runPool(M,K,true,true);
  printf("  pool+prune K=%-5d %.3fs %5.2fx  tile-evals %.1f%% %s\n",K,t2,tb/t2,100.0*CNT/((double)N*(M+BT*r)/BT),S==S0?"IDENTICAL":"DIFF");}
}
