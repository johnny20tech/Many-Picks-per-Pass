#include <cstdio>
#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/extrema.h>
using namespace std;
static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
#define BT 16
// X column-major [d*N+i]; C row [j*D+d]
__global__ void upd1(const float*X,const float*C,float*d,int N,int D){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;float s=0;for(int k=0;k<D;k++){float t=X[(size_t)k*N+i]-C[k];s=fmaf(t,t,s);}if(s<d[i])d[i]=s;}
template<int B>__global__ void updB(const float*X,const float*C,float*d,int N,int D){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;float s[B];for(int j=0;j<B;j++)s[j]=0;
 for(int k=0;k<D;k++){float x=X[(size_t)k*N+i];for(int j=0;j<B;j++){float t=x-C[k*B+j];s[j]=fmaf(t,t,s[j]);}}float m=d[i];for(int j=0;j<B;j++)if(s[j]<m)m=s[j];d[i]=m;}
__global__ void pairK(const float*P,float*M,int K,int D){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=K*K)return;int a=id/K,b=id%K;float s=0;for(int k=0;k<D;k++){float t=P[k*K+a]-P[k*K+b];s=fmaf(t,t,s);}M[id]=s;}
__global__ void gather(const float*X,const int*I,float*P,int N,int K,int D){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=K*D)return;P[id]=X[(size_t)(id/K)*N+I[id%K]];}
int main(int c,char**v){int N=atoi(v[1]),D=atoi(v[2]),M=atoi(v[3]);string kind=v[4];vector<float>X((size_t)N*D);mt19937 g(1);normal_distribution<float>n;uniform_real_distribution<float>u;vector<float>cen(100*D);for(auto&x:cen)x=n(g)*3;
 for(size_t i=0;i<(size_t)N;i++){int q=g()%100;for(int k=0;k<D;k++)X[(size_t)k*N+i]=kind=="uni"?u(g):cen[q*D+k]+n(g);}
 float*dX,*dd,*dC,*dP,*dM,*dk;int*dI;cudaMalloc(&dX,X.size()*4);cudaMemcpy(dX,X.data(),X.size()*4,cudaMemcpyHostToDevice);cudaMalloc(&dd,N*4);cudaMalloc(&dk,N*4);cudaMalloc(&dI,N*4);cudaMalloc(&dC,4096*D*4);int KM=1024;cudaMalloc(&dP,(size_t)KM*D*4);cudaMalloc(&dM,(size_t)KM*KM*4);
 vector<float>ones(N,INFINITY);auto reset=[&]{cudaMemcpy(dd,ones.data(),N*4,cudaMemcpyHostToDevice);cudaDeviceSynchronize();};
 int g1=(N+255)/256;thrust::device_ptr<float>td(dd),tk(dk);thrust::device_ptr<int>ti(dI);
 vector<int>S0;vector<double>tb;for(int rep=0;rep<5;rep++){reset();double t=now();vector<int>S{0};int cur=0;int z=0;
  while(1){cudaMemcpy(dI,&cur,4,cudaMemcpyHostToDevice);gather<<<(D+255)/256,256>>>(dX,dI,dC,N,1,D);upd1<<<g1,256>>>(dX,dC,dd,N,D);if((int)S.size()==M){cudaDeviceSynchronize();break;}cur=thrust::max_element(td,td+N)-td;S.push_back(cur);}
  tb.push_back(now()-t);S0=S;}sort(tb.begin(),tb.end());printf("N=%d D=%d M=%d %s | GPU base %.4fs [%.4f-%.4f]\n",N,D,M,v[4],tb[2],tb[0],tb[4]);
 for(int K:{128,256,512,1024}){vector<double>tt;int rounds;bool ok=true;for(int rep=0;rep<5;rep++){reset();double t=now();rounds=0;vector<int>S{0};vector<int>B{0};vector<float>val(K+1),mat((size_t)K*K);vector<int>idx(K+1);
  while(1){rounds++;int nb=B.size(),pad=(nb+BT-1)/BT*BT;if(nb==1){cudaMemcpy(dI,B.data(),4,cudaMemcpyHostToDevice);gather<<<(D+255)/256,256>>>(dX,dI,dC,N,1,D);upd1<<<g1,256>>>(dX,dC,dd,N,D);}else{vector<int>Bp=B;while((int)Bp.size()<pad)Bp.push_back(B.back());for(int o=0;o<pad;o+=BT){cudaMemcpy(dI,&Bp[o],BT*4,cudaMemcpyHostToDevice);gather<<<(BT*D+255)/256,256>>>(dX,dI,dC+(size_t)o*D,N,BT,D);updB<BT><<<g1,256>>>(dX,dC+(size_t)o*D,dd,N,D);}}
   if((int)S.size()==M){cudaDeviceSynchronize();break;}
   cudaMemcpy(dk,dd,N*4,cudaMemcpyDeviceToDevice);thrust::sequence(ti,ti+N);thrust::stable_sort_by_key(tk,tk+N,ti,thrust::greater<float>());
   cudaMemcpy(val.data(),dk,(K+1)*4,cudaMemcpyDeviceToHost);cudaMemcpy(idx.data(),dI,(K+1)*4,cudaMemcpyDeviceToHost);
   gather<<<(K*D+255)/256,256>>>(dX,dI,dP,N,K,D);pairK<<<(K*K+255)/256,256>>>(dP,dM,K,D);cudaMemcpy(mat.data(),dM,(size_t)K*K*4,cudaMemcpyDeviceToHost);
   float tv=val[K];int tx=idx[K];B.clear();while((int)S.size()<M){int b=0;for(int j=1;j<K;j++)if(val[j]>val[b]||(val[j]==val[b]&&idx[j]<idx[b]))b=j;if(!(val[b]>tv||(val[b]==tv&&idx[b]<tx)))break;S.push_back(idx[b]);B.push_back(idx[b]);for(int j=0;j<K;j++)val[j]=min(val[j],mat[(size_t)j*K+b]);}}
  tt.push_back(now()-t);ok&=S==S0;}sort(tt.begin(),tt.end());printf("  K=%4d rounds %d batch %.1f time %.4fs [%.4f-%.4f] speedup %.2fx %s\n",K,rounds,(double)M/rounds,tt[2],tt[0],tt[4],tb[2]/tt[2],ok?"IDENTICAL":"DIFF");}}
