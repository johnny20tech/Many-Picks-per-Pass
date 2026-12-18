#include <bits/stdc++.h>
#include <omp.h>
using namespace std; typedef vector<float> V;
static double now(){return omp_get_wtime();}
int D;size_t N;V X; // row major
static inline float d2(const float*a,const float*b,int D){float s=0;
#pragma omp simd reduction(+:s)
 for(int i=0;i<D;i++){float t=a[i]-b[i];s+=t*t;}return s;}
// order: larger distance first, tie -> smaller index
vector<int> base(int M,double&t){vector<float> d(N,INFINITY);vector<int> S{0};t=now();int cur=0;
 while(1){float bv=-1;int bi=-1;
 #pragma omp parallel
 {float lv=-1;int li=-1;
 #pragma omp for schedule(static) nowait
 for(size_t i=0;i<N;i++){float x=d2(&X[i*D],&X[(size_t)cur*D],D);if(x<d[i])d[i]=x;if(d[i]>lv){lv=d[i];li=i;}}
 #pragma omp critical
 if(lv>bv||(lv==bv&&li<bi)){bv=lv;bi=li;}}
 if((int)S.size()==M)break; S.push_back(bi);cur=bi;}
 t=now()-t;return S;}
vector<int> pool(int M,int K,double&t,int&rounds){vector<float> d(N,INFINITY);vector<int> S{0};vector<int> B{0};t=now();rounds=0;
 int T=omp_get_max_threads();vector<vector<pair<float,int>>> H(T);
 auto better=[](const pair<float,int>&a,const pair<float,int>&b){return a.first!=b.first?a.first>b.first:a.second<b.second;};
 while(1){rounds++;
 V C(B.size()*D);for(size_t j=0;j<B.size();j++)copy(&X[(size_t)B[j]*D],&X[(size_t)B[j]*D]+D,&C[j*D]);
 #pragma omp parallel
 {auto&h=H[omp_get_thread_num()];h.clear();
 #pragma omp for schedule(static) nowait
 for(size_t i=0;i<N;i++){float m=d[i];for(size_t j=0;j<B.size();j++){float x=d2(&X[i*D],&C[j*D],D);if(x<m)m=x;}d[i]=m;
  pair<float,int> p{m,(int)i}; if((int)h.size()<K+1){h.push_back(p);push_heap(h.begin(),h.end(),better);}else if(better(p,h.front())){pop_heap(h.begin(),h.end(),better);h.back()=p;push_heap(h.begin(),h.end(),better);}}}
 if((int)S.size()==M)break;
 vector<pair<float,int>> a;for(auto&h:H)a.insert(a.end(),h.begin(),h.end());
 sort(a.begin(),a.end(),better);pair<float,int> tau{-1,INT_MAX};if((int)a.size()>K){tau=a[K];a.resize(K);}
 B.clear();V P(a.size()*D);for(size_t j=0;j<a.size();j++)copy(&X[(size_t)a[j].second*D],&X[(size_t)a[j].second*D]+D,&P[j*D]);
 while((int)S.size()<M){int b=0;for(size_t j=1;j<a.size();j++)if(better(a[j],a[b]))b=j; if(!better(a[b],tau))break;
  S.push_back(a[b].second);B.push_back(a[b].second);
  for(size_t j=0;j<a.size();j++){float x=d2(&P[j*D],&P[(size_t)b*D],D);if(x<a[j].first)a[j].first=x;}}
 }t=now()-t;return S;}
int main(int c,char**v){N=atol(v[1]);D=atoi(v[2]);int M=atoi(v[3]);string kind=v[4];X.resize(N*D);mt19937 g(1);normal_distribution<float> n;uniform_real_distribution<float> u;
 int nc=100;V cen(nc*D);for(auto&x:cen)x=n(g)*3; 
 for(size_t i=0;i<N;i++){if(kind=="uni")for(int k=0;k<D;k++)X[i*D+k]=u(g);else if(kind=="clu"){int q=g()%nc;for(int k=0;k<D;k++)X[i*D+k]=cen[q*D+k]+n(g);}else{ // sphere surface
   float s=0;for(int k=0;k<D;k++){float z=n(g);X[i*D+k]=z;s+=z*z;}s=sqrt(s);for(int k=0;k<D;k++)X[i*D+k]/=s;}}
 double t;auto S=base(M,t);printf("N=%zu D=%d M=%d %s T=%d base %.3fs\n",N,D,M,v[4],omp_get_max_threads(),t);
 for(int K:{64,256,1024,4096}){double t2;int r;auto Q=pool(M,K,t2,r);printf("  K=%d rounds %d avg batch %.1f time %.3fs speedup-vs-parallel-base %.2fx %s\n",K,r,(double)M/r,t2,t/t2,Q==S?"IDENTICAL":"DIFF");}}
