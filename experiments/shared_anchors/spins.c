/* Heat-bath dynamics of a two-state (Ising) network with pinned nodes.
 * Gauge form: +1 means "equal to the stored pattern", -1 means "equal to its inverse".
 * A link that touches a pinned node is B times as strong, as in the lab's Glauber code.
 * One sweep: each free node is updated once, in a new random order. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
typedef struct { uint64_t s[4]; } rng_t;
static uint64_t sm(uint64_t *x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t nx(rng_t *r){uint64_t *s=r->s,v=rl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return v;}
static double un(rng_t *r){return (nx(r)>>11)*0x1.0p-53;}
/* init: start state of the free nodes, or NULL for a random start.
 * Edges (a,b,w). Output: mean of each spin, and the mean of a*b for each link, over the record sweeps. */
void run(int n,int m,const int *a,const int *b,const double *w,const uint8_t *pin,double B,double T,
         int burn,int record,uint64_t seed,const int *init,double *mean,double *link){
  rng_t r; for(int i=0;i<4;i++) r.s[i]=sm(&seed);
  int *st=calloc(n+1,sizeof(int)),*nb=malloc(2*m*sizeof(int)),*at=malloc(n*sizeof(int)),*fr=malloc(n*sizeof(int)),*s=malloc(n*sizeof(int)),nf=0;
  double *ww=malloc(2*m*sizeof(double));
  for(int e=0;e<m;e++){st[a[e]+1]++;st[b[e]+1]++;}
  for(int i=0;i<n;i++){st[i+1]+=st[i];at[i]=st[i];}
  for(int e=0;e<m;e++){nb[at[a[e]]]=b[e];ww[at[a[e]]++]=w[e]*(pin[b[e]]?B:1);nb[at[b[e]]]=a[e];ww[at[b[e]]++]=w[e]*(pin[a[e]]?B:1);}
  for(int i=0;i<n;i++){s[i]=pin[i]?1:init?init[i]:((nx(&r)>>63)?1:-1); if(!pin[i])fr[nf++]=i; mean[i]=0;}
  for(int e=0;e<m;e++)link[e]=0;
  for(int t=0;t<burn+record;t++){
    for(int k=nf-1;k>0;k--){int j=(int)(un(&r)*(k+1)),x=fr[k];fr[k]=fr[j];fr[j]=x;}
    for(int k=0;k<nf;k++){int i=fr[k];double h=0;for(int q=st[i];q<st[i+1];q++)h+=ww[q]*s[nb[q]];s[i]=un(&r)<1/(1+exp(-2*h/T))?1:-1;}
    if(t>=burn){for(int i=0;i<n;i++)mean[i]+=s[i];for(int e=0;e<m;e++)link[e]+=s[a[e]]*s[b[e]];}
  }
  for(int i=0;i<n;i++)mean[i]/=record; for(int e=0;e<m;e++)link[e]/=record;
  free(st);free(nb);free(at);free(fr);free(s);free(ww);
}
