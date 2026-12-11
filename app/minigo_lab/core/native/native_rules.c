/* One board traversal on the CPU. Input uses 0 white, 1 empty, 2 black. */
#include <stdint.h>
#include <string.h>
#define N 19
#define LEN (N*N)
typedef struct {
  uint16_t count[2][LEN];
  uint16_t order[2][LEN];
  uint16_t length[2];
} Result;
void minigo_atari(const uint8_t *b, int side, Result *r) {
  uint8_t seen[LEN]={0};
  uint16_t stack[LEN];
  memset(r,0,sizeof(*r));
  for (int seed=0;seed<LEN;seed++) {
    int color=b[seed];
    if (color==1 || seen[seed]) continue;
    int n=1,stones=0,lib=-1,multiple=0;
    seen[seed]=1;
    stack[0]=seed;
    while (n) {
      int p=stack[--n],near[4],m=0;
      stones++;
      if (p>=N) near[m++]=p-N;
      if (p<LEN-N) near[m++]=p+N;
      if (p%N) near[m++]=p-1;
      if (p%N<N-1) near[m++]=p+1;
      for(int j=0;j<m;j++) {
        int q=near[j],v=b[q];
        if(v==color&&!seen[q]) {seen[q]=1;stack[n++]=q;}
        else if(v==1&&!multiple) {
          if(lib<0) lib=q;
          else if(lib!=q) multiple=1;
        }
      }
    }
    if(lib>=0&&!multiple) {
      int row=color==(side+1);
      if(!r->count[row][lib])r->order[row][r->length[row]++]=lib;
      r->count[row][lib]+=stones;
    }
  }
}

/* Batch move simulation. Return signed stones for Python tuple keys. */
static inline int adjacent(int p, int a[4]) {
  int n=0;if(p>=N)a[n++]=p-N;if(p<LEN-N)a[n++]=p+N;
  if(p%N)a[n++]=p-1;if(p%N<N-1)a[n++]=p+1;return n;
}
static int capped_group(const uint8_t *b, int p, int limit, uint16_t *group, int *length) {
  uint8_t marked[LEN]={0};uint16_t stack[LEN];int n=1,libs=0,col=b[p],k=0;
  stack[0]=p;marked[p]=1;
  while(n){
    int q=stack[--n],near[4],m=adjacent(q,near);
    group[k++]=q;
    for(int i=0;i<m;i++){
      int j=near[i];if(marked[j])continue;
      if(b[j]==col){marked[j]=1;stack[n++]=j;}
      else if(b[j]==1){marked[j]=1;if(++libs==limit){*length=k;return libs;}}
    }
  }
  *length=k;return libs;
}
void minigo_moves(const uint8_t *board,int side,const uint16_t *points,int count,
                  int8_t *states,uint8_t *features) {
  for(int row=0;row<count;row++){
    int p=points[row],color=side+1,opp=2-color,near[4];
    uint8_t *f=features+row*3; f[0]=f[1]=f[2]=0;
    if(p>=LEN||board[p]!=1)continue;
    int m=adjacent(p,near),captured=0,friends=0,length;
    uint8_t moved[LEN];uint16_t stones[LEN];
    memcpy(moved,board,LEN);moved[p]=color;
    for(int j=0;j<m;j++){
      int q=near[j];friends+=board[q]==color;
      if(moved[q]==opp && !capped_group(moved,q,1,stones,&length)){
        captured+=length;
        for(int i=0;i<length;i++)moved[stones[i]]=1;
      }
    }
    int libs=capped_group(moved,p,6,stones,&length);
    if(!libs)continue;
    int8_t *out=states+row*LEN;
    for(int i=0;i<LEN;i++)out[i]=(int8_t)(moved[i]-1);
    f[0]=libs;f[1]=captured>6?6:captured;f[2]=friends;
  }
}


/* Fuse the five feature planes in a single traversal. A byte table is
   consumed as a contiguous torch.float32 NCHW tensor. */
void minigo_planes(const uint8_t *boards,const int8_t *flags,int n,float *out) {
  for(int row=0;row<n;row++){
    const uint8_t *board=boards+row*LEN;
    int side=flags[row*2], previous_pass=flags[row*2+1];
    float *dst=out+row*5*LEN;
    for(int p=0;p<LEN;p++){
      int v=board[p];dst[p]=v==1+side;dst[LEN+p]=v==1-side;
      dst[2*LEN+p]=v==1;dst[3*LEN+p]=previous_pass;dst[4*LEN+p]=side==1;
    }
  }
}
