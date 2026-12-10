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
