/* Optional title directory for the additional Wikipedia shards. Build on little-endian Linux. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CAP (1u<<23)
#define CHUNK (4u<<20)
typedef struct {uint64_t key; uint32_t start; uint32_t size;} Entry;
static Entry *table;
static unsigned count;
static void add(unsigned char *s, size_t len, uint32_t pos, unsigned file) {
  if(len<8 || memcmp(s," = ",3)) return;
  unsigned char *end=memmem(s,len>600?600:len," = \n\n",5);
  if(!end)return;
  uint64_t key=14695981039346656037ULL;
  for(unsigned char *q=s+3;q<end;q++){
    unsigned c=*q;
    if(c>='A' && c<='Z')c+=32;
    key=(key^c)*1099511628211ULL;
  }
  if(!key)key=1;
  if(count>=CAP*9/10){fprintf(stderr,"Title index capacity reached\n");exit(1);}
  unsigned i=key&(CAP-1);
  while(table[i].key)i=(i+1)&(CAP-1);
  table[i]=(Entry){key,pos,(file<<28)|(len>100000?100000:(uint32_t)len)};
  count++;
}
int main(int argc,char **argv) {
  if(argc<3 || argc>18 || sizeof(Entry)!=16)return 1;
  size_t cap=CHUNK*2;
  unsigned char *buf=malloc(cap);
  table=calloc(CAP,sizeof(Entry));
  if(!buf||!table)return 1;
  for(int file=0;file<argc-2;file++){
    FILE *f=fopen(argv[file+2],"rb");
    if(!f){perror("shard");return 1;}
    size_t have=0,off=0;
    while(1){
      if(have+CHUNK>cap){cap*=2;if(cap>128u*1024*1024)return 1;buf=realloc(buf,cap);if(!buf)return 1;}
      size_t n=fread(buf+have,1,CHUNK,f);
      have+=n;
      unsigned char *start=buf,*p;
      while((p=memmem(start,buf+have-start,"\n = ",4))){
        p++;
        add(start,p-start,off+(start-buf),file);
        start=p;
      }
      if(!n){
        if(ferror(f)||off+have>UINT32_MAX)return 1;
        add(start,buf+have-start,off+(start-buf),file);
        break;
      }
      off+=start-buf;
      have-=start-buf;
      memmove(buf,start,have);
    }
    fclose(f);
    printf("shard %d, %u titles total, %.2fs CPU\n",file,count,(double)clock()/CLOCKS_PER_SEC);fflush(stdout);
  }
  if(!count)return 1;
  FILE *out=fopen(argv[1],"wbx");
  if(!out||fwrite(table,sizeof(Entry),CAP,out)!=CAP||fclose(out))return 1;
  return 0;
}
