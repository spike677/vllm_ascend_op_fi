// Read-only symbol evidence. No arithmetic, memcpy, or tensor mutation here.
#include <hccl/hccl.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
static void* resolve_real() {
 void* symbol=dlsym(RTLD_NEXT,"HcclAllReduce");
 if(symbol)return symbol;
 // torch_npu loads HCCL locally. Reuse the observed mapping, never load a
 // different runtime or rely on a search path to pick an arbitrary library.
 void* loaded=dlopen("/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libhccl.so",RTLD_NOW|RTLD_NOLOAD);
 return loaded?dlsym(loaded,"HcclAllReduce"):nullptr;
}
extern "C" HcclResult HcclAllReduce(void *sendBuf,void *recvBuf,uint64_t count,HcclDataType dataType,HcclReduceOp op,HcclComm comm,aclrtStream stream) {
 using Fn=HcclResult(*)(void*,void*,uint64_t,HcclDataType,HcclReduceOp,HcclComm,aclrtStream);
 static Fn real=reinterpret_cast<Fn>(resolve_real());
 static std::atomic<unsigned long long> calls{0};auto order=++calls;
 if(!real){fprintf(stderr,"BLUE_HCCL_REAL_SYMBOL_UNRESOLVED\n");_exit(81);}
 if(getenv("BLUE_HCCL_ENTRY_AUDIT")) {
  const char* root=getenv("BLUE_HCCL_AUDIT_DIR");
  if(root) {
   char path[256],line[256];snprintf(path,sizeof(path),"%s/hccl-%ld.jsonl",root,(long)getpid());
   int n=snprintf(line,sizeof(line),"{\"pid\":%ld,\"order\":%llu,\"symbol\":\"HcclAllReduce\",\"phase\":\"entry\"}\n",(long)getpid(),order);
   int fd=open(path,O_CREAT|O_WRONLY|O_APPEND,0600);
   if(fd>=0){if(n>0 && n<(int)sizeof(line)){auto written=write(fd,line,n);(void)written;}close(fd);}
  }
 }
 auto result=real(sendBuf,recvBuf,count,dataType,op,comm,stream);
 if(order<=32 || order%128==0){
  char path[256],line[1024];const char* root=getenv("BLUE_HCCL_AUDIT_DIR");if(!root)return result;
  snprintf(path,sizeof(path),"%s/hccl-%ld.jsonl",root,(long)getpid());
  Dl_info info{};dladdr(reinterpret_cast<void*>(real),&info);
  int n=snprintf(line,sizeof(line),"{\"pid\":%ld,\"order\":%llu,\"symbol\":\"HcclAllReduce\",\"send\":\"%p\",\"recv\":\"%p\",\"count\":%llu,\"dtype\":%d,\"op\":%d,\"stream\":\"%p\",\"real_library\":\"%s\",\"returncode\":%d}\n",(long)getpid(),order,sendBuf,recvBuf,(unsigned long long)count,(int)dataType,(int)op,stream,info.dli_fname?info.dli_fname:"",(int)result);
  int fd=open(path,O_CREAT|O_WRONLY|O_APPEND,0600);if(fd>=0){if(n>0 && n<(int)sizeof(line)){auto written=write(fd,line,n);(void)written;}close(fd);}
 }
 return result;
}
