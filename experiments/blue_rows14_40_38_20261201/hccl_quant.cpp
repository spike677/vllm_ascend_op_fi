// BLUE row38 B: own implementation; no yellow implementation is imported.
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

static float from_bf16(uint16_t x) { uint32_t u=uint32_t(x)<<16;float y;std::memcpy(&y,&u,4);return y; }
static uint16_t to_bf16(float x) { uint32_t u;std::memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return uint16_t(u>>16); }
extern "C" int blue_quant_bf16(uint16_t* data,uint64_t count,uint64_t* changed,float* scale) {
 if(!data || !count || count>32*1024*1024 || !changed || !scale)return 1;
 float maximum=0;
 for(uint64_t i=0;i<count;++i) {float x=from_bf16(data[i]);if(!std::isfinite(x))return 2;maximum=std::max(maximum,std::fabs(x));}
 *changed=0;*scale=maximum/127.0f;
 if(maximum==0)return 0;
 if(*scale==0 || !std::isfinite(*scale))return 3;
 int prior=std::fegetround();if(std::fesetround(FE_TONEAREST)!=0)return 4;
 for(uint64_t i=0;i<count;++i) {
  float q=std::nearbyint(from_bf16(data[i])/(*scale));q=std::max(-128.0f,std::min(127.0f,q));
  uint16_t y=to_bf16(q*(*scale));*changed+=y!=data[i];data[i]=y;
 }
 std::fesetround(prior);return 0;
}

#ifndef BLUE_QUANT_TEST_ONLY
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
// A trusted site arms one exact, strongly held private operand. No broad
// process-wide switch can accidentally modify control RPCs or another tensor.
static std::mutex gate;
static std::atomic<int> state{0}; // 0 off, 1 armed, 2 in flight, 3 completed
static void* expected_ptr=nullptr;
static uint64_t expected_count=0,changed_count=0;
static float scale_value=0;
static std::vector<uint16_t> quantized;
static int last_error=0;
extern "C" int blue_hccl_arm(void* ptr,uint64_t count) {
 std::lock_guard<std::mutex> lock(gate);
 if(state.load()!=0 || !ptr || !count || count>32*1024*1024)return 1;
 expected_ptr=ptr;expected_count=count;changed_count=0;scale_value=0;last_error=0;quantized.clear();state.store(1);return 0;
}
extern "C" int blue_hccl_state() {return state.load();}
extern "C" int blue_hccl_disarm() {
 std::lock_guard<std::mutex> lock(gate);if(state.load()==2)return 2;
 std::vector<uint16_t>().swap(quantized);
 state.store(0);expected_ptr=nullptr;expected_count=0;return 0;
}
extern "C" uint64_t blue_hccl_buffer_bytes() {return quantized.capacity()*2;}
extern "C" uint64_t blue_hccl_changed() {return changed_count;}
extern "C" float blue_hccl_scale() {return scale_value;}
extern "C" int blue_hccl_error() {return last_error;}
extern "C" uint64_t blue_hccl_copy_quantized(void* target,uint64_t bytes) {
 if(state.load()!=3 || !target || bytes!=quantized.size()*2)return 0;
 std::memcpy(target,quantized.data(),bytes);return bytes;
}

static void* resolve_real() {
 void* p=dlsym(RTLD_NEXT,"HcclAllReduce");if(p)return p;
 void* h=dlopen("/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libhccl.so",RTLD_NOW|RTLD_NOLOAD);
 return h?dlsym(h,"HcclAllReduce"):nullptr;
}
static void audit(const char* phase,uint64_t order,void* send,uint64_t count,int result) {
 const char* root=std::getenv("BLUE_HCCL_AUDIT_DIR");if(!root)return;
 char path[512],line[512];std::snprintf(path,sizeof(path),"%s/hccl-%ld.jsonl",root,(long)getpid());
 int n=std::snprintf(line,sizeof(line),"{\"pid\":%ld,\"order\":%llu,\"symbol\":\"HcclAllReduce\",\"phase\":\"%s\",\"send\":\"%p\",\"count\":%llu,\"state\":%d,\"result\":%d}\n",(long)getpid(),(unsigned long long)order,phase,send,(unsigned long long)count,state.load(),result);
 int fd=open(path,O_CREAT|O_APPEND|O_WRONLY,0600);if(fd>=0){if(n>0 && n<(int)sizeof(line)){auto v=write(fd,line,n);(void)v;}close(fd);}
}
extern "C" HcclResult HcclAllReduce(void* send,void* recv,uint64_t count,HcclDataType dtype,HcclReduceOp op,HcclComm comm,aclrtStream stream) {
 using Fn=HcclResult(*)(void*,void*,uint64_t,HcclDataType,HcclReduceOp,HcclComm,aclrtStream);
 static Fn real=reinterpret_cast<Fn>(resolve_real());static std::atomic<uint64_t> sequence{0};uint64_t order=++sequence;
 if(!real){std::fprintf(stderr,"BLUE_HCCL_REAL_SYMBOL_UNRESOLVED\n");_exit(81);}
 bool inject=false;
 {
  std::lock_guard<std::mutex> lock(gate);
  if(state.load()==1 && send==expected_ptr) {
   if(count!=expected_count || int(dtype)!=11 || int(op)!=0 || send!=recv){last_error=10;state.store(3);return static_cast<HcclResult>(1);}
   state.store(2);inject=true;
  }
 }
 if(inject) {
  try {quantized.resize(count);}catch(...){last_error=11;state.store(3);return static_cast<HcclResult>(1);}
  size_t bytes=count*2;
  void* pinned=nullptr;
  int err=aclrtMallocHost(&pinned,bytes);
  if(!err)err=aclrtMemcpyAsync(pinned,bytes,send,bytes,ACL_MEMCPY_DEVICE_TO_HOST,stream);
  if(!err)err=aclrtSynchronizeStream(stream);
  if(!err)err=blue_quant_bf16(static_cast<uint16_t*>(pinned),count,&changed_count,&scale_value);
  if(!err)std::memcpy(quantized.data(),pinned,bytes);
  if(!err)err=aclrtMemcpyAsync(send,bytes,pinned,bytes,ACL_MEMCPY_HOST_TO_DEVICE,stream);
  if(!err)err=aclrtSynchronizeStream(stream);
  // On a failed stream completion retain the pinned buffer until process exit;
  // never free memory that an unproven asynchronous copy may still reference.
  if(!err)err=aclrtFreeHost(pinned);
  if(err){last_error=err;state.store(3);return static_cast<HcclResult>(1);}
  audit("quantized_before_real_hccl",order,send,count,0);
 }
 if(std::getenv("BLUE_HCCL_ENTRY_AUDIT") || inject) audit("entry",order,send,count,0);
 HcclResult result=real(send,recv,count,dtype,op,comm,stream);
 if(inject) {
  last_error=result==HCCL_SUCCESS?aclrtSynchronizeStream(stream):int(result);
  audit("real_completed",order,send,count,last_error);state.store(3);
 }
 return result;
}
#endif
