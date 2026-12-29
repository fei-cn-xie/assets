# 理解 KV Cache 与 Preemption
1. KV Cache Block：为什么推理过程中需要按 Block 管理 KV Cache？
答： 逻辑分配单元是一个KVCacheBlock, 每个block可以暂存block_size个token的KV值。如果按照请求的token长度来保存的话，每个请求的token长度不同，每次decode会增加kv存储的需求，动态分配会导致拷贝开销。如果固定分配最大的token输出长度，那么很多短请求又会占据大量的显存，导致资源浪费。而使用Block来分配，就可以动态追加KV缓存块，并且每个block在物理上不一定需要连续，就可以让物理显存利用率提高。

2. Block 分配与释放：请求进入、Decode、结束时，Block 分别发生什么变化？
请求进入，会根据 tier(token / block_size )向上取整来计算block大小，后续decode阶段block会继续根据上述公式计算增加。结束请求后，会释放block

3. KV Cache 不足：为什么请求已经在 Running 队列中，也可能无法继续 Decode？
因为kv cache不足，没有剩余的block分配给请求，也没有抢占成功，因此这一阶段会先不会decode。如果抢占成功或者有其他请求完成而释放kv才能继续decode

4. Preemption：Scheduler 为什么需要抢占请求？抢占后请求处于什么状态？
答：发生抢占时往往是因为 kv cache不足，而有些请求的优先级比较低，比如prefill阶段的请求来抢占一个decode阶段的请求，抢占后被抢占请求释放kv，然后进入waiting队列，等待被重新调度到running队列

5. Recompute 与 Swap：释放 KV Cache 后，如何让请求继续执行？
释放kv cache后，往往是被抢占后才需要继续执行。被抢占后处于waiting队列，后续调度时，需要重新被加入running队列，在enginecoreproc主进程循环从running队列中取出请求再进行前向而发生重计算


```python
import math
from threading import Thread
import time

class Request:
    def __init__(self, request_id, token_count, priority=0):
        self.request_id = request_id
        self.token_count = token_count
        self.block_count = 0
        self.status = "WAITING"
        self.priority = priority 


class SchedulerDemo:
    def __init__(self, total_blocks):
        self.total_blocks = total_blocks
        self.waiting = []
        self.running = []
        self.free_blocks = total_blocks - 2

    def add_request(self, request: Request):
        request.block_count = math.ceil(request.token_count / 16)
        self.waiting.append(request)

    

    def schedule(self):

        for request in list(self.waiting):
            print(f"INFO: Scheduling request {request.request_id} with block_count {request.block_count} and priority {request.priority}, free_blocks = {self.free_blocks}")
            if request.block_count <= self.free_blocks:
                print(">> INFO: Starting Normal Schedule")
                self.free_blocks -= request.block_count
                request.status = "RUNNING"
                self.running.append(request)
                self.waiting.remove(request)

            else:
                print(">> INFO: Starting Preemption")
                for running_request in self.running:
                    if request.priority > running_request.priority and running_request.block_count >= request.block_count:
                        self.preempt(running_request)
                        print(f"INFO:request {running_request.request_id} has been preempted")
                        if request.block_count <= self.free_blocks:
                            self.free_blocks -= request.block_count
                            request.status = "RUNNING"
                            self.running.append(request)
                            self.waiting.remove(request)
                            print(f"INFO:request {request.request_id} preempted successfully, free_blocks = {self.free_blocks}, request_block_count = {request.block_count}")
                            return 

                print(f"Warning: free_blocks = {self.free_blocks}, There is no extra free blocks")

    
    def preempt(self, request: Request):
        if request in self.running:
            self.running.remove(request)
            self.free_blocks += request.block_count
            request.status = "WAITING"
            self.waiting.append(request)
        else:
            print(f"Warning: Request {request.request_id} is not running and cannot be preempted.")

def main():
    user_reuests = [
        Request("A", 160),
        Request("B", 123),
        Request("C", 20, 1),
    ]

    for request in user_reuests:
        time.sleep(3)
        Scheduler.add_request(request)



if __name__ == "__main__":
    Scheduler = SchedulerDemo(total_blocks=20)
    Thread(target=main).start()

    while True:
        Scheduler.schedule()
        print(f"INFO: free_blocks = {Scheduler.free_blocks}")
        print(f"INFO: waiting requests = {[request.request_id for request in Scheduler.waiting]}")
        print(f"INFO: running requests = {[request.request_id for request in Scheduler.running]}")
        time.sleep(3)
```


题目 1: 某请求已经生成了 100 个 Token，Scheduler 抢占了它并释放全部 KV Cache。
B. 请求的 Token 序列可以保留，但 KV Cache 需要重新构建或通过其他机制恢复。

题目 2: 为什么 Decode 阶段可能需要不断申请新的 KV Cache Block？
因为每一次decode都会生成一个token，当新生成的token数量超过了一个block_size，就需要新配block来容纳新的token kv

题目 3: 假设 A、B 都处于 Running 状态，KV Cache 已经不足以满足新的请求。Scheduler 抢占 B 后，为什么不一定应该优先调度 C？
可能C也是被抢占而处在的waiting队列，如果有更高优先级的请求，会先调度高优先级的请求

题目 4 
Recompute 和 Swap 的核心区别是什么？它们各自可能产生什么性能开销？
Recompute是直接丢弃掉KV，后续调度时，再重新计算，会让计算过程重新进行，占用GPU计算核心
Swap是将KV通过PCIe从显存转存到主机内存，后续调度需要用到时再重新传回显存，会占用主机内存

题目 5: 假设某个请求频繁被抢占，又频繁恢复执行。你认为这会对系统的吞吐量和 ITL 造成什么影响？为什么？
系统吞吐可能因此而下降，ITL会变长。因为频繁被抢占会导致该请求的KV发生recompute或者swap，带来时延。
对于该请求而言，响应周期变长，用户会觉得卡顿。如果不影响其他请求，系统吞吐和ITL可能也看不出来有多大变化