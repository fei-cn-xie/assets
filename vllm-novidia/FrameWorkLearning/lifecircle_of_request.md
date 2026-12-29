# 请求的生命周期
1. 一条请求进来之后，入口是vllm/entrypoint的Router，然后传递给EngineClient，再由Client中的add_request方法通过ZMQ发送给EngineCore。
2. EngineCoreProc通过 input_thread 线程接收请求，处理后放到 self.input_queue 队列
3. EngineCoreProc主进程循环中`self._process_input_queue()`利用self._handle_client_request(*)调用self.scheduler.add_request(request)，将请求传递给Scheduler
4. Scheduler先将请求加入waiting队列，同时注册到self.requests
5. EngineCore主进程调用self.step(), 其中调用self.scheduler.schedule(*)
6. Scheduler.schedule(*) 从self.waiting队列中取出请求，分配KV cache， 构造SchedulerOutput，并加入running队列
7. EngineCore 调用self.model_executor.execute_model(scheduler_output)
8. Executor的execute_model(*)方法将 `scheduelr_outpu`和`"execute_model"` 传递给worker，uniproc直接调用worker，multiproc通过广播发给worker
9. Worker利用`self.execute_model(*)`, 调用`ModelRunner.execute_model(*)`执行真正的前向