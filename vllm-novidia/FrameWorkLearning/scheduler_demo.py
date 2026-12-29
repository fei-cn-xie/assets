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