import  functools

class CountCalls:
    def __init__(self, func):
        # functools.update_wrapper(self, func)
        print(f"Decorating {func.__name__!r}")
        self.func = func
        self.num_calls = 0

    def __call__(self, *args, **kwargs):
        self.num_calls += 1
        print(f"Call {self.num_calls} of {self.func.__name__!r}")
        return self.func(*args, **kwargs)

@CountCalls
def say_hello(name):
    print(f"Hello {name}")


def funcWrapper(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        print(f"Calling {func.__name__!r}")
        return func(*args, **kwargs)
    return wrapper

@funcWrapper
def say_goodbye(name):
    print(f"Goodbye {name}")


if __name__ == "__main__":
    say_hello("Alice")
    # print(say_hello.__name__) 
    print("==========================*========================")
    say_goodbye("Alice")
    print(say_goodbye.__name__) 
