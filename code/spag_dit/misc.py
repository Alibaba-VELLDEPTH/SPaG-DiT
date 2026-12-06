import functools
import multiprocessing


class TimeoutError(Exception):
    pass


def timeout(time_limit):
    """装饰器，用于限制函数执行时间"""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            result_queue = multiprocessing.Queue()

            # 定义子进程目标函数
            def target():
                try:
                    result = func(*args, **kwargs)
                    result_queue.put({"status": "success", "result": result})
                except Exception as e:
                    result_queue.put({"status": "error", "result": e})

            # 创建并启动子进程
            process = multiprocessing.Process(target=target)
            process.start()

            # 等待子进程完成或超时
            process.join(time_limit)

            if process.is_alive():
                process.terminate()  # 终止子进程
                process.join()
                raise TimeoutError(f"Function '{func.__name__}' timed out after {time_limit} seconds")

            # 获取执行结果
            if not result_queue.empty():
                output = result_queue.get()
                if output["status"] == "success":
                    return output["result"]
                else:
                    raise output["result"]
            else:
                raise TimeoutError(f"Function '{func.__name__}' timed out after {time_limit} seconds")

        return wrapper

    return decorator
