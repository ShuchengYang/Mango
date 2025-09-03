import os
import signal
import threading
import time
def reap_children_once():
    """
    Reap any exited child processes to avoid zombies.
    """
    try:
        # -1: 等待任意子进程；os.WNOHANG: 不阻塞
        while True:
            pid, status = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                break
    except ChildProcessError:
        # 无子进程可回收
        pass

def reap_periodically(interval: float = 30.0):
    """
    每 interval 秒调用一次 reap_children_once。
    """
    def loop():
        while True:
            reap_children_once()
            time.sleep(interval)
    t = threading.Thread(target=loop, daemon=True, name="zombie-reaper")
    t.start()

# 注册 SIGCHLD 信号，确保收到子进程退出信号时也会立刻回收
signal.signal(signal.SIGCHLD, lambda signum, frame: reap_children_once())

# 在模块导入时就启动定时 Reaper，每 120s 收一次
reap_periodically(interval=120.0)



# ---------- 导入必要的库 ----------
import os
import sys # 需要用来修改 path
import json
import uvicorn
from fastapi import FastAPI, HTTPException, status, BackgroundTasks
#uu 71-c
from fastapi.encoders import jsonable_encoder # <-- 新增导入
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
import time
import datetime
import traceback
from multiprocessing import Pipe, Process
import signal
from io import StringIO
import contextlib
import faulthandler

from typing import Dict, Any, Optional, Type, Callable, List # <-- 新增 Type, Callable
from dataclasses import dataclass # <-- 新增导入
# 新增导入：处理 PIL.Image
import io
import base64
from PIL import Image # <-- 确保 PIL 库已安装在 sandbox 
import numpy as np # <-- 新增：导入 numpy 库


@dataclass
class SerializerConfig:
    func: Callable[[Any], Any]
    enabled: bool = True # 默认是开启的

# --- 新增：全局自定义序列化注册器 ---
# 存储 Type -> Callable[[Any], Any] 的映射
#uu 72
_custom_serializers: Dict[Type, SerializerConfig] = {} # <-- **修正为

#uu 71-b
def register_serializer(type_obj: Type, serializer_func: Callable[[Any], Any], enabled: bool = True): # <-- 增加 enabled 参数
    """
    注册一个特定类型的自定义序列化函数。
    serializer_func 应该接收该类型的对象，并返回一个 JSON 可序列化的值。
    enabled 参数控制是否启用此序列化器（True为启用，False为禁用）。
    """
    if not callable(serializer_func):
        raise ValueError(f"Serializer for {type_obj} must be a callable function.")
    
    _custom_serializers[type_obj] = SerializerConfig(func=serializer_func, enabled=enabled) # <-- 使用 SerializerConfig

    print(f"Registered custom serializer for type: {type_obj}, enabled: {enabled}") # <-- 更新打印信息


# --- 新增的辅助函数：递归地将PIL.Image.Image对象转换为Base64字符串 ---



def _serialize_pil_image_to_base64(image_obj: Image.Image) -> str:
    """将PIL Image对象编码为Base64字符串。"""
    img_byte_arr = io.BytesIO()
    # 推荐使用 PNG 格式，因为它支持无损压缩和透明度，并且兼容性好
    image_obj.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()
    return base64.b64encode(img_byte_arr).decode('utf-8')


#uu 72
def _serialize_all_numpy_data(numpy_obj):
    """
    序列化单个 NumPy 对象 (ndarray 或标量) 为 JSON 兼容类型。
    此函数旨在作为 NumPy 类型的自定义序列化器注册。
    它使用了类似于 numpyencoder.NumpyEncoder 的逻辑。
    """
    if isinstance(numpy_obj, np.ndarray):
        return numpy_obj.tolist()
    # np.generic 是大多数 NumPy 标量类型 (int, float, bool 等) 的基类
    elif isinstance(numpy_obj, np.generic):
        return numpy_obj.item()
    else:
        # 如果是 NumPy 对象但既不是 ndarray 也不是常规标量，则抛出错误。
        # _transform_data_for_json 会捕获这个错误并将其标记为不可序列化。
        raise TypeError(f"Unhandled NumPy type encountered for serialization: {type(numpy_obj)}. "
                        "Only np.ndarray and np.generic (scalars) are explicitly handled by this custom serializer.")


#uu 72
def _transform_data_for_json(data: Any) -> Any:
    """
    递归遍历数据结构并将其转换为 JSON 可序列化格式。
    优先级：
    1. 直接可序列化的基本类型（None, int, float, str, bool）。
    2. 递归处理字典、列表和元组（对其内容进行处理）。
    3. **尝试使用注册的自定义序列化器** (针对特定类型，如NumPy，优先于jsonable_encoder)。
    4. 如果自定义序列化器未处理，则尝试使用 FastAPI 的标准编码器 (jsonable_encoder)。
    5. 如果所有尝试都失败，则返回一个特殊字符串表示失败。
    """
    # 1. 处理 None 和基本 JSON 可序列化类型
    if data is None or isinstance(data, (int, float, str, bool)):
        return data

    # 2. 递归处理字典、列表和元组：确保其内部元素都被处理。
    #    这个步骤在尝试对当前对象应用自定义序列化器之前执行，
    #    这样可以先处理容器内部的元素。
    if isinstance(data, dict):
        transformed_dict = {}
        for k, v in data.items():
            transformed_v = _transform_data_for_json(v)
            # if transformed_v is not None and transformed_v != '[[FAILED-TO-SERIALIZE-DATA]]':
            transformed_dict[k] = transformed_v
        return transformed_dict
    elif isinstance(data, list):
        transformed_list = []
        for item in data:
            transformed_item = _transform_data_for_json(item)
            # if transformed_item is not None and transformed_item != '[[FAILED-TO-SERIALIZE-DATA]]':
            transformed_list.append(transformed_item)
        return transformed_list
    elif isinstance(data, tuple):
        # 元组也需要递归处理，并过滤掉失败项
        transformed_tuple = tuple(_transform_data_for_json(i) for i in data)
        return transformed_tuple

    # 3. 尝试使用注册的自定义序列化器
    #    遍历注册的序列化器，通过 isinstance 检查匹配类型，这允许处理继承关系。
    found_serializer_config = None
    # 遍历 _custom_serializers 寻找匹配的类型
    # 注意：Python 3.7+ 的字典保持插入顺序，如果需要更严格的“最具体类型优先”，
    # 则需要对 _custom_serializers 进行排序或更复杂的查找逻辑。
    # 对于 np.ndarray 和 np.generic，这种简单遍历足以。
    for registered_type, config in _custom_serializers.items():
        if isinstance(data, registered_type):
            found_serializer_config = config
            break # 找到第一个匹配的就使用

    if found_serializer_config:
        if not found_serializer_config.enabled:
            print(f"Info: Custom serialization for type {type(data)} is disabled. Returning placeholder.")
            return '[[FAILED-TO-SERIALIZE-DATA]]'
        try:
            return found_serializer_config.func(data) # 调用自定义序列化函数
        except Exception as ex:
            print(f"Warning: Custom serializer for type {type(data)} failed: {ex}. Returning placeholder.")
            return '[[FAILED-TO-SERIALIZE-DATA]]'

    # 4. 如果自定义序列化器未处理，尝试使用 FastAPI 的标准编码器
    #    这会处理 Pydantic 默认支持的所有类型 (如 datetime, UUID, Enum, Path, Decimal, bytes, Pydantic BaseModel实例等)
    try:
        return jsonable_encoder(data)
    except (TypeError, ValueError, AttributeError) as e:
        # 5. 如果所有尝试都失败，则标记为无法序列化
        print(f"Warning: Unhandled complex type '{type(data)}' found during serialization and standard encoder failed. Returning placeholder.")
        print(f"Original standard serialization error: {e}") # 打印原始错误信息，方便调试
        return '[[FAILED-TO-SERIALIZE-DATA]]'

# ---------------------------------------------------------------------------
# 确保 **NumPy** 序列化器在模块 import 时即被注册
# ---------------------------------------------------------------------------
register_serializer(np.ndarray, _serialize_all_numpy_data, enabled=True)
register_serializer(np.generic, _serialize_all_numpy_data, enabled=True)

# 输入输出payload数据类型定义（支持图片传递）

from pydantic import BaseModel, Field

# ---------- 新增：图片上传模型 ----------
class ImagePayload(BaseModel):
    path: str = Field(..., description="目标保存路径，如 './temp_img/.../1.jpg'")
    data: str = Field(..., description="Base64 编码的图片数据，无需 data URI 前缀")

# ---------- Pydantic 数据模型 ----------
class RawExecuteRequest(BaseModel):
    code: str = Field(..., description="要执行的原始 Python 代码字符串")
    timeout: int = Field(default=60, description="执行超时时间（秒）")
    q_aid: Optional[str] = Field(default="unknown", description="关联的 QA ID，用于日志记录")
    images: Optional[List[ImagePayload]] = Field(
        None,
        description="可选：多张图片的 Base64 数据及其文件保存路径，一一对应"
    )

class ExecutionResult(BaseModel):
    status: str # "success", "error", "timeout", "killed", "critical_error"
    stdout: Optional[str] = None
    stderr: Optional[str] = None
    result: Optional[Any] = None # final_result 的值 (如果代码设置了)
    error_message: Optional[str] = None
    execution_time: Optional[float] = None
    q_aid: Optional[str] = None
    tool_return: Optional[Any] = None


# ---------- FastAPI 应用实例和配置 ----------
# 注意：FastAPI 实例变量名必须是 app
app = FastAPI(
    title="Sandbox Service",
    description="接收原始 Python 代码字符串，在隔离进程中执行本地可用的工具代码。"
)

# --- 修改为你的实际日志路径 ---
LOG_DIR = "/docker_app_sandbox/exchange/sandbox_logs" # Docker 示例
# LOG_DIR = os.path.join(os.path.dirname(__file__), "sandbox_logs") # 本地示例：在 sandbox_server.py 同级创建 logs 目录
os.makedirs(LOG_DIR, exist_ok=True)

folder_path_inside_container = "/docker_app_sandbox/exchange"

# 权限模式 777 (rwxrwxrwx)
# 所有者：读(4) + 写(2) + 执行(1) = 7
# 所属组：读(4) + 写(2) + 执行(1) = 7
# 其他用户：读(4) + 写(2) + 执行(1) = 7
# 八进制表示就是 0o777
permissions_mode = 0o777

print(f"Attempting to change permissions for folder: {folder_path_inside_container} and its contents to {oct(permissions_mode)}")

# 检查路径是否存在
if not os.path.exists(folder_path_inside_container):
    print(f"Error: Folder does not exist inside the container at {folder_path_inside_container}")
else:
    # 使用 os.walk() 遍历文件夹及其所有子文件夹和文件
    try:
        for dirpath, dirnames, filenames in os.walk(folder_path_inside_container):
            # 更改当前目录的权限
            try:
                os.chmod(dirpath, permissions_mode)
                print(f"Changed permissions for directory: {dirpath}")
            except Exception as e:
                print(f"Warning: Could not change permissions for directory {dirpath} - {e}")

            # 更改当前目录下的所有文件的权限
            for filename in filenames:
                file_path = os.path.join(dirpath, filename)
                try:
                    os.chmod(file_path, permissions_mode)
                    print(f"Changed permissions for file: {file_path}")
                except Exception as e:
                    print(f"Warning: Could not change permissions for file {file_path} - {e}")

        print("Finished attempting to change permissions.")

    except Exception as e:
        print(f"An error occurred during traversal: {e}")

# ---------- 日志函数 ----------
def log_execution(q_aid: str, request_data: dict, response_data: dict):
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    log_file = os.path.join(LOG_DIR, f"exec_{q_aid}_{now}.log")
    try:
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("=== Execution Request ===\n")
            json.dump(request_data, f, indent=2, ensure_ascii=False)
            f.write("\n\n=== Execution Response ===\n")
            if isinstance(response_data, BaseModel): response_dict = response_data.dict()
            else: response_dict = response_data
            json.dump(response_dict, f, indent=2, ensure_ascii=False); f.write("\n")
        print(f"[{datetime.datetime.now()}] Execution log for QAid {q_aid} saved.")
    except Exception as e:
        print(f"[{datetime.datetime.now()}] Error writing execution log for QAid {q_aid}: {e}")

# ---------- 安全防护 (可选，但建议) ----------
def reliability_guard():
    # 禁用一些危险的内置函数和模块功能
    faulthandler.disable() # faulthandler 可能在某些情况下不安全，谨慎禁用
    restricted_builtins = {}
    safe_builtins = ['print', 'len', 'str', 'int', 'float', 'list', 'dict', 'tuple', 'set', 'bool', 'range', 'Exception', 'TypeError', 'ValueError', 'AttributeError', 'ImportError', 'KeyError', 'IndexError', 'round', 'abs', 'max', 'min', 'sum', 'sorted', 'zip', 'enumerate', 'isinstance', 'issubclass', 'super', 'type', 'id', 'None', 'True', 'False', 'object', 'property', 'staticmethod', 'classmethod', 'bytes', 'bytearray', 'memoryview'] # 添加更多你确认安全的内建函数
    for name in safe_builtins:
        if hasattr(__builtins__, name):
             restricted_builtins[name] = getattr(__builtins__, name)

    # 限制可以导入的模块 (示例，你需要根据工具实际需要调整)
    # allowed_modules = ['math', 'json', 'datetime', 'time', 'os.path', 'io', 'contextlib', 'sys', 'requests', 'PIL', 'torch', 'transformers'] # 添加所有你的工具代码真正需要的模块名
    #uu 71
    allowed_modules = ['math', 'json', 'datetime', 'time', 'os.path', 'io', 'contextlib', 'sys', 'requests', 'PIL', 'numpy', 'torch', 'transformers'] # <-- 新增：允许导入 numpy
    original_import = __builtins__['__import__']
    def secure_import(name, globals=None, locals=None, fromlist=(), level=0):
        # 基础模块检查
        base_module = name.split('.')[0]
        if base_module not in allowed_modules:
            # 允许导入工具模块 (假设它们都在顶层被找到)
            # !! 这需要工具目录在 sys.path !!
            tools_dir = os.path.join(os.getcwd(), 'octotools', 'tools')
            module_path_dir = os.path.join(tools_dir, base_module)
            if not os.path.isdir(module_path_dir):
                 raise ImportError(f"Import of module '{base_module}' is not allowed.")
        # 防止访问 sys, os 等的危险属性 (简单示例)
        if name in ['os', 'sys'] and fromlist:
            for func_name in fromlist:
                if func_name in ['system', 'kill', 'remove', 'rmdir', 'exit', 'modules', 'path']:
                     raise ImportError(f"Import of potentially dangerous function '{func_name}' from '{name}' is not allowed.")
        return original_import(name, globals, locals, fromlist, level)

    # restricted_builtins['__import__'] = secure_import
    # restricted_builtins['open'] = None # 禁用 open

    # try: # 更安全地禁用 os 函数
    #     import os
    #     dangerous_os_functions = ['kill', 'system', 'remove', 'rmdir', 'unlink', 'rename', 'removedirs', 'execl', 'execle', 'execlp', 'execlpe', 'execv', 'execve', 'execvp', 'execvpe', 'fork', 'forkpty', 'killpg', 'plock', 'popen', 'putenv', 'spawnl', 'spawnle', 'spawnlp', 'spawnlpe', 'spawnv', 'spawnve', 'spawnvp', 'spawnvpe', 'startfile', 'unsetenv']
    #     for func_name in dangerous_os_functions:
    #          if hasattr(os, func_name): setattr(os, func_name, None)
    # except Exception: pass
    # try: # 更安全地禁用 shutil 函数
    #      import shutil
    #      dangerous_shutil_functions = ['rmtree', 'move', 'copy', 'copy2', 'copyfile', 'copymode', 'copystat', 'copytree']
    #      for func_name in dangerous_shutil_functions:
    #           if hasattr(shutil, func_name): setattr(shutil, func_name, None)
    # except Exception: pass

    return restricted_builtins # 返回受限的 builtins


# ---------- 子进程执行目标函数 ----------

def _execute_core(code_string: str, timeout: int, q_aid: str):
    start_time = time.monotonic()
    status = "unknown"
    stdout_str, stderr_str, error_msg = "", "", None
    final_result_val = None
    tool_return_val = None
    current_pid = os.getpid()

    def timeout_handler(signum, frame): raise TimeoutError(f"Execution timeout ({timeout}s)")
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout))

    buffer = StringIO() # 用于捕获 stdout/stderr

    try:
        # !! KEY CHANGE 1: Calculate the tools directory path !!
        # Assumes the main script (sandbox_server.py) is started from the project root.
        # The child process inherits the CWD.
        project_root = os.getcwd()
        tools_dir = os.path.join(project_root, 'src', 'tools')

        # !! KEY CHANGE 2: Verify the tools directory exists !!
        if not os.path.isdir(tools_dir):
            raise RuntimeError(f"CRITICAL SETUP ERROR: Tools directory not found at '{tools_dir}'. "
                               f"Ensure the sandbox is started from the project root directory "
                               f"and the 'octotools/tools' structure is correct. Current CWD: '{project_root}'")

        # !! KEY CHANGE 3: Add tools directory to sys.path !!
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir) # Insert at the beginning
            print(f"[{datetime.datetime.now()}] [PID:{current_pid}] Added tools directory to sys.path: {tools_dir}")

        # Optional: Log the sys.path for debugging
        # print(f"[{datetime.datetime.now()}] [PID:{current_pid}] sys.path for execution: {sys.path}")

        # --- 安全性: 准备受限的执行环境 ---
        # restricted_builtins = reliability_guard()
        # exec_globals = {"final_result": None, "__builtins__": restricted_builtins}
        # --- 如果不需要严格的安全限制，使用标准环境 ---
        exec_globals = {"final_result": None} # 允许所有内建函数和标准导入
        exec_globals['__name__'] = '__main__'
        # 重定向标准输出/错误流到 buffer
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            print(f"--- Executing Code (QAid: {q_aid}, PID: {current_pid}) ---")
            # 现在 exec 应该能找到位于 tools_dir 下的模块了
            exec(code_string, exec_globals)
            print(f"--- Code Execution Finished (PID: {current_pid}) ---")

        # 获取捕获的输出和 final_result
        output_content = buffer.getvalue()
        stdout_str = output_content # 简单处理：所有捕获内容视为 stdout
        stderr_str = "" # 假设没有显式错误输出，除非捕获到异常
        final_result_val = exec_globals.get("final_result") # 获取代码设置的 final_result
        tool_return_val = exec_globals.get("tool_return")
        # --- 核心修改：在这里对 final_result_val 进行递归转换 ---
        if final_result_val is not None:
            #uu 71
            final_result_val = _transform_data_for_json(final_result_val)
        if tool_return_val is not None:
            #uu 71
            tool_return_val = _transform_data_for_json(tool_return_val)
        # ----------------------------------------------------------
        
        status = "success"
        print(f"[{datetime.datetime.now()}] QAid {q_aid} [PID:{current_pid}]: Execution successful.")

    except TimeoutError as e:
        status = "timeout"
        stderr_str = buffer.getvalue() + "\n" + str(e) # 包含超时前的输出和错误信息
        error_msg = str(e)
        print(f"[{datetime.datetime.now()}] QAid {q_aid} [PID:{current_pid}]: Execution timed out.")
    except Exception as e:
        status = "error"
        error_trace = traceback.format_exc()
        current_sys_path_str = str(sys.path) # 获取出错时的 sys.path 用于诊断
        stderr_str = buffer.getvalue() # 包含异常发生前的输出
        # 错误消息包含 traceback 和当时的 sys.path
        error_msg = f"{error_trace}\n--- Sys Path at time of error ---\n{current_sys_path_str}"
        print(f"[{datetime.datetime.now()}] QAid {q_aid} [PID:{current_pid}]: Execution error: {e}\n{error_msg}")
    finally:
        signal.alarm(0) # 取消超时告警
        end_time = time.monotonic()
        result = {
            "status": status,
            "stdout": stdout_str,
            "stderr": stderr_str,
            "result": final_result_val,
            "error_message": error_msg,
            "execution_time": end_time - start_time,  # 你可以改为实际计时时间
            "q_aid": q_aid,
            "tool_return": tool_return_val
        }
        return result

# newly added
def _execute_target_pipe(code_string: str,
                         timeout: int,
                         conn,        # child 端
                         q_aid: str):
    result = _execute_core(code_string, timeout, q_aid)
    conn.send(result)
    conn.close()

# ---------- 启动子进程的函数 ----------
def run_code_in_subprocess(code_string: str, timeout: int, q_aid: str) -> Dict[str, Any]:
    # 1) 建立单向管道
    parent_conn, child_conn = Pipe(duplex=False)
    # 2) 用新管道启动子进程
    process = Process(
        target=_execute_target_pipe,
        args=(code_string, timeout, child_conn, q_aid)
    )
    
    # 3) 启动并等待
    process.start()
    child_conn.close()  # 父进程不使用 child 端
    try:
        if parent_conn.poll(timeout + 5):  # 给点缓冲
            result = parent_conn.recv()
        else:
            process.kill()
            result = {
                "status": "killed",
                "stdout": "",
                "stderr": "",
                "result": None,
                "error_message": f"Process killed after timeout ({timeout}s)",
                "execution_time": timeout + 5,
                "q_aid": q_aid,
                "tool_return": None
            }
    finally:
        parent_conn.close()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)  # 确保子进程被清理
    return result

# ---------- FastAPI API 端点 ----------
#uu 0709 remove async
@app.post("/execute",
          response_model=ExecutionResult,
          summary="执行原始代码(使用容器内工具和挂载路径)",
          description="接收原始 Python 代码字符串，在隔离进程中执行。代码可以直接 import 本地工具模块。")
def execute_code(payload: RawExecuteRequest, background_tasks: BackgroundTasks):
    code_to_run = payload.code
    timeout = payload.timeout
    q_aid = payload.q_aid
    #支持图片存储
    # —— 新增：先将 images 列表里的每张图片解码并保存到对应路径（覆盖重名文件） —— 
    if payload.images:
        for img in payload.images:
            try:
                os.makedirs(os.path.dirname(img.path), exist_ok=True)
                with open(img.path, "wb") as f:
                    f.write(base64.b64decode(img.data))
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"无法保存图片 '{img.path}': {e}"
                )

    # —— 构造日志数据：剔除 images.data，仅保留 path —— 
    # request_data_for_log = payload.dict()
    temp_req = payload.dict()
    if temp_req.get('images') is not None:
        temp_req['images'] = [{"path": img["path"]} for img in temp_req["images"]]
    request_data_for_log = temp_req
    print(f"[{datetime.datetime.now()}] Received execution request for QAid: {q_aid}")

    try:
        # 在子进程中运行代码
        result_data = run_code_in_subprocess(code_to_run, timeout, q_aid)
        # 创建响应模型
        response_obj = ExecutionResult(**result_data)
        # 记录日志（后台任务）
        background_tasks.add_task(log_execution, q_aid, request_data_for_log, response_obj.dict())
        # 返回结果
        return response_obj
    except Exception as e:
        # 处理创建子进程或管理过程中的严重错误
        critical_error_msg = f"Critical error during subprocess orchestration for QAid {q_aid}: {e}\n{traceback.format_exc()}"
        print(critical_error_msg)
        # 构造错误响应
        error_response_dict = ExecutionResult(
            q_aid=q_aid,
            status="critical_error",
            error_message=critical_error_msg
        ).dict()
        # 尝试记录严重错误日志
        background_tasks.add_task(log_execution, q_aid, request_data_for_log, error_response_dict)
        # 向客户端返回 500 错误
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Critical orchestration error", "q_aid": q_aid}
        )

# ---------- 健康检查端点 ----------
@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {"status": "ok"}

# ---------- 用于本地直接运行测试 ----------
if __name__ == "__main__":
    # #uu 71 --- 注册自定义序列化器 ---
    # # register_serializer(Image.Image, _serialize_pil_image_to_base64)
    # # register_serializer(np.ndarray, _serialize_numpy_array_to_list)
    # #uu 71-b
    # register_serializer(Image.Image, _serialize_pil_image_to_base64, enabled=False) # 显式禁用 PIL Image 序列化
    # # register_serializer(np.ndarray, _serialize_numpy_array_to_list, enabled=False) # 显式禁用 NumPy 数组序列化

    # #uu 72 注册 NumPy 数组和标量类型的序列化器，确保它们是启用的
    # register_serializer(np.ndarray, _serialize_all_numpy_data, enabled=True)
    # register_serializer(np.generic, _serialize_all_numpy_data, enabled=True) # 
    
    # #uu 71 --- 示例：注册一个未来可能出现的自定义类 ---
    # # 如果你的工具代码返回自定义的类实例，可以在这里注册它的序列化方法。
    # # 假设有这样一个类定义在你的工具代码或环境中：
    # # class MyCustomObject:
    # #     def __init__(self, value):
    # #         self.value = value
    # #     def to_json_serializable(self): # 定义一个将自身转换为可序列化格式的方法
    # #         return {"custom_value": self.value, "type": "MyCustomObject"}

    # # 为 MyCustomObject 注册一个序列化函数
    # # 注意：MyCustomObject 需要在沙箱进程的exec_globals中可见，或者被import到沙箱进程中。
    # # 对于 MyCustomObject，如果它不是一个核心库的类型，
    # # 最好让其拥有一个 `to_dict()` 或 `to_json_serializable()` 方法，
    # # 然后序列化函数调用它。
    # # def _serialize_my_custom_object(obj: MyCustomObject) -> Dict[str, Any]:
    # #     # 假设 MyCustomObject 有一个 to_json_serializable 方法
    # #     if hasattr(obj, 'to_json_serializable') and callable(obj.to_json_serializable):
    # #         return obj.to_json_serializable()
    # #     return {"_unserializable_custom_object_fallback": str(obj)} # 备用方案，返回字符串表示

    # # 由于 MyCustomObject 是在沙箱主进程（FastAPI应用）中定义的，
    # # 而代码执行在子进程中，如果工具代码返回 MyCustomObject 实例，
    # # 子进程的 exec_globals 默认不会包含这个定义。
    # # 最稳妥的方式是让工具代码返回原生的 dict/list，或依赖于像 PIL/Numpy 这样已在子进程可用的库。
    # # 但如果 MyCustomObject 是通过某种方式在子进程中也能访问到的，
    # # 这里的注册是有效的。
    # # register_serializer(MyCustomObject, _serialize_my_custom_object) # 仅作示例，如果实际使用请确保类型在子进程中也可见
    # #uu 71 end  ----------------------------------------

    # --- 启动前的检查 ---
    expected_tools_dir = os.path.join(os.getcwd(), 'src', 'tools')
    print(f"Sandbox starting from: {os.getcwd()}")
    print(f"Expecting tools directory at: {expected_tools_dir}")
    if not os.path.isdir(expected_tools_dir):
         print("\n" + "="*60)
         print("  *** WARNING: 'octotools/tools' directory NOT FOUND! ***")
         print("  Tool imports like 'from object_detector import ...' WILL FAIL.")
         print(f"  Please ensure you start sandbox_server.py from the project root directory.")
         print("="*60 + "\n")
    else:
         print("Tools directory found. Imports should work if __init__.py files exist.")

    # --- 启动 Uvicorn 服务器 ---
    # 注意: 将 "sandbox_server:app" 中的 "sandbox_server" 替换为你的 Python 文件名 (不含 .py)
    uvicorn.run("sandbox_server:app", host="0.0.0.0", port=8006, reload=True)