#!/usr/bin/python3
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --qos=das-small
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/cuda-check-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/cuda-check-%j.err

import ctypes
import os
import sys


def cuda_error(driver, code):
    name = ctypes.c_char_p()
    get_name = driver.cuGetErrorName
    get_name.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    get_name.restype = ctypes.c_int
    if get_name(code, ctypes.byref(name)) == 0 and name.value:
        return name.value.decode()
    return f"CUDA error {code}"


def check_cuda_result(driver, result, operation):
    if result != 0:
        raise RuntimeError(f"{operation} failed: {cuda_error(driver, result)}")


def check_driver_api():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        print(f"Could not load the NVIDIA driver library: {exc}")
        return False

    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuInit.restype = ctypes.c_int
    check_cuda_result(driver, driver.cuInit(0), "cuInit")

    count = ctypes.c_int()
    driver.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDeviceGetCount.restype = ctypes.c_int
    check_cuda_result(driver, driver.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
    print(f"CUDA driver sees {count.value} device(s)")
    if count.value == 0:
        return False

    device = ctypes.c_int()
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDeviceGet.restype = ctypes.c_int
    check_cuda_result(driver, driver.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")

    name = ctypes.create_string_buffer(256)
    driver.cuDeviceGetName.argtypes = [
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_int,
        ctypes.c_int,
    ]
    driver.cuDeviceGetName.restype = ctypes.c_int
    check_cuda_result(driver, driver.cuDeviceGetName(name, len(name), device.value), "cuDeviceGetName")
    print(f"CUDA device 0: {name.value.decode()}")

    context = ctypes.c_void_p()
    driver.cuCtxCreate_v2.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
        ctypes.c_int,
    ]
    driver.cuCtxCreate_v2.restype = ctypes.c_int
    check_cuda_result(
        driver,
        driver.cuCtxCreate_v2(ctypes.byref(context), 0, device.value),
        "cuCtxCreate",
    )

    device_ptr = ctypes.c_uint64()
    driver.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    driver.cuMemAlloc_v2.restype = ctypes.c_int
    try:
        check_cuda_result(
            driver,
            driver.cuMemAlloc_v2(ctypes.byref(device_ptr), 4),
            "cuMemAlloc",
        )
        driver.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        driver.cuMemsetD8_v2.restype = ctypes.c_int
        check_cuda_result(
            driver,
            driver.cuMemsetD8_v2(device_ptr, 0xA5, 4),
            "cuMemset",
        )
        driver.cuCtxSynchronize.restype = ctypes.c_int
        check_cuda_result(driver, driver.cuCtxSynchronize(), "cuCtxSynchronize")
        print("CUDA driver context and device-memory test: passed")
    finally:
        if device_ptr.value:
            driver.cuMemFree_v2.argtypes = [ctypes.c_uint64]
            driver.cuMemFree_v2.restype = ctypes.c_int
            result = driver.cuMemFree_v2(device_ptr)
            if result != 0:
                print(f"Warning: cuMemFree failed: {cuda_error(driver, result)}")
        driver.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        driver.cuCtxDestroy_v2.restype = ctypes.c_int
        result = driver.cuCtxDestroy_v2(context)
        if result != 0:
            print(f"Warning: cuCtxDestroy failed: {cuda_error(driver, result)}")

    return True


def check_default_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        print("PyTorch is not installed in default Python; skipping the PyTorch test.")
        return True

    print(f"PyTorch: {torch.__version__} ({torch.__file__})")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    try:
        torch.cuda.init()
        tensor = torch.ones(1, device="cuda")
    except (RuntimeError, AssertionError) as exc:
        print(f"PyTorch CUDA test failed: {type(exc).__name__}: {exc}")
        return False

    print(f"PyTorch CUDA test passed: {tensor.device}, value={tensor.item()}")
    return True


def main():
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    print(f"Slurm job: {os.environ.get('SLURM_JOB_ID', '<not running under Slurm>')}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")

    try:
        driver_ok = check_driver_api()
    except RuntimeError as exc:
        print(f"CUDA driver test failed: {exc}")
        driver_ok = False

    torch_ok = check_default_torch()
    if not driver_ok or not torch_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
