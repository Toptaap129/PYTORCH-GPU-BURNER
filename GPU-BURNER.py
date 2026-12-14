import torch
import torch.multiprocessing as mp
import pynvml
from tqdm import tqdm
import time
import sys
import argparse

def get_gpu_name_from_torch(gpu_id):
    """ดึงชื่อ GPU โดยอ้างอิงจาก Torch Device เพื่อความชัวร์"""
    try:
        # ใช้วิธีนี้เพื่อให้แน่ใจว่าเราคุยกับตัวที่ Torch กำลังใช้อยู่
        device = torch.device(f'cuda:{gpu_id}')
        return torch.cuda.get_device_name(device)
    except:
        return f"Unknown GPU {gpu_id}"

def run_benchmark(gpu_id, total_steps, matrix_size, progress_counter, lock, result_queue):
    pynvml.nvmlInit()
    try:
        device = torch.device(f'cuda:{gpu_id}')
        torch.cuda.set_device(device)
        
        # ดึงชื่อทันทีที่ใช้ Device นี้
        gpu_name = torch.cuda.get_device_name(device)
        
        free_mem, total_mem = torch.cuda.mem_get_info(device)
        required_mem = 2 * (matrix_size**2) * 4 * 1.2 
        if required_mem > free_mem:
            raise MemoryError(f"VRAM ไม่พอ")

        A = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
        B = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
        
        for _ in range(10):
            torch.mm(A, B)
        torch.cuda.synchronize()
        
        flops_per_iter = 2.0 * matrix_size**3
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        torch.cuda.synchronize()
        start_event.record()
        
        for i in range(total_steps):
            torch.mm(A, B)
            if i % 10 == 0:
                with lock:
                    progress_counter.value += 10
                    
        end_event.record()
        torch.cuda.synchronize()
        
        with lock:
            progress_counter.value += total_steps % 10
            
        elapsed_time = start_event.elapsed_time(end_event) / 1000.0
        total_flops = flops_per_iter * total_steps
        tflops = (total_flops / elapsed_time) / 1e12
        
        # ส่งชื่อที่ได้จาก Torch กลับไปด้วยเลย
        result_queue.put((gpu_id, tflops, elapsed_time, gpu_name))
        
    except Exception as e:
        print(f"\n[Error] GPU {gpu_id}: {e}")
        # พยายามดึงชื่ออีกทีถ้า error
        try:
            name = torch.cuda.get_device_name(gpu_id)
        except:
            name = f"Error GPU {gpu_id}"
        result_queue.put((gpu_id, 0.0, 0.0, name))
    finally:
        pynvml.nvmlShutdown()

def main():
    parser = argparse.ArgumentParser(description='Advanced GPU Benchmark')
    parser.add_argument('--steps', type=int, default=200, help='จำนวนรอบ')
    parser.add_argument('--size', type=int, default=16384, help='ขนาด Matrix')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ไม่พบ CUDA GPU!")
        sys.exit(1)
        
    mp.set_start_method('spawn', force=True)
    pynvml.nvmlInit()
    
    num_gpus = torch.cuda.device_count()
    
    print(f"ระบบพบ GPU: {num_gpus} ใบ")
    # แสดงชื่อตามมุมมองของ Torch ตั้งแต่เริ่ม
    for i in range(num_gpus):
        print(f"  - Torch Index {i}: {torch.cuda.get_device_name(i)}")
    print(f"เริ่มทดสอบ: Matrix {args.size}x{args.size}, Steps: {args.steps}\n")
    
    progress_counter = mp.Value('i', 0)
    lock = mp.Lock()
    result_queue = mp.Queue()
    
    processes = []
    for i in range(num_gpus):
        p = mp.Process(target=run_benchmark, args=(i, args.steps, args.size, progress_counter, lock, result_queue))
        p.start()
        processes.append(p)
        
    total_iters = args.steps * num_gpus
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(num_gpus)]
    
    with tqdm(total=total_iters, desc="Benchmarking") as pbar:
        last_progress = 0
        while any(p.is_alive() for p in processes):
            current = progress_counter.value
            if current > last_progress:
                pbar.update(current - last_progress)
                last_progress = current
                
            temps = []
            for i, h in enumerate(handles):
                try:
                    t = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                    temps.append(f"GPU{i}:{t}°C")
                except:
                    pass
            if temps:
                pbar.set_postfix_str(", ".join(temps))
            time.sleep(0.5)
            
        final_progress = progress_counter.value
        if final_progress > last_progress:
            pbar.update(final_progress - last_progress)
        
    for p in processes:
        p.join()
        
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())
        
    results.sort(key=lambda x: x[0])
    
    print("\n" + "="*80)
    print(f"{'Torch ID':<10} | {'Model Name':<30} | {'TFLOPS (FP32)':<15} | {'Time (s)':<10}")
    print("-"*80)
    
    combined_tflops = 0.0
    for gpu_id, tflops, elapsed, name in results:
        status = f"{tflops:.2f}" if tflops > 0 else "Failed"
        time_str = f"{elapsed:.2f}" if elapsed > 0 else "-"
        print(f"GPU {gpu_id:<9} | {name:<30} | {status:<15} | {time_str:<10}")
        if tflops > 0: combined_tflops += tflops
            
    print("="*80)
    print(f"รวมประสิทธิภาพทั้งหมด (Combined): {combined_tflops:.2f} TFLOPS")
    print("="*80)
    
    pynvml.nvmlShutdown()

if __name__ == "__main__":
    main()
