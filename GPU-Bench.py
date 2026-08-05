# ชื่อไฟล์: GPU-Bench.py
import torch
import torch.multiprocessing as mp
import pynvml
from tqdm import tqdm
import time
import sys

def run_benchmark(gpu_id, total_steps, matrix_size, progress_counter, lock, result_queue):
    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(device)
    
    # สร้าง Tensor ขนาดใหญ่บน VRAM เพื่อใช้คำนวณ
    A = torch.randn(matrix_size, matrix_size, device=device)
    B = torch.randn(matrix_size, matrix_size, device=device)
    
    # Warmup รอบระบบ
    for _ in range(10):
        torch.mm(A, B)
    torch.cuda.synchronize()
    
    # คำนวณหาจำนวน FLOPs ต่อรอบ (สมการ 2 * M * N * K)
    flops_per_iter = 2.0 * matrix_size**3
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    for i in range(total_steps):
        torch.mm(A, B)
        # อัปเดต Progress ทุกๆ 10 รอบเพื่อลด CPU Overhead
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
    
    result_queue.put((gpu_id, tflops, elapsed_time))

def main():
    if not torch.cuda.is_available():
        print("ไม่พบ CUDA GPU ในระบบ!")
        sys.exit(1)
        
    mp.set_start_method('spawn', force=True)
    pynvml.nvmlInit()
    
    num_gpus = torch.cuda.device_count()
    total_steps = 200  # จำนวนรอบการคำนวณ
    matrix_size = 16384 # ขนาด Matrix (ปรับเพิ่มได้หาก VRAM เพียงพอ)
    
    progress_counter = mp.Value('i', 0)
    lock = mp.Lock()
    result_queue = mp.Queue()
    
    processes = []
    for i in range(num_gpus):
        p = mp.Process(target=run_benchmark, args=(i, total_steps, matrix_size, progress_counter, lock, result_queue))
        p.start()
        processes.append(p)
        
    total_iters = total_steps * num_gpus
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(num_gpus)]
    
    # Progress bar แสดงอุณหภูมิและเวลา
    with tqdm(total=total_iters, desc="กำลัง Benchmark ทุกใบพร้อมกัน") as pbar:
        last_progress = 0
        while any(p.is_alive() for p in processes):
            current = progress_counter.value
            pbar.update(current - last_progress)
            last_progress = current
            
            temps = []
            for i, h in enumerate(handles):
                try:
                    t = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                    temps.append(f"GPU{i}:{t}°C")
                except:
                    pass
            pbar.set_postfix_str(", ".join(temps))
            time.sleep(0.5)
            
        pbar.update(progress_counter.value - last_progress)
        
    for p in processes:
        p.join()
        
    # สรุปผลการคำนวณ
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())
        
    print("\n" + "="*30)
    print("ผลการทดสอบ (TFLOPS - FP32)")
    print("="*30)
    
    combined_tflops = 0.0
    for gpu_id, tflops, elapsed in sorted(results):
        print(f"GPU {gpu_id}: {tflops:.2f} TFLOPS | ใช้เวลา: {elapsed:.2f} วินาที")
        combined_tflops += tflops
        
    print("-" * 30)
    print(f"ความเร็วรวมทุกใบ (Combined): {combined_tflops:.2f} TFLOPS")
    print("="*30)
    
    pynvml.nvmlShutdown()

if __name__ == "__main__":
    main()

    