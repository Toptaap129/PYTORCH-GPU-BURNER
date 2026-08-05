import torch
import torch.multiprocessing as mp
from tqdm import tqdm
import time
import sys

def stress_gpu(gpu_id, duration_sec, matrix_size):
    """Stress Test GPU พร้อม Progress Bar แยกแต่ละใบ"""
    try:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
        
        # เตรียม Tensor บน GPU
        a = torch.randn((matrix_size, matrix_size), device=device, dtype=torch.float32)
        b = torch.randn((matrix_size, matrix_size), device=device, dtype=torch.float32)
        
        # สร้าง Progress Bar เฉพาะ GPU นี้
        pbar = tqdm(
            total=duration_sec, 
            desc=f"GPU {gpu_id}", 
            unit="s",
            position=gpu_id,  # กำหนดตำแหน่งบรรทัดให้ไม่ทับกัน
            leave=True,
            bar_format="{desc}: |{bar}| {n_fmt}/{total_fmt}s [{elapsed}<{remaining}, {rate_fmt}]"
        )
        
        start_time = time.time()
        iteration = 0
        
        while True:
            elapsed = time.time() - start_time
            if elapsed >= duration_sec:
                break
                
            # Compute-intensive operations
            c = torch.matmul(a, b)
            c = torch.nn.functional.relu(c)
            c = torch.softmax(c, dim=-1)
            torch.cuda.synchronize(device)
            
            iteration += 1
            
            # อัปเดต Progress Bar ทุกๆ 0.5 วินาที เพื่อลด Overhead
            current_elapsed = time.time() - start_time
            pbar.n = min(int(current_elapsed), duration_sec)
            pbar.refresh()
            
            # Sleep เล็กน้อยเพื่อป้องกัน CPU Overhead จาก tqdm
            time.sleep(0.1)
            
        pbar.close()
        
        # สรุปผล
        tflops = (2 * matrix_size**3 * iteration) / duration_sec / 1e12
        print(f"\n✅ [GPU {gpu_id}] สำเร็จ! Iterations: {iteration:,} | ~{tflops:.2f} TFLOPS")
        
    except RuntimeError as e:
        tqdm.write(f"❌ [GPU {gpu_id}] CUDA Error: {e}")
    except Exception as e:
        tqdm.write(f"❌ [GPU {gpu_id}] Error: {e}")

def main():
    if not torch.cuda.is_available():
        print("❌ ไม่พบ CUDA Device!")
        sys.exit(1)
        
    num_gpus = torch.cuda.device_count()
    GPU_MEM = int(input("ระบุจำนวน VRAM ของคุณ(GB): "))
    time_duration = int(input("ระบุระยะเวลาที่ต้องการทดสอบ(นาที): "))

    matrix_size =  GPU_MEM * 1024 * num_gpus  
    duration = time_duration * 60       # ระยะเวลาทดสอบ (นาที)
    print(f"🔧 ตรวจพบ GPU: {num_gpus} ใบ | Matrix: {matrix_size}x{matrix_size} | Duration: {duration}s")
    print("=" * 60)
    
    mp.set_start_method('spawn', force=True)
    processes = []
    
    for i in range(num_gpus):
        p = mp.Process(target=stress_gpu, args=(i, duration, matrix_size))
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
        
    print("=" * 60)
    print("🏁 Stress Test เสร็จสิ้นทั้งหมด!")

if __name__ == "__main__":
    main()

