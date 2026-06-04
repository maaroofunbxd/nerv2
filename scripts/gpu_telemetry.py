import csv
import subprocess
import time

# Configuration
LOG_FILE = "gpu_endurance_telemetry.csv"
INTERVAL_SEC = 1  # Sample once every second

print(f"Starting GPU telemetry logging to {LOG_FILE}...")
print("Press 'Interrupt' (Stop button) to finish logging.")

# Open CSV and write headers
with open(LOG_FILE, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "Temperature_C", "VRAM_Used_MiB", "VRAM_Total_MiB", "GPU_Util_Pct", "Power_Draw_W"])

    try:
        while True:
            # Query nvidia-smi with explicit formatting flags for parsing
            cmd = [
                "nvidia-smi", 
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,power.draw", 
                "--format=csv,noheader,nounits"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            # Clean up the output line
            metrics = [val.strip() for val in result.stdout.strip().split(",")]
            
            # Create a readable timestamp
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            row = [timestamp] + metrics
            
            # Write directly to the file
            writer.writerow(row)
            f.flush()  # Force write to disk immediately so no data is lost
            
            time.sleep(INTERVAL_SEC)
            
    except KeyboardInterrupt:
        print(f"\nLogging stopped safely. Data saved to {LOG_FILE}")