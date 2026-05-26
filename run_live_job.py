import time
import json
from job_manager import JobManager

def main():
    print("==========================================================")
    print("ResearchPilot Live Agent Test - Single Process Runner")
    print("==========================================================")

    job_manager = JobManager()
    topic = "Key specifications and benchmarks of Snapdragon X Elite Oryon CPU in 2025"
    depth = "shallow"

    print(f"Starting research job...")
    print(f"Topic: '{topic}'")
    print(f"Depth: '{depth}'")
    
    job_id = job_manager.start_research_job(topic, depth)
    print(f"\nCreated Job ID: {job_id}")
    
    print("\nPolling job status in background thread...")
    start_time = time.time()
    max_wait = 180 # 3 minutes timeout
    
    while time.time() - start_time < max_wait:
        time.sleep(5)
        job_data = job_manager.get_job_status(job_id)
        status = job_data["status"]
        elapsed = int(time.time() - start_time)
        print(f"[{elapsed}s elapsed] Status: {status}")
        
        if status == "completed":
            print("\nSUCCESS! Research job completed successfully!")
            print("\n--- SYNTHESIZED REPORT PREVIEW ---")
            report = job_data.get("report", "")
            print(report[:800])
            print("...\n----------------------------------")
            
            sources = job_data.get("sources", [])
            print(f"Total Sources Consulted: {len(sources)}")
            for idx, s in enumerate(sources[:5]):
                print(f"  {idx+1}. [{s['title']}]({s['url']}) - Relevance: {s['relevance_score']}/10")
            break
            
        elif status == "failed":
            print(f"\nERROR: Research job failed!")
            print(f"Details: {job_data.get('error_message')}")
            break
    else:
        print("\nTIMEOUT: Research job exceeded maximum wait time.")

if __name__ == "__main__":
    main()
