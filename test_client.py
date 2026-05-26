import subprocess
import json
import time
import sys
import os

def send_msg(proc, method, params=None, msg_id=None):
    """Sends a JSON-RPC message to the MCP server subprocess."""
    msg = {
        "jsonrpc": "2.0",
        "method": method
    }
    if params is not None:
        msg["params"] = params
    if msg_id is not None:
        msg["id"] = msg_id
        
    raw = json.dumps(msg) + "\n"
    proc.stdin.write(raw)
    proc.stdin.flush()
    print(f"\n[CLIENT -> SERVER]: {json.dumps(msg, indent=2)}")

def read_msg(proc):
    """Reads a JSON-RPC response from the MCP server subprocess."""
    line = proc.stdout.readline()
    if not line:
        return None
    try:
        msg = json.loads(line)
        print(f"\n[SERVER -> CLIENT]: {json.dumps(msg, indent=2)}")
        return msg
    except Exception as e:
        print(f"Failed to parse line from server: {line}. Error: {e}")
        return None

def main():
    print("===============================================================")
    print("ResearchPilot MCP Server - End-to-End Integration Test Client")
    print("===============================================================")

    # Ensure config and dotenv is available
    if not os.path.exists(".env"):
        print("Warning: .env file not found. Creating a dummy .env for testing...")
        with open(".env", "w") as f:
            f.write("GEMINI_API_KEY=mock_key_for_testing\nLLM_PROVIDER=gemini\n")

    # Start the server as a subprocess
    server_cmd = [sys.executable, "-u", "mcp_server.py"]
    print(f"Launching MCP server subprocess: {' '.join(server_cmd)}...")
    
    proc = subprocess.Popen(
        server_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True
    )

    try:
        # Step 1: Initialize MCP handshake
        print("\n--- Handshake Phase ---")
        send_msg(proc, "initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "integration-test-client", "version": "1.0.0"}
        }, msg_id=0)
        
        # Read server initialization response
        init_res = read_msg(proc)
        if not init_res or "error" in init_res:
            print("ERROR: Initialization failed.")
            return

        # Send notifications/initialized notification
        send_msg(proc, "notifications/initialized")

        # Step 2: List tools
        print("\n--- List Tools Phase ---")
        send_msg(proc, "tools/list", msg_id=1)
        tools_res = read_msg(proc)
        
        # Step 3: Exercise start_research tool
        print("\n--- Call Tool: start_research ---")
        send_msg(proc, "tools/call", {
            "name": "start_research",
            "arguments": {
                "topic": "Latest advancements in solid-state battery technology in 2026",
                "depth": "shallow"
            }
        }, msg_id=2)
        
        call_res = read_msg(proc)
        if not call_res or "error" in call_res:
            print("ERROR: start_research call failed.")
            return
            
        # Extract job_id from JSON result
        result_text = call_res["result"]["content"][0]["text"]
        result_data = json.loads(result_text)
        job_id = result_data.get("job_id")
        print(f"\nCreated Async Job with ID: {job_id}")

        # Step 4: Poll get_report until complete or timeout
        print("\n--- Call Tool: get_report (Polling status) ---")
        max_polls = 35
        for i in range(max_polls):
            time.sleep(3) # wait between checks
            send_msg(proc, "tools/call", {
                "name": "get_report",
                "arguments": {"job_id": job_id}
            }, msg_id=3 + i)
            
            poll_res = read_msg(proc)
            res_content = poll_res["result"]["content"][0]["text"]
            res_data = json.loads(res_content)
            status = res_data.get("status")
            
            print(f"Poll {i+1}/{max_polls} Status: {status}")
            
            if status in ["completed", "failed"]:
                print(f"Research job finalized with status: {status}")
                if status == "completed":
                    report_preview = res_data.get("report", "")[:200]
                    print(f"Report Preview: {report_preview}...")
                break
        else:
            print("Polling hit max limit, job still running.")

        # Step 5: Exercise list_sources tool
        print("\n--- Call Tool: list_sources ---")
        send_msg(proc, "tools/call", {
            "name": "list_sources",
            "arguments": {"job_id": job_id}
        }, msg_id=100)
        
        sources_res = read_msg(proc)
        src_text = sources_res["result"]["content"][0]["text"]
        src_data = json.loads(src_text)
        print(f"Consulted Sources Count: {len(src_data.get('sources', []))}")

        print("\nEnd-to-End MCP Integration Test Complete.")

    except KeyboardInterrupt:
        print("Terminating...")
    finally:
        # Clean shutdown of subprocess
        proc.terminate()
        proc.wait()
        print("MCP Server Subprocess safely terminated.")

if __name__ == "__main__":
    main()
