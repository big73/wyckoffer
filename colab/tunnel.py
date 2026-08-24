"""Cloudflare Tunnel helper for exposing Colab's local API to the public internet."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import Optional


def start_cloudflared_tunnel(port: int = 8000) -> Optional[str]:
    """Download cloudflared binary if necessary, establish tunnel, and return public HTTPS URL."""
    cloudflared_path = Path("/tmp/cloudflared")
    if not cloudflared_path.exists():
        print("Downloading cloudflared tunnel client...")
        subprocess.run(
            [
                "wget",
                "-q",
                "-nc",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-O",
                str(cloudflared_path),
            ],
            check=True,
        )
        subprocess.run(["chmod", "+x", str(cloudflared_path)], check=True)

    print(f"Opening Cloudflare tunnel to http://127.0.0.1:{port}...")
    proc = subprocess.Popen(
        [str(cloudflared_path), "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    tunnel_url = None
    # Wait up to 30 seconds for the public trycloudflare.com URL
    start_time = time.time()
    while time.time() - start_time < 30:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            time.sleep(0.5)
            continue
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if match:
            tunnel_url = match.group(0)
            break

    if tunnel_url:
        print(f"\n=======================================================")
        print(f" Public Tunnel URL : {tunnel_url}")
        print(f" API Documentation : {tunnel_url}/docs")
        print(f"=======================================================\n")
    else:
        print("Warning: Cloudflare tunnel started, but public URL could not be automatically extracted.")

    return tunnel_url
