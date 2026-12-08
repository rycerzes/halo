"""Copy a merged checkpoint from our Azure container to the Modal Volume `pb-hf-cache`, to serve it there.

    AZ_CONTAINER_URL=https://<acct>.blob.core.windows.net/halo-sft-models AZ_SAS=<read/list SAS> \\
      modal run deploy/modal/fetch_checkpoint.py --source dagger12-sft1/checkpoint-36   # from packages/posttrain-broker

Lands at /cache/models/<source> (in a container that mounts the Volume at /cache, as eval_smoke.py does). The SAS goes
to the container as a Modal secret made for this run. Checks file count and bytes against the source.
"""

import os
import subprocess

import modal

app = modal.App("pb-fetch-checkpoint", image=modal.Image.debian_slim().apt_install("curl"))
cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)
secret = modal.Secret.from_dict(
    {k: os.environ[k] for k in ("AZ_CONTAINER_URL", "AZ_SAS") if os.environ.get(k)} if modal.is_local() else {}
)


@app.function(cpu=8, memory=16384, timeout=3600, volumes={"/cache": cache}, secrets=[secret])
def fetch(source: str) -> str:
    url, sas = os.environ["AZ_CONTAINER_URL"], os.environ["AZ_SAS"]
    subprocess.run("curl -sL https://aka.ms/downloadazcopy-v10-linux | tar xz -C /tmp", shell=True, check=True)
    azcopy = subprocess.run("ls /tmp/azcopy_linux_amd64_*/azcopy", shell=True, capture_output=True, text=True)
    azcopy = azcopy.stdout.split()[0]
    target = f"/cache/models/{source}"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    run = subprocess.run(
        [azcopy, "copy", f"{url}/{source}/*?{sas}", target + "/", "--recursive", "--log-level=WARNING"],
        capture_output=True, text=True,
    )  # fmt: skip
    files = [os.path.join(d, f) for d, _, fs in os.walk(target) for f in fs]
    listing = subprocess.run(
        [azcopy, "list", f"{url}/{source}?{sas}", "--machine-readable"], capture_output=True, text=True
    )
    remote = [line for line in listing.stdout.splitlines() if "Content Length:" in line]
    remote_bytes = sum(int(line.split("Content Length:")[1]) for line in remote)
    cache.commit()
    tail = (run.stdout + run.stderr).replace(sas, "SAS")[-500:]
    return (
        f"copy exit {run.returncode}; local {len(files)} files {sum(os.path.getsize(f) for f in files)} bytes; "
        f"remote {len(remote)} files {remote_bytes} bytes\n{tail}"
    )


@app.local_entrypoint()
def main(source: str):
    print(fetch.remote(source))  # noqa: T201
