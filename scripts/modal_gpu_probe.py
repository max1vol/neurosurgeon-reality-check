"""Report which GPU requests the selected Modal workspace accepts."""

import argparse
import subprocess

import modal


GPUS = "T4 L4 A10G L40S A100 A100-80GB H100 H200 B200 H100:4"


def describe():
    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpus", nargs="*", default=GPUS.split(), help="Modal GPU requests such as H100:4")
    for gpu in parser.parse_args().gpus:
        app = modal.App("reality-check-gpu-probe")
        probe = app.function(gpu=gpu, timeout=300, serialized=True, name="probe")(describe)
        try:
            with app.run():
                print(f"{gpu}: {probe.remote().strip().replace(chr(10), ' | ')}", flush=True)
        except modal.exception.Error as error:
            print(f"{gpu}: rejected: {error}", flush=True)


if __name__ == "__main__":
    main()
