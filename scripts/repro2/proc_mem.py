"""Write the memory of each large process each INTERVAL seconds from /proc/<pid>/status.

Output rows (CSV, no header): epoch, pid, ppid, rss_anon_kb, rss_file_kb, rss_shmem_kb, command.
Only processes with VmRSS >= --min-rss-mb are written. The command is the first 100 characters
of /proc/<pid>/cmdline (Ray workers put their actor name there).
Run: python3 proc_mem.py --out logs/proc_mem.csv [--interval 5] [--min-rss-mb 512]
"""

import argparse
import os
import time

FIELDS = ("PPid", "VmRSS", "RssAnon", "RssFile", "RssShmem")


def read_status(proc, pid):
    values = {}
    with open(os.path.join(proc, pid, "status")) as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in FIELDS:
                values[key] = int(rest.split()[0])
    return values


def read_command(proc, pid):
    with open(os.path.join(proc, pid, "cmdline"), "rb") as f:
        raw = f.read()
    return raw.replace(b"\0", b" ").decode(errors="replace").strip()[:100].replace(",", ";")


def sample(proc, min_rss_kb, now):
    rows = []
    for pid in os.listdir(proc):
        if not pid.isdigit():
            continue
        try:
            v = read_status(proc, pid)
            if v.get("VmRSS", 0) < min_rss_kb:
                continue
            cmd = read_command(proc, pid)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue  # the process ended between listdir and open
        rows.append(f"{now}, {pid}, {v.get('PPid', 0)}, {v.get('RssAnon', 0)}, {v.get('RssFile', 0)}, "
                    f"{v.get('RssShmem', 0)}, {cmd}\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=5)
    ap.add_argument("--min-rss-mb", type=int, default=512)
    ap.add_argument("--proc", default="/proc")
    a = ap.parse_args()
    while True:
        rows = sample(a.proc, a.min_rss_mb * 1024, int(time.time()))
        with open(a.out, "a") as f:
            f.writelines(rows)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
