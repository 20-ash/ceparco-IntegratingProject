"""
bench.py - run sobel.exe on every results/input_N.png and print the README tables.

Run from the build folder (where sobel.exe is), laptop PLUGGED IN, nothing else running:
    python ..\\bench.py ..\\results 30
It prints Markdown tables and also writes them to benchmarks.md in the current folder.
The output PNGs (sobel3x3_N.png, ...) are written to the current folder too.
"""
import glob
import os
import platform
import re
import subprocess
import sys

LABELS = ["3×3 two-direction", "5×5 two-direction", "5×5 four-direction (direct)",
          "5×5 four-direction (optimized)", "AVX2"]


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True).stdout.strip()
        return out or platform.processor()
    except OSError:
        return platform.processor()


def run(exe, path, runs, tag):
    p = subprocess.run([exe, path, str(runs), tag], capture_output=True, text=True)
    out = p.stdout
    if p.returncode != 0 or "ALL OK" not in out:
        print(out)
        raise SystemExit(f"sobel.exe failed or a check failed on {path} (exit {p.returncode})")
    size = re.search(r": (\d+) x (\d+),", out)
    times = [float(m) for m in re.findall(r"^\s+\d\. .+?\s+([\d.]+)\s+[\d.]+\s*$", out, re.M)]
    if len(times) != 5:
        print(out)
        raise SystemExit("could not read the 5 timings")
    return int(size.group(1)), int(size.group(2)), times


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # the tables use × and the Windows console may not
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    folder = sys.argv[1]
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    exe = os.path.join(".", "sobel.exe")
    inputs = sorted(glob.glob(os.path.join(folder, "input_*.png")),
                    key=lambda p: int(re.search(r"input_(\d+)", p).group(1)))

    lines = [f"CPU: {cpu_name()}  ",
             f"Build: `cl /O2` (Release), NASM `-f win64`; {runs} runs per version, average of the runs; "
             "kernel time only (no PNG I/O). Every run passed all gradient and image checks.", ""]
    per_size = {}
    for p in inputs:
        tag = re.search(r"input_(\d+)", p).group(1)
        w, h, t = run(exe, p, runs, tag)
        print(f"{os.path.basename(p)}: {w}x{h} done")
        per_size.setdefault((w, h), []).append((tag, t))

        lines += [f"| {w}×{h}, image {tag} | Average time (ms) | Time relative to 3×3 two-direction |",
                  "| --- | --- | --- |"]
        for i, lab in enumerate(LABELS):
            lines.append(f"| {lab} | {t[i]:.3f} | {t[i] / t[0]:.2f}× |")
        lines += ["",
                  f"| {w}×{h}, image {tag}: 5×5 four-direction | Time (ms) | Speedup over direct | Speedup over optimized scalar |",
                  "| --- | --- | --- | --- |",
                  f"| Direct scalar C | {t[2]:.3f} | 1 | - |",
                  f"| Optimized scalar C | {t[3]:.3f} | {t[2] / t[3]:.2f}× | 1 |",
                  f"| AVX2 | {t[4]:.3f} | {t[2] / t[4]:.2f}× | {t[3] / t[4]:.2f}× |",
                  ""]

    lines += ["Summary (mean over the images of each size):", "",
              "| Size | Direct (ms) | Optimized (ms) | AVX2 (ms) | Transformations (direct / opt) | SIMD (opt / AVX2) | Total (direct / AVX2) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for (w, h), items in sorted(per_size.items()):
        d = sum(t[2] for _, t in items) / len(items)
        o = sum(t[3] for _, t in items) / len(items)
        a = sum(t[4] for _, t in items) / len(items)
        lines.append(f"| {w}×{h} | {d:.3f} | {o:.3f} | {a:.3f} | {d / o:.2f}× | {o / a:.2f}× | {d / a:.2f}× |")

    text = "\n".join(lines) + "\n"
    print()
    print(text)
    with open("benchmarks.md", "w", encoding="utf-8") as f:
        f.write(text)
    print("written to benchmarks.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
