"""Time single-window wake inferences on the same host, after warm-up."""
from time import perf_counter_ns
import platform
import numpy as np
import torch

from compare_nova import OUT, WakeDetector, probe, save


def benchmark():
    torch.set_num_threads(1)
    sounds = [np.frombuffer(pcm, "<i2").astype(np.float32)/32768 for _,pcm in probe("test")]
    nets = {k: WakeDetector(OUT / (k + ".pth")) for k in ("original", "mixed")}
    times = {key: [] for key in nets}
    for model in nets.values():
        for x in sounds[:5]:
            model.score(x)
    for i,x in enumerate(sounds):
        for key in (list(nets) if i % 2 else list(reversed(nets))):
            start = perf_counter_ns()
            nets[key].score(x)
            times[key].append((perf_counter_ns()-start)/1e6)
    result = dict(platform=platform.system(), torch=torch.__version__, threads=1, windows=len(sounds))
    for k,v in times.items():
        result[k] = dict(parameters=sum(p.numel() for p in nets[k].model.parameters()),
                         median_ms=round(float(np.median(v)),2), p95_ms=round(float(np.percentile(v,95)),2))
    print(result)
    save("latency",result)


if __name__ == "__main__":
    benchmark()
