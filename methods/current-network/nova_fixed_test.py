"""Equal 70% threshold comparisons, including the notebook's isolated-clip protocol."""
import torch
from compare_nova import OUT, WakeDetector, load, partition, probe, commands, confusion, cache, save
from nova_original import notebook, DATA


def isolated(net, held):
    ds = notebook()["HeyNovaDataset"](str(DATA))
    result = dict(tp=0, fn=0, tn=0, fp=0)
    with torch.inference_mode():
        for i,path in enumerate(ds.file_paths):
            if held is not None and path not in held:
                continue
            mel, label = ds[i]
            positive = float(net.model(mel[None]).softmax(1)[0,1]) > .70
            key = ("tp" if positive else "fn") if label else ("fp" if positive else "tn")
            result[key] += 1
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    groups = partition()
    paths = [p for p,g in groups.items() if g=="held"]
    held = [(int(p.parent.name=="positive"), x) for p,x in zip(paths,load(paths))]
    fresh = probe("test")
    negatives = [(0,x) for x in load(commands("test"))]
    report = {}
    for tag in ("original","mixed"):
        net = WakeDetector(OUT / (tag+".pth"))
        split = WakeDetector(OUT / (tag+"_split.pth"))
        result = dict(train_replay=isolated(net,None), isolated_held=isolated(split,set(map(str,paths))),
                      streaming_held=confusion(split,held,.70))
        for key, samples in (("fresh",fresh),("commands",negatives)):
            result[key] = confusion(None,cache(net,samples),.70,True)
        print(tag,result,flush=True)
        report[tag] = result
    save("fixed70", report)
