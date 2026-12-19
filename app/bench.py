"""Common scoring for labelled three-model trials and the reproducible reference set."""
import csv
import io

from dataset import LABELS, NEGATIVE

KEYS = ("baseline", "paired", "temporal")
DEVICES = ("laptop", "headset", "phone", "other")
FILTERS = ("hp", "trim", "rms")
PROFILES = tuple("-".join(key for i, key in enumerate(FILTERS) if mask & (1 << i))
                 for mask in range(1, 1 << len(FILTERS))) + ("speech",)


def empty_matrices():
    return {key: [[0 for _ in LABELS] for _ in LABELS] for key in KEYS}


def score(matrices, actual, outputs):
    row = LABELS.index(actual)
    for key in KEYS:
        # A rejected command is a miss. Rejecting a negative is correct.
        column = LABELS.index(outputs[key]["command"] or NEGATIVE)
        matrices[key][row][column] += 1


def summary(matrix):
    hits = sum(row[i] for i, row in enumerate(matrix[:-1]))
    commands = sum(map(sum, matrix[:-1]))
    negatives = sum(matrix[-1])
    correct = hits + matrix[-1][-1]
    total = commands + negatives
    return dict(total=total, correct=correct, accuracy=correct / total if total else None,
                hits=hits, commands=commands, negatives=negatives, rejected=matrix[-1][-1],
                misses=sum(row[-1] for row in matrix[:-1]))


def report(rows, profile=""):
    """Paired comparison only. Filtered trials also expose their matching default-path cohort."""
    matrices = empty_matrices()
    standard = empty_matrices() if profile else None
    for row in rows:
        result = row["prediction"]
        if profile:
            score(standard, row["actual"], result["outputs"])
        score(matrices, row["actual"], result["filtered"] if profile else result["outputs"])
    return dict(matrices=matrices, standard=standard,
                stats={k: summary(m) for k, m in matrices.items()})


def trial_csv(rows, profile=""):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    fields = ("prediction", "correct", "candidate", "confidence", "reason", "model_id")
    groups = [("", "outputs")]
    if profile:
        groups.append(("filtered_", "filtered"))
    writer.writerow(["time_utc", "participant", "device", "source", "expected", "mode", "release",
                     "profile", "duration_s", "rms_dbfs", "peak_dbfs", "clipped_samples"] +
                    [prefix + k + "_" + f for prefix, _ in groups for k in KEYS for f in fields] +
                    [prefix + "temporal_via_templates" for prefix, _ in groups])
    for row in rows:
        result, actual = row["prediction"], row["actual"]
        line = [row["time"], result["participant"], result["device"], result["source"], actual,
                row["mode"], row["release"], profile or "standard", result["duration"],
                result["rms"], result["peak"], result["clips"]]
        for _, name in groups:
            for k in KEYS:
                pred = result[name][k]
                decision = pred["command"] or NEGATIVE
                line.extend([decision, int(decision == actual), pred["candidate"], pred["confidence"],
                             pred["reason"], pred["model_id"]])
        line.extend(int(result[name]["temporal"].get("via_templates", False)) for _, name in groups)
        writer.writerow(line)
    return output.getvalue().encode("utf-8-sig")
