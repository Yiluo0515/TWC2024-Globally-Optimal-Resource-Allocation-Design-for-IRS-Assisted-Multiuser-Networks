import csv

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    with open("results.csv") as f:
        r = list(csv.DictReader(f))
    with open("trace.csv") as f:
        t = list(csv.DictReader(f))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for mode, col in zip(["LP", "MILP", "Split"], ["#af4228", "#1c6391", "#00866b"]):
        y = [i for i in t if i["sample"] == "0" and i["mode"] == mode]
        a.step(
            np.arange(1, len(y) + 1),
            [float(i["lb"]) / float(r[0]["opt"]) for i in y],
            where="post",
            label=mode,
            color=col,
            marker="." if mode != "Split" else None,
        )
        z = [float(i["master_ms"]) for i in r if i["mode"] == mode]
        b.scatter(z, np.repeat(mode, len(z)), alpha=0.25, color=col, s=16)
        b.plot(np.median(z), mode, "k|", ms=19)
    a.set(
        title="First channel",
        xlabel="Master solves",
        ylabel="Lower bound / optimum",
        ylim=(-0.05, 1.08),
    )
    a.legend()
    b.set(
        title="100 channels  ·  black ticks show medians",
        xlabel="Total master + separation time (ms)",
    )
    b.margins(y=0.3)
    for ax in (a, b):
        ax.grid(alpha=0.18)
    fig.savefig("comparison.png", dpi=170)
