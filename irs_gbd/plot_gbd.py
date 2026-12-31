import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    a = np.loadtxt("gbd_test.csv", skiprows=1, delimiter=",")
    for ax, n in zip(axs, [8, 16]):
        for r, c in [(1, "#ad5622"), (2, "#007f79")]:
            b = np.sort(a[(a[:, 0] == n) & (a[:, 2] == r), 3])
            ax.step(
                np.r_[0, b],
                np.arange(len(b) + 1) * 100 / len(b),
                where="post",
                label=f"{r} update" + ("s" if r == 2 else ""),
                color=c,
                lw=2,
            )
        ax.set(
            title=f"{n} IRS elements",
            xlabel="GBD queries",
            ylabel="Channels certified (%)",
            xlim=(0, 12),
            ylim=(0, 105),
        )
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2)
    fig.savefig("ideal.png", dpi=160)
