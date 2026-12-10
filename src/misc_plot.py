import numpy as np
import matplotlib.pyplot as plt

# parameters (match get_u_cbf in your code)
b_l, b_u = 0.0, 0.1      # sigmoid lower / upper bounds
m = 0.1                  # slope
Delta_bar = 13           # AoI threshold (use 16 for the value from Yeh et al.)

def gamma_hat(delta):
    return b_l + (b_u - b_l) / (1 + np.exp(m * (delta - Delta_bar)))

delta = np.linspace(1, 50, 500)

fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(delta, gamma_hat(delta), lw=2, label=r"$\hat{\gamma}(\Delta)$")

# reference lines and key points
ax.axhline(b_u, color="gray", ls=":", lw=1)
ax.axhline(b_l, color="gray", ls=":", lw=1)
ax.axvline(Delta_bar, color="gray", ls="--", lw=1)
ax.plot([1], [gamma_hat(1)], "o", color="C1", label=r"$\Delta=1$")
ax.plot([Delta_bar], [gamma_hat(Delta_bar)], "s", color="C3")

# # label at the AoI threshold
# ax.annotate(r"$\bar{\Delta}=%d$" % Delta_bar,
#             xy=(Delta_bar, gamma_hat(Delta_bar)),
#             xytext=(Delta_bar + 4, gamma_hat(Delta_bar) + 0.015),
#             arrowprops=dict(arrowstyle="->", color="C3"),
#             color="C3", fontsize=11)

# x ticks, with the threshold labeled as \bar{\Delta}
ticks = [1, 10, 20, 30, 40, 50]
ticks = sorted(set(ticks) - {10} | {Delta_bar})   # drop 10 so it doesn't crowd the threshold tick
ax.set_xticks(ticks)
ax.set_xticklabels([r"$\bar{\Delta}$" if t == Delta_bar else str(t) for t in ticks])

ax.set_xlabel(r"AoI of forward link, $\Delta_f$ (steps)", fontsize=14)
ax.set_ylabel(r"$\hat{\gamma}(\Delta_f)$", fontsize=14)
ax.set_yticks([b_l, gamma_hat(Delta_bar), b_u])
ax.set_yticklabels([r"$b_l$", f"{gamma_hat(Delta_bar):.3f}", r"$b_u$"])
ax.set_xlim(1, 50)
ax.grid(alpha=0.3)
ax.legend(frameon=False)
ax.set_title("AoI Aware CBF Decay Parameter", fontsize=18)
ax.tick_params(axis="both", labelsize=12)
ax.legend(fontsize=12)
fig.tight_layout()
fig.savefig("gamma_sigmoid.pdf")
plt.show()