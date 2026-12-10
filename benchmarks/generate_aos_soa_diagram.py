"""Generate a clean vector schematic comparing AoS vs. SoA memory layouts for D2Q9 LBM."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 2.55), gridspec_kw={"hspace": 0.58})

# Palette
C_CELL0 = "#d8e2dc"
C_CELL1 = "#e9ecef"
C_CELL2 = "#dee2e6"
C_HI_AOS = "#e76f51"   # highlighted f_i accessed by threads in AoS (strided)
C_HI_SOA = "#2a9d8f"   # highlighted f_i accessed by threads in SoA (coalesced)
C_OTHER  = "#e9ecef"
C_F1     = "#d6eaf8"


def draw_box(ax, x, y, w, h, text, fc, ec="#333333", lw=0.75, tc="#111111", bold=False, fs=7.6):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


# ------------------------------------------------------------------
# Panel 1: AoS  f[y][x][i] -> index ((y*nx + x)*9 + i)
# ------------------------------------------------------------------
ax1.set_xlim(-0.1, 12.6)
ax1.set_ylim(-0.35, 2.05)
ax1.axis("off")
ax1.text(0.0, 1.76, "Array-of-Structures (AoS): f[(y*nx + x)*9 + i]   (CPU default; 72 B strided per GPU warp)",
         fontsize=9.1, fontweight="bold", color="#9b2226", va="bottom")

w, h = 0.88, 0.58
y0 = 0.20
aos_boxes = [
    (0,  r"$f_0(0)$", C_HI_AOS, "white", True),
    (1,  r"$f_1(0)$", C_CELL0,  "#222",  False),
    (2,  r"$\cdots$", C_CELL0,  "#555",  False),
    (3,  r"$f_8(0)$", C_CELL0,  "#222",  False),
    (4,  r"$f_0(1)$", C_HI_AOS, "white", True),
    (5,  r"$f_1(1)$", C_CELL1,  "#222",  False),
    (6,  r"$\cdots$", C_CELL1,  "#555",  False),
    (7,  r"$f_8(1)$", C_CELL1,  "#222",  False),
    (8,  r"$f_0(2)$", C_HI_AOS, "white", True),
    (9,  r"$f_1(2)$", C_CELL2,  "#222",  False),
    (10, r"$\cdots$", C_CELL2,  "#555",  False),
    (11, r"$f_8(2)$", C_CELL2,  "#222",  False),
    (12, r"$f_0(3)$", C_HI_AOS, "white", True),
]
for idx, lbl, fc, tc, bld in aos_boxes:
    x = idx * (w + 0.08)
    draw_box(ax1, x, y0, w, h, lbl, fc=fc, tc=tc, bold=bld)

# Thread arrows pointing to strided f0(0), f0(1), f0(2), f0(3)
for t_i, box_idx in enumerate([0, 4, 8, 12]):
    cx = box_idx * (w + 0.08) + w / 2
    ax1.annotate(f"T{t_i}", xy=(cx, y0 + h + 0.03), xytext=(cx, 1.32),
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9b2226",
                 arrowprops=dict(arrowstyle="->", color="#9b2226", lw=1.0))

# Stride bracket between T0 and T1
x_t0 = 0 * (w + 0.08) + w / 2
x_t1 = 4 * (w + 0.08) + w / 2
ax1.annotate("", xy=(x_t1, -0.05), xytext=(x_t0, -0.05),
             arrowprops=dict(arrowstyle="<->", color="#9b2226", lw=0.9))
ax1.text((x_t0 + x_t1) / 2, -0.22, "stride = 9 doubles = 72 B (non-coalesced)",
         ha="center", va="top", fontsize=7.6, color="#9b2226")
ax1.text(9.8, -0.22, "Cell 0..2 contiguous (good single-cell CPU locality)",
         ha="center", va="top", fontsize=7.5, color="#444444", style="italic")

# ------------------------------------------------------------------
# Panel 2: SoA  f[i][y][x] -> index ((i*nrows + y)*nx + x)
# ------------------------------------------------------------------
ax2.set_xlim(-0.1, 12.6)
ax2.set_ylim(-0.35, 2.05)
ax2.axis("off")
ax2.text(0.0, 1.76,
         "Structure-of-Arrays (SoA): f[(i*nrows + y)*nx + x]   (GPU default; 8 B coalesced, 1.75× faster)",
         fontsize=9.1, fontweight="bold", color="#1b6b63", va="bottom")

soa_boxes = [
    (0,  r"$f_0(0)$", C_HI_SOA, "white", True),
    (1,  r"$f_0(1)$", C_HI_SOA, "white", True),
    (2,  r"$f_0(2)$", C_HI_SOA, "white", True),
    (3,  r"$f_0(3)$", C_HI_SOA, "white", True),
    (4,  r"$\cdots$", C_OTHER,  "#555",  False),
    (5,  r"$f_0(N{-}1)$", C_OTHER, "#222", False),
    (6,  r"$f_1(0)$", C_F1,     "#222",  False),
    (7,  r"$f_1(1)$", C_F1,     "#222",  False),
    (8,  r"$f_1(2)$", C_F1,     "#222",  False),
    (9,  r"$\cdots$", C_F1,     "#555",  False),
    (10, r"$f_8(0)$", C_CELL2,  "#222",  False),
    (11, r"$f_8(1)$", C_CELL2,  "#222",  False),
    (12, r"$\cdots$", C_CELL2,  "#555",  False),
]
for idx, lbl, fc, tc, bld in soa_boxes:
    x = idx * (w + 0.08)
    fs = 6.6 if "N" in lbl else 7.6
    draw_box(ax2, x, y0, w, h, lbl, fc=fc, tc=tc, bold=bld, fs=fs)

# Contiguous thread arrows T0..T3
for t_i in range(4):
    cx = t_i * (w + 0.08) + w / 2
    ax2.annotate(f"T{t_i}", xy=(cx, y0 + h + 0.03), xytext=(cx, 1.32),
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b6b63",
                 arrowprops=dict(arrowstyle="->", color="#1b6b63", lw=1.0))

# Coalesced bracket across T0..T3
x_s0 = 0
x_s3 = 3 * (w + 0.08) + w
ax2.annotate("", xy=(x_s3, -0.05), xytext=(x_s0, -0.05),
             arrowprops=dict(arrowstyle="<->", color="#1b6b63", lw=0.9))
ax2.text((x_s0 + x_s3) / 2, -0.22, "stride = 1 double = 8 B (coalesced warp)",
         ha="center", va="top", fontsize=7.6, color="#1b6b63")
ax2.text(9.3, -0.22, "Separate contiguous plane per direction i = 0..8",
         ha="center", va="top", fontsize=7.5, color="#444444", style="italic")

fig.savefig("docs/aos_vs_soa.pdf")
plt.close(fig)
print("Generated docs/aos_vs_soa.pdf")
