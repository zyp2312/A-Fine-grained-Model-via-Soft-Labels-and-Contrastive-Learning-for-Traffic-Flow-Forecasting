import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.size'] = 14
matplotlib.rcParams['axes.labelsize'] = 14
matplotlib.rcParams['axes.titlesize'] = 16
matplotlib.rcParams['xtick.labelsize'] = 12
matplotlib.rcParams['ytick.labelsize'] = 12

Oracle = 14.87

# ========== Left: Temperature sensitivity (two curves, one chart) ==========
tau_rank_vals = [0.1, 0.2, 0.3, 0.4, 0.5]
tau_rank_mae  = [Oracle * (1 + gap/100) for gap in [2.14, 1.75, 2.06, 2.14, 2.30]]

tau_cl_vals  = [0.10, 0.20, 0.30, 0.40, 0.50]
tau_cl_mae   = [Oracle * (1 + gap/100) for gap in [2.58, 1.75, 2.35, 2.36, 2.53]]

# ========== Right: Residual blocks (line chart) ==========
blocks = [3, 4, 5, 6, 7]
blocks_mae = [15.25, 15.23, 15.21, 15.24, 15.28]

# ========== Figure ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))

# ---- Left: Temperature coefficients ----
ax1.plot(tau_rank_vals, tau_rank_mae, 'o-', color='#2c7bb6', linewidth=1.5,
         markersize=5, markeredgecolor='white', markeredgewidth=0.5,
         label=r'$\tau_{\mathrm{rank}}$')
ax1.scatter([0.2], [tau_rank_mae[1]], color='#d7191c', s=60, zorder=5,
            edgecolors='white', linewidth=0.5)

ax1.plot(tau_cl_vals, tau_cl_mae, 's--', color='#d7191c', linewidth=1.5,
         markersize=5, markeredgecolor='white', markeredgewidth=0.5,
         label=r'$\tau_{CL}$')
ax1.scatter([0.20], [tau_cl_mae[1]], color='#2c7bb6', s=60, zorder=5,
            edgecolors='white', linewidth=0.5)

ax1.set_xlabel('Temperature')
ax1.set_ylabel('MAE')
ax1.set_title('(a) Temperature sensitivity', fontsize=16)
ax1.legend(fontsize=14)
ax1.grid(True, alpha=0.3, linestyle='--')

# ---- Right: Residual blocks ----
ax2.plot(blocks, blocks_mae, 'o-', color='#2c7bb6', linewidth=1.5,
         markersize=5, markeredgecolor='white', markeredgewidth=0.5)
ax2.scatter([5], [15.21], color='#d7191c', s=60, zorder=5,
            edgecolors='white', linewidth=0.5)
ax2.set_xticks(blocks)
ax2.set_xlabel('Number of residual blocks')
ax2.set_ylabel('MAE')
ax2.set_title('(b) Residual block count', fontsize=16)
ax2.set_ylim(15.17, 15.31)
ax2.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout(pad=0.8)
plt.savefig('temperature_blocks_combined.pdf', dpi=300, bbox_inches='tight')
plt.savefig('temperature_blocks_combined.png', dpi=300, bbox_inches='tight')
print('Saved temperature_blocks_combined.pdf and .png')
