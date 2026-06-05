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

# ========== Data ==========
# Feature dimensionality
dim_labels = ['128', '128+24', '512', '512+24', '1024', '1024+24']
dim_avg = [16.28, 16.12, 16.05, 15.13, 16.15, 16.08]

# Loss weight grid (MAE), α rows × λ_CL columns
alphas = [0, 0.1, 0.3, 0.5, 0.7, 0.8]
lambdas = [0, 0.1, 0.2, 0.3, 0.5]
loss_data = np.array([
    [15.337, 15.327, 15.346, 15.355, 15.331],
    [15.287, 15.295, 15.275, 15.263, 15.296],
    [15.194, 15.222, 15.200, 15.209, 15.245],
    [15.165, 15.176, 15.174, 15.186, 15.199],
    [15.147, 15.128, 15.150, 15.175, 15.184],
    [15.327, 15.134, 15.143, 15.151, 15.179],
])

# ========== Figure ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))

# ---- Left: Feature Dimensionality (line chart) ----
x = np.arange(len(dim_labels))
ax1.plot(x, dim_avg, 'o-', color='#2c7bb6', linewidth=1.5, markersize=5,
         markeredgecolor='white', markeredgewidth=0.5)
ax1.scatter([3], [15.13], color='#d7191c', s=60, zorder=5,
            edgecolors='white', linewidth=0.5)
ax1.set_xticks(x)
ax1.set_xticklabels(dim_labels, rotation=25, ha='right', fontsize=12)
ax1.set_ylabel('MAE')
ax1.set_title('(a) Feature dimensionality', fontsize=16)
ax1.set_ylim(14.9, 16.6)
ax1.grid(True, alpha=0.3, linestyle='--')

# ---- Right: Loss Weight Grid (heatmap, MAE) ----
im = ax2.imshow(loss_data, cmap='RdYlGn_r', aspect='auto', vmin=15.10, vmax=15.40)
for i in range(len(alphas)):
    for j in range(len(lambdas)):
        val = loss_data[i, j]
        if i == 4 and j == 1:  # optimal: α=0.7, λ_CL=0.1
            ax2.text(j, i, f'{val:.2f}', ha='center', va='center',
                     fontsize=11, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                               edgecolor='#d7191c', linewidth=1.5, alpha=0.9))
        else:
            ax2.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=11)

ax2.set_xticks(range(len(lambdas)))
ax2.set_xticklabels([r'$\lambda_{CL}{=}%.1f$' % v for v in lambdas], fontsize=12, rotation=25, ha='right')
ax2.set_yticks(range(len(alphas)))
ax2.set_yticklabels([r'$\alpha{=}%.1f$' % a for a in alphas], fontsize=12)
ax2.set_title('(b) Loss weight sensitivity', fontsize=16)

cbar = fig.colorbar(im, ax=ax2, shrink=0.82, pad=0.03)
cbar.set_label('MAE', fontsize=14)
cbar.ax.tick_params(labelsize=12)

plt.tight_layout(pad=0.8)
plt.savefig('sensitivity_combined.pdf', dpi=300, bbox_inches='tight')
plt.savefig('sensitivity_combined.png', dpi=300, bbox_inches='tight')
print('Saved sensitivity_combined.pdf and .png')
