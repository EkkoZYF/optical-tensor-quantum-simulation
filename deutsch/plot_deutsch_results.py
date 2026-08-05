import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter
import matplotlib.colors as mcolors

from Deutsch_algorithm_POTMM_8w import build_deutsch_circuit_matrices

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 20
plt.rcParams["svg.fonttype"] = "none"

res = np.load('Deutsch_algorithm_POTMM_8w_matrices.npy')   # real amplitudes, shape (4, 4, 4)
ref = build_deutsch_circuit_matrices().cpu().numpy()

# ============================================================
# Tensor structure
#
# dim 0: functions
# dim 1: outputs  00, 01, 10, 11
# dim 2: inputs   00, 01, 10, 11
# ============================================================

function_labels = [
    r'$f(x)=0$',
    r'$f(x)=1$',
    r'$f(x)=x$',
    r'$f(x)=1-x$'
]

input_labels = [
    r'$|00\rangle$',
    r'$|01\rangle$',
    r'$|10\rangle$',
    r'$|11\rangle$'
]

eps = 1e-12

print('Optical shape:', res.shape)
print('Exact-reference shape:', ref.shape)

assert res.shape == (4, 4, 4)
assert ref.shape == (4, 4, 4)

# ============================================================
# Convert amplitudes to probabilities
#
# Output states are stored along dim 1, so normalization axis=1
# ============================================================

res_prob = np.abs(res) ** 2
ref_prob = np.abs(ref) ** 2

res_prob = res_prob / (
    np.sum(res_prob, axis=1, keepdims=True) + eps
)

ref_prob = ref_prob / (
    np.sum(ref_prob, axis=1, keepdims=True) + eps
)

# Confirm that each output distribution sums to 1
print(
    'Optical probability sums:\n',
    np.round(np.sum(res_prob, axis=1), 6)
)

print(
    'GPU probability sums:\n',
    np.round(np.sum(ref_prob, axis=1), 6)
)

# ============================================================
# Figure 1: output-distribution fidelity matrix
#
# fidelity shape:
# dim 0 = functions
# dim 1 = inputs
# ============================================================

fidelity = (
    np.sum(
        np.sqrt(res_prob * ref_prob),
        axis=1
    ) ** 2
)

print('Fidelity shape:', fidelity.shape)
# (4 functions, 4 inputs)

# Plot:
# rows = inputs
# columns = functions
fidelity_plot = fidelity.T

f_max = np.max(fidelity_plot)
f_min = np.min(fidelity_plot)
f_mean = np.mean(fidelity_plot)
f_std = np.std(fidelity_plot)

print(f'Maximum fidelity: {f_max:.6f}')
print(f'Minimum fidelity: {f_min:.6f}')
print(f'Average fidelity: {f_mean:.6f}')
print(f'Standard deviation: {f_std:.6f}')

fig, ax = plt.subplots(figsize=(9.5, 3.8))


base_cmap = plt.get_cmap('Blues')
colors = np.vstack((
    base_cmap(np.linspace(0.5, 0.05, 255))
))
c1 = mcolors.LinearSegmentedColormap.from_list('c1', colors)

im = ax.imshow(
    fidelity_plot,
    cmap=c1,
    vmin=0,
    vmax=1,
    aspect='auto'
)
cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.04,
    pad=0.03
)

cbar.set_ticks([0, 0.5, 1.0])
ax.set_xticks(np.arange(4))
ax.set_xticklabels(
    function_labels,
    rotation=0,
    ha='center'
)

ax.set_yticks(np.arange(4))
ax.set_yticklabels(input_labels)

# ax.set_xlabel('Boolean function')
# ax.set_ylabel('Input state')

for input_index in range(4):
    for function_index in range(4):
        value = fidelity_plot[input_index, function_index]

        text_color = (
            'white' if value < 0.55 else 'black'
        )

        ax.text(
            function_index,
            input_index,
            f'{value:.3f}',
            ha='center',
            va='center',
            color=text_color,
            fontsize=20
        )

# cbar.set_label('Fidelity')

plt.tight_layout()
plt.rcParams["svg.fonttype"] = "none"
plt.savefig(
    'fidelity_matrix.svg',
    format='svg',
    bbox_inches='tight'
)

plt.show()

# ============================================================
# Figure 2: q1 output probabilities for inputs |01> and |11>
# ============================================================

# Reuse res_prob and ref_prob calculated above.  They are already
# normalized along dim 1, the output-state axis.  Do not renormalize
# along dim 2, because dim 2 labels different input states.

# Outputs:
# index 0 -> 00
# index 1 -> 01
# index 2 -> 10
# index 3 -> 11
#
# Since q1 is the left/high-order bit:
# q1=0 -> 00, 01
# q1=1 -> 10, 11

q1_one_indices = [2, 3]

# Inputs are stored along dim 2
input_01_index = 1
input_11_index = 3

# Select output indices along dim 1.
# np.take avoids NumPy advanced-indexing axis reordering.
res_q1_one = np.sum(
    np.take(res_prob, q1_one_indices, axis=1),
    axis=1
)

ref_q1_one = np.sum(
    np.take(ref_prob, q1_one_indices, axis=1),
    axis=1
)

# res_q1_one and ref_q1_one shape:
# (4 functions, 4 inputs)

opt_q1_01 = res_q1_one[:, input_01_index]
gpu_q1_01 = ref_q1_one[:, input_01_index]

opt_q1_11 = res_q1_one[:, input_11_index]
gpu_q1_11 = ref_q1_one[:, input_11_index]

print('\nInput |01>')
print('Optical P(q1=1):', np.round(opt_q1_01, 4))
print('Exact P(q1=1):  ', np.round(gpu_q1_01, 4))

print('\nInput |11>')
print('Optical P(q1=1):', np.round(opt_q1_11, 4))
print('Exact P(q1=1):  ', np.round(gpu_q1_11, 4))

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 3.8),
    sharey=True
)

x = np.arange(4)
width = 0.42

optical_results = [
    opt_q1_01,
    opt_q1_11
]

gpu_results = [
    gpu_q1_01,
    gpu_q1_11
]

panel_titles = [
    r'Input $|01\rangle$',
    r'Input $|11\rangle$'
]

for ax, optical_values, gpu_values, title in zip(
    axes,
    optical_results,
    gpu_results,
    panel_titles
):
    bars_optical = ax.bar(
        x - width / 1.8,
        optical_values,
        width,
        linewidth=1,
        edgecolor="black",
        label='Our results',
        color='#FFC0CB',
        alpha=0.7
    )

    bars_gpu = ax.bar(
        x + width / 1.8,
        gpu_values,
        width,
        linewidth=1,
        edgecolor="black",
        label='Exact reference',
        color='#87CEFA',
        alpha=0.7
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        function_labels,
        rotation=0,
        ha='center'
    )

    ax.set_ylim(0, 1.16)
    # ax.set_xlabel('Boolean function')
    # ax.set_title(title)
    ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.1f")
    )
    ax.set_yticks([0, 0.5, 1.0])

    ax.axhline(
        1,
        linestyle='--',
        linewidth=1,
        alpha=0.4
    )

    for bar in bars_optical:
        value = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f'{value:.3f}',
            ha='center',
            va='bottom',
            fontsize=20,
            rotation=0
        )

    for bar in bars_gpu:
        value = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f'{value:.3f}',
            ha='center',
            va='bottom',
            fontsize=20,
            rotation=0
        )

# axes[0].set_ylabel(r'Probability $P(q_1=1)$')
axes[0].legend(frameon=False)

plt.tight_layout()
plt.rcParams["svg.fonttype"] = "none"
plt.savefig(
    'q1_probability.svg',
    format='svg',
    bbox_inches='tight'
)

plt.show()
