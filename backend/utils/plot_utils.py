import matplotlib.pyplot as plt
import numpy as np
import os

def plot_pcc_analysis(
    pcc_list: list,
    results: dict,
    fps: int = 30,
    output_path: str = "pcc_analysis_plot.png"
):

    P1 = results["P1"]
    P2 = results["P2"]
    P3 = results["P3"]
    P4 = results["P4"]
    smooth_pcc = results.get("smooth_pcc", np.asarray(pcc_list))
    gradient = results.get("gradient", np.zeros_like(smooth_pcc))
    confidence = results.get("confidence", {})

    n = len(pcc_list)
    time_axis = np.arange(n) / fps

    # Configure styling for a clean, modern aesthetic
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.edgecolor'] = '#CCCCCC'
    plt.rcParams['axes.linewidth'] = 0.8

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Fingernail Pallor & Capillary Refill Analysis", fontsize=14, fontweight='bold', color='#333333')

    # Define colors for critical points
    colors = {
        "P1": "#E74C3C",  # Red - Deoxygenation Start
        "P2": "#E67E22",  # Orange - Deoxygenation End / Hold
        "P3": "#2ECC71",  # Green - Reoxygenation Start / Release
        "P4": "#3498DB"   # Blue - Reoxygenation End
    }

    # ==================================================
    # Subplot 1: PCC Signal
    # ==================================================
    # Raw PCC
    ax1.plot(time_axis, pcc_list, label="Raw PCC", color="#BDC3C7", alpha=0.5, linestyle="--")
    # Smoothed PCC
    ax1.plot(time_axis, smooth_pcc, label="Smoothed PCC (Spline/SG)", color="#2C3E50", linewidth=2)

    # Highlight and label critical points on PCC
    for name, idx in [("P1", P1), ("P2", P2), ("P3", P3), ("P4", P4)]:
        t = idx / fps
        val = smooth_pcc[idx]
        conf = confidence.get(name, 1.0)
        
        # Draw vertical marker lines
        ax1.axvline(x=t, color=colors[name], linestyle=":", alpha=0.8, linewidth=1.5)
        # Plot markers on the curve
        ax1.scatter(t, val, color=colors[name], s=60, zorder=5)
        
        # Label annotation
        label_text = f"{name}\n({t:.2f}s)\nC={conf:.2f}"
        # Adjust text offset depending on point to prevent overlap
        offset = (-10, 15) if name in ["P1", "P3"] else (10, -25)
        ax1.annotate(
            label_text,
            (t, val),
            textcoords="offset points",
            xytext=offset,
            ha='center',
            fontsize=8,
            fontweight='bold',
            color=colors[name],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=colors[name], lw=0.5, alpha=0.9)
        )

    ax1.set_ylabel("PCC", fontsize=11, fontweight='semibold', color='#333333')
    ax1.title.set_text("Pearson Correlation Coefficient (Red Channel Histogram)")
    ax1.title.set_fontsize(11)
    ax1.title.set_fontweight('semibold')
    ax1.legend(loc="lower left", framealpha=0.9)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # ==================================================
    # Subplot 2: Gradient Signal
    # ==================================================
    ax2.plot(time_axis, gradient, label="Gradient (1st Derivative)", color="#7F8C8D", linewidth=1.5)
    
    # Highlight critical points on Gradient
    for name, idx in [("P1", P1), ("P2", P2), ("P3", P3), ("P4", P4)]:
        t = idx / fps
        val = gradient[idx]
        ax2.axvline(x=t, color=colors[name], linestyle=":", alpha=0.8, linewidth=1.5)
        ax2.scatter(t, val, color=colors[name], s=50, zorder=5)

    ax2.set_xlabel("Time (seconds)", fontsize=11, fontweight='semibold', color='#333333')
    ax2.set_ylabel("d(PCC)/dt", fontsize=11, fontweight='semibold', color='#333333')
    ax2.title.set_text("PCC Velocity Signal (Gradient)")
    ax2.title.set_fontsize(11)
    ax2.title.set_fontweight('semibold')
    ax2.legend(loc="lower left", framealpha=0.9)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"PCC analysis plot saved successfully to: {output_path}")
