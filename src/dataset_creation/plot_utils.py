import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb



def hsl_2d_plot(hsl_colors):
    """Plot HSL colors in 2D representations."""
    rgb = hsv_to_rgb(hsl_colors)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7, 12), gridspec_kw={"height_ratios": [3, 2]}
    )

    # ============================================================
    # 1) ---------- HUE DISK (top subplot) ----------
    # ============================================================

    # Background circle
    N = 800
    x = np.linspace(-1, 1, N)
    y = np.linspace(-1, 1, N)
    xv, yv = np.meshgrid(x, y)

    r = np.sqrt(xv**2 + yv**2)
    theta = np.arctan2(yv, xv)

    hue = ((theta + 2 * np.pi) % (2 * np.pi)) / (2 * np.pi)
    sat = np.clip(r, 0, 1)
    val = np.ones_like(hue)

    hsv_bg = np.stack([hue, sat, val], axis=-1)
    rgb_bg = hsv_to_rgb(hsv_bg)

    alpha = (r <= 1).astype(float)
    ax1.imshow(rgb_bg, extent=[-1, 1, -1, 1], origin="lower", alpha=alpha)
    
    # ============================================================
    # Plot HSL colors in a polar/circular layout (Hue as angle, Saturation as radius)
    angles = hsl_colors[:, 0] * 2 * np.pi  # Hue (0-1) to radians
    radii = hsl_colors[:, 1]  # Saturation (0-1)

    # Convert polar to cartesian
    x = radii * np.cos(angles)
    y = radii * np.sin(angles)

    ax1.scatter(x, y, c=rgb, s=100, alpha=1, edgecolors='black', linewidths=1.5)
    ax1.set_xlabel('Saturation * cos(Hue)', fontsize=12)
    ax1.set_ylabel('Saturation * sin(Hue)', fontsize=12)
    ax1.set_title('HSL Color Space - Hue/Saturation Disk', fontsize=14)
    ax1.axhline(0, color='gray', linestyle='--', alpha=0.3)
    ax1.axvline(0, color='gray', linestyle='--', alpha=0.3)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=1)
    
    
    # ============================================================
    # 2) ---------- HUE-VALUE PLANE (bottom subplot) ----------
    # ============================================================
    # Background map
    N = 800
    h_vals = np.linspace(0, 1, N)
    v_vals = np.linspace(0, 1, N)
    hv_h, hv_v = np.meshgrid(h_vals, v_vals)    

    s = np.ones_like(hv_h)
    hsv_bg = np.stack([hv_h, s, hv_v], axis=-1)
    rgb_bg = hsv_to_rgb(hsv_bg)

    ax2.imshow(
        rgb_bg,
        extent=[0, 1, 0, 1],
        origin="lower",
        aspect="auto",
    )
    
    # ============================================================
    # Plot HSL colors on the H-V plane (Lightness vs Hue)
    ax2.scatter(
        hsl_colors[:, 0],  # Hue (0-1)
        hsl_colors[:, 2],  # Lightness (0-1)
        c=rgb,
        s=100,
        alpha=1,
        edgecolors='black',
        linewidths=1.5
    )

    ax2.set_xlabel('Hue', fontsize=12)
    ax2.set_ylabel('Value (Lightness)', fontsize=12)
    ax2.set_title('HSV/HSL Color Space - Hue vs Value', fontsize=14)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)


    plt.tight_layout()
    plt.show()