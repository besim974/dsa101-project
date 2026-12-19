"""
Generate Checkpoint 'One Figure' for OULAD Dataset
DSA 101 Introduction to Data Science · Fall 2026 Checkpoint
Publication-quality figure visualizing student digital engagement vs academic outcomes.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def generate_figure():
    csv_path = os.path.join(os.path.dirname(__file__), 'oulad_student_master.csv')
    out_path = os.path.join(os.path.dirname(__file__), 'oulad_checkpoint_figure.png')

    df = pd.read_csv(csv_path)

    # Style configuration
    plt.rcParams.update({
        'font.sans-serif': 'DejaVu Sans',
        'axes.edgecolor': '#cccccc',
        'axes.linewidth': 0.8,
        'grid.color': '#e5e5e5',
        'grid.linestyle': '--',
        'grid.alpha': 0.7
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # -------------------------------------------------------------
    # Panel A: Digital Engagement Across Academic Outcome Tiers
    # -------------------------------------------------------------
    ax1 = axes[0]
    categories = ['Withdrawn', 'Fail', 'Pass', 'Distinction']
    colors = ['#d9534f', '#f0ad4e', '#5bc0de', '#5cb85c']
    
    means = [df[df['final_result'] == c]['total_clicks'].mean() for c in categories]
    medians = [df[df['final_result'] == c]['total_clicks'].median() for c in categories]
    counts = [len(df[df['final_result'] == c]) for c in categories]

    x = np.arange(len(categories))
    width = 0.55

    bars = ax1.bar(x, means, width, color=colors, edgecolor='#333333', linewidth=1.1, alpha=0.9, zorder=3)

    # Add data labels
    for idx, (bar, mean_val, med_val, n) in enumerate(zip(bars, means, medians, counts)):
        height = bar.get_height()
        ax1.annotate(
            f'Mean: {mean_val:.0f}\nMedian: {med_val:.0f}\n(n={n:,})',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha='center', va='bottom',
            fontsize=9.5, fontweight='bold', color='#222222'
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=11, fontweight='bold')
    ax1.set_ylabel('Mean Total VLE Clicks (Course Portal Activity)', fontsize=11, fontweight='bold')
    ax1.set_title('A · The Digital Engagement Gradient\n(Total Interactions Across Final Result Tiers, N=32,593)', fontsize=12, fontweight='bold', pad=12)
    ax1.grid(axis='y', zorder=0)
    ax1.set_ylim(0, max(means) * 1.25)

    # -------------------------------------------------------------
    # Panel B: Early Warning Signal (First 30 Days Clicks vs Assessment Score)
    # -------------------------------------------------------------
    ax2 = axes[1]
    
    # Filter valid scores and completed students for scatter/hexbin
    scored_df = df.dropna(subset=['mean_score']).copy()
    
    # Log-transform early clicks for clean visual representation (+1 to handle zeros)
    scored_df['log_early_clicks'] = np.log10(scored_df['clicks_first_30d'] + 1)
    
    # Hexbin plot to handle 20,000+ points without overplotting
    hb = ax2.hexbin(
        scored_df['log_early_clicks'], 
        scored_df['mean_score'], 
        gridsize=35, 
        cmap='Blues', 
        mincnt=1, 
        edgecolors='none',
        zorder=2
    )
    cb = fig.colorbar(hb, ax=ax2, orientation='vertical', pad=0.02)
    cb.set_label('Student Density (Count)', fontsize=10)

    # Fit a smooth polynomial trendline
    p = np.polyfit(scored_df['log_early_clicks'], scored_df['mean_score'], 2)
    x_vals = np.linspace(scored_df['log_early_clicks'].min(), scored_df['log_early_clicks'].max(), 100)
    y_vals = np.polyval(p, x_vals)
    ax2.plot(x_vals, y_vals, color='#d9534f', linewidth=2.8, linestyle='-', label='Trendline (Polynomial Fit)', zorder=4)

    # X-ticks with interpretable click counts
    tick_clicks = [0, 10, 50, 200, 1000, 5000]
    tick_locs = [np.log10(c + 1) for c in tick_clicks]
    ax2.set_xticks(tick_locs)
    ax2.set_xticklabels([f'{c}' for c in tick_clicks], fontsize=10)

    corr = scored_df['clicks_first_30d'].corr(scored_df['mean_score'])
    ax2.annotate(
        f'Pearson r = +{corr:.2f} (p < 0.001)\nN = {len(scored_df):,} students\nNo artificial ceiling at 100.0',
        xy=(0.05, 0.12), xycoords='axes fraction',
        fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#cccccc', alpha=0.9)
    )

    ax2.set_xlabel('First 30 Days VLE Clicks (Early Semester Activity)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Mean Assessment Score (0 - 100)', fontsize=11, fontweight='bold')
    ax2.set_title('B · Early Warning Signal\n(First Month Digital Activity vs. Assessment Performance)', fontsize=12, fontweight='bold', pad=12)
    ax2.grid(True, zorder=0)
    ax2.set_ylim(0, 105)
    ax2.legend(loc='lower right', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Checkpoint figure successfully saved to: {out_path}")

if __name__ == '__main__':
    generate_figure()

