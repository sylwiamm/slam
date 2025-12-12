"""
Plot SLAM performance metrics from CSV file.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import json


def add_stats_box(ax, stats_dict, position='left'):
    """
    Add a statistics box to an axis.

    Parameters:
    -----------
    ax : matplotlib axis
        The axis to add the box to
    stats_dict : dict
        Dictionary of label: value pairs to display
    position : str
        'left', 'right', 'top-left', 'top-right', 'bottom-left', 'bottom-right'
    """
    # Position coordinates (x, y) and alignment
    positions = {
        'left': (0.02, 0.98, 'top', 'left'),
        'right': (0.98, 0.98, 'top', 'right'),
        'top-left': (0.02, 0.98, 'top', 'left'),
        'top-right': (0.98, 0.98, 'top', 'right'),
        'bottom-left': (0.02, 0.02, 'bottom', 'left'),
        'bottom-right': (0.98, 0.02, 'bottom', 'right'),
    }

    x, y, va, ha = positions.get(position, positions['left'])

    # Format text
    text = '\n'.join([f'{label}: {value}' for label, value in stats_dict.items()])

    # Choose color based on content
    if 'Within' in text and any(key in stats_dict for key in ['Within 2σ', 'Within']):
        # Get the "Within" percentage for color selection
        within_val = next((float(v.replace('%', '')) for k, v in stats_dict.items()
                          if 'Within' in k and '%' in str(v)), 0)
        bgcolor = 'lightgreen' if within_val > 90 else 'lightyellow'
    else:
        bgcolor = 'wheat'

    ax.text(x, y, text,
            transform=ax.transAxes,
            verticalalignment=va,
            horizontalalignment=ha,
            bbox=dict(boxstyle='round', facecolor=bgcolor, alpha=0.5))


def plot_slam_metrics(csv_file='slam_metrics.csv'):
    """
    Create comprehensive plots of SLAM performance metrics.

    Parameters:
    -----------
    csv_file : str
        Name of the CSV file in logs/ directory
    """
    # Load data
    script_dir = Path(__file__).parent.parent
    filepath = script_dir / 'logs' / csv_file

    if not filepath.exists():
        print(f"Error: Metrics file not found at {filepath}")
        return

    df = pd.read_csv(filepath)

    # Find lap completion times (when lap count increases)
    lap_times = []
    if 'Laps Completed' in df.columns:
        lap_changes = df[df['Laps Completed'].diff() > 0]
        lap_times = lap_changes['Time (s)'].tolist()

    # Find loop closure times
    loop_closure_times = []
    if 'Loop Closures' in df.columns:
        closure_changes = df[df['Loop Closures'].diff() > 0]
        loop_closure_times = closure_changes['Time (s)'].tolist()

    # Helper function to add lap markers
    def add_lap_markers(ax):
        for lap_time in lap_times:
            ax.axvline(x=lap_time, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
        for closure_time in loop_closure_times:
            ax.axvline(x=closure_time, color='orange', linestyle=':', alpha=0.7, linewidth=2)

    # Create figure with subplots
    fig, axes = plt.subplots(4, 2, figsize=(15, 12))
    title = f'EKF-SLAM Performance Metrics'
    if len(lap_times) > 0:
        title += f' ({len(lap_times)} laps, {len(loop_closure_times)} loop closures)'
    fig.suptitle(title, fontsize=16, fontweight='bold')

    # 1. Position Error over time
    ax = axes[0, 0]
    ax.plot(df['Time (s)'], df['Position Error (m)'], 'b-', linewidth=2, label='Position Error')
    ax.fill_between(df['Time (s)'], 0, df['Position Error (m)'], alpha=0.3)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (m)')
    ax.set_title('Position Error (Euclidean Distance)')
    ax.grid(True, alpha=0.3)
    add_lap_markers(ax)
    ax.legend(loc='upper right')

    # Add statistics
    mean_error = df['Position Error (m)'].mean()
    max_error = df['Position Error (m)'].max()
    final_error = df['Position Error (m)'].iloc[-1]
    add_stats_box(ax, {
        'Mean': f'{mean_error:.2f}m',
        'Max': f'{max_error:.2f}m',
        'Final': f'{final_error:.2f}m'
    }, position='top-left')

    # 2. X and Y Errors
    ax = axes[0, 1]
    ax.plot(df['Time (s)'], df['X Error (m)'], 'r-', linewidth=2, label='X Error', alpha=0.7)
    ax.plot(df['Time (s)'], df['Y Error (m)'], 'g-', linewidth=2, label='Y Error', alpha=0.7)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (m)')
    ax.set_title('X and Y Position Errors')
    ax.grid(True, alpha=0.3)
    add_lap_markers(ax)
    ax.legend()

    # 3. Heading Error
    ax = axes[1, 0]
    ax.plot(df['Time (s)'], df['Theta Error (deg)'], 'purple', linewidth=2)
    ax.fill_between(df['Time (s)'], 0, df['Theta Error (deg)'], alpha=0.3, color='purple')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (degrees)')
    ax.set_title('Heading Error')
    ax.grid(True, alpha=0.3)
    add_lap_markers(ax)

    mean_theta_error = df['Theta Error (deg)'].abs().mean()
    max_theta_error = df['Theta Error (deg)'].abs().max()
    add_stats_box(ax, {
        'Mean': f'{mean_theta_error:.2f}°',
        'Max': f'{max_theta_error:.2f}°'
    }, position='top-left')

    # 4. Uncertainty over time
    ax = axes[1, 1]
    ax.plot(df['Time (s)'], df['Uncertainty X (m)'], 'r--', linewidth=2, label='σ_x', alpha=0.7)
    ax.plot(df['Time (s)'], df['Uncertainty Y (m)'], 'g--', linewidth=2, label='σ_y', alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Uncertainty (m)')
    ax.set_title('Position Uncertainty (1-sigma)')
    ax.grid(True, alpha=0.3)
    add_lap_markers(ax)
    ax.legend()

    # 5. Landmarks
    ax = axes[2, 0]
    ax.plot(df['Time (s)'], df['Landmarks Mapped'], 'b-', linewidth=2, label='Mapped')
    ax.plot(df['Time (s)'], df['Landmarks Detected'], 'orange', linewidth=1.5, alpha=0.7, label='Detected')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Count')
    ax.set_title('Landmark Statistics')
    ax.grid(True, alpha=0.3)
    add_lap_markers(ax)
    ax.legend()

    # 6. Error vs Uncertainty (Consistency Check)
    ax = axes[2, 1]
    ax.plot(df['Time (s)'], df['Position Error (m)'], 'b-', linewidth=2, label='Position Error')

    # Plot 1-sigma, 2-sigma, 3-sigma bounds
    avg_uncertainty = (df['Uncertainty X (m)'] + df['Uncertainty Y (m)']) / 2
    ax.plot(df['Time (s)'], avg_uncertainty, 'g--', linewidth=1.5, label='1σ bound', alpha=0.7)
    ax.plot(df['Time (s)'], 2 * avg_uncertainty, 'y--', linewidth=1.5, label='2σ bound', alpha=0.7)
    ax.plot(df['Time (s)'], 3 * avg_uncertainty, 'r--', linewidth=1.5, label='3σ bound', alpha=0.7)

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error / Uncertainty (m)')
    ax.set_title('Filter Consistency (Error vs Uncertainty)')
    ax.grid(True, alpha=0.3)
    add_lap_markers(ax)
    ax.legend(loc='upper right')

    # Calculate percentages
    errors = df['Position Error (m)']
    underconfident = (errors <= avg_uncertainty).sum() / len(errors) * 100
    within_2sigma = ((errors > avg_uncertainty) & (errors <= 2 * avg_uncertainty)).sum() / len(errors) * 100
    overconfident = (errors > 2 * avg_uncertainty).sum() / len(errors) * 100

    # Add single box with all metrics
    add_stats_box(ax, {
        '<1σ': f'{underconfident:.1f}%',
        '1-2σ': f'{within_2sigma:.1f}%',
        '>2σ': f'{overconfident:.1f}%'
    }, position='left')

    # 7. NEES plot
    ax_nees = axes[3, 0]
    ax_nees.plot(df['Time (s)'], df['NEES'], 'b-', linewidth=2, label='NEES')

    chi2_low = 0.216  # chi2 lower bound for 3 DOF, 95% confidence
    chi2_high = 9.35  # chi2 upper bound for 3 DOF, 95% confidence
    ax_nees.axhline(chi2_low, color='g', linestyle='--', label='95% lower bound')
    ax_nees.axhline(chi2_high, color='r', linestyle='--', label='95% upper bound')

    # Percentages
    nees_vals = df['NEES']
    nees_under = (nees_vals < chi2_low).sum() / len(nees_vals) * 100
    nees_within = ((nees_vals >= chi2_low) & (nees_vals <= chi2_high)).sum() / len(nees_vals) * 100
    nees_over = (nees_vals > chi2_high).sum() / len(nees_vals) * 100

    ax_nees.set_title('NEES (State Consistency)')
    ax_nees.set_xlabel('Time (s)')
    ax_nees.set_ylabel('NEES Value')
    ax_nees.grid(True, alpha=0.3)
    add_lap_markers(ax_nees)
    ax_nees.legend(loc='upper right')

    # Add single box with all metrics
    add_stats_box(ax_nees, {
        '<Low': f'{nees_under:.1f}%',
        'Within': f'{nees_within:.1f}%',
        '>High': f'{nees_over:.1f}%'
    }, position='left')

    # 8. NIS plot
    ax_nis = axes[3, 1]
    ax_nis.plot(df['Time (s)'], df['NIS Mean'], 'purple', linewidth=2, label='NIS Mean')

    # Chi-square bounds for measurement dimension (2 DOF)
    chi2_low_nis = 0.102
    chi2_high_nis = 7.82
    ax_nis.axhline(chi2_low_nis, color='g', linestyle='--', label='95% lower bound')
    ax_nis.axhline(chi2_high_nis, color='r', linestyle='--', label='95% upper bound')

    # Percentages
    df['NIS Vals'] = df['NIS Vals'].apply(json.loads)
    all_nis = np.array([nis for timestep_vals in df['NIS Vals'] for nis in timestep_vals])
    nis_under = (all_nis < chi2_low_nis).sum() / len(all_nis) * 100
    nis_within = ((all_nis >= chi2_low_nis) & (all_nis <= chi2_high_nis)).sum() / len(all_nis) * 100
    nis_over = (all_nis > chi2_high_nis).sum() / len(all_nis) * 100

    ax_nis.set_title('NIS (Innovation Consistency)')
    ax_nis.set_xlabel('Time (s)')
    ax_nis.set_ylabel('NIS Value')
    ax_nis.grid(True, alpha=0.3)
    add_lap_markers(ax_nis)
    ax_nis.legend(loc='upper right')

    # Add single box with all metrics
    add_stats_box(ax_nis, {
        '<Low': f'{nis_under:.1f}%',
        'Within': f'{nis_within:.1f}%',
        '>High': f'{nis_over:.1f}%'
    }, position='left')

    plt.tight_layout()

    # Save figure
    output_path = script_dir / 'logs' / 'slam_metrics_plot.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")

    # Show plot
    plt.show()

    # Print summary statistics
    print("\n" + "="*60)
    print("SLAM PERFORMANCE SUMMARY")
    print("="*60)
    print(f"Duration: {df['Time (s)'].iloc[-1]:.1f}s")
    print(f"\nPosition Error:")
    print(f"  Mean:  {df['Position Error (m)'].mean():.3f}m")
    print(f"  Max:   {df['Position Error (m)'].max():.3f}m")
    print(f"  Final: {df['Position Error (m)'].iloc[-1]:.3f}m")
    print(f"\nHeading Error:")
    print(f"  Mean:  {df['Theta Error (deg)'].abs().mean():.2f}°")
    print(f"  Max:   {df['Theta Error (deg)'].abs().max():.2f}°")
    print(f"  Final: {abs(df['Theta Error (deg)'].iloc[-1]):.2f}°")
    print(f"\nLandmarks:")
    print(f"  Total Mapped: {df['Landmarks Mapped'].iloc[-1]}")
    print(f"  Avg Detected: {df['Landmarks Detected'].mean():.1f}")
    print(f"\nFilter Consistency:")
    print(f"  Less than 2σ: {(within_2sigma+underconfident):.1f}%")
    print("="*60)


if __name__ == "__main__":
    import sys

    # Allow specifying CSV file as command line argument
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        csv_file = 'slam_metrics.csv'

    plot_slam_metrics(csv_file)