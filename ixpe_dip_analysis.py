#!/usr/bin/env python3
"""
Enhanced IXPE Dip Identification for 4U 1916-053

This script is specifically designed for IXPE data analysis and provides
more robust handling of IXPE-specific data formats.

Key improvements over the basic version:
- Better handling of IXPE event file structure
- Support for multiple time columns (TIME, MJD, MET)
- More sophisticated dip detection with multiple methods
- Better visualization with interactive exploration options
- Support for using cleaned event files

Usage:
    python ixpe_dip_analysis.py --files ixpe05003299_det*.fits.gz
    python ixpe_dip_analysis.py --help
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

try:
    from astropy.io import fits
    from astropy.time import Time
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False

class IXPEDipAnalyzer:
    """
    Enhanced analyzer for IXPE data with better dip detection.
    """
    
    def __init__(self, period_minutes=50.0, dip_fraction=1/3):
        """
        Initialize the dip analyzer.
        """
        self.period = period_minutes * 60.0  # Convert to seconds
        self.dip_fraction = dip_fraction
        self.dip_duration = self.period * dip_fraction
        
        # Data storage
        self.time_data = []
        self.detector_files = []
        self.detector_ids = []
        
        # Results
        self.dip_start_phase = None
        self.dip_duration_estimate = None
        self.good_time_intervals = {'dip': [], 'non_dip': []}
        
        # Analysis parameters
        self.bin_size = 10.0
        self.min_count_rate = 0.0  # Allow zero rates for low count data
        self.n_phase_bins = 100  # More phase bins for better resolution
        self.time_column = 'TIME'
        
    def load_ixpe_files(self, file_paths):
        """
        Load IXPE event files with proper handling of IXPE structure.
        """
        if not ASTROPY_AVAILABLE:
            raise ImportError("astropy is required. Install with: pip install astropy")
            
        self.detector_files = file_paths
        all_times = []
        
        print(f"Loading {len(file_paths)} IXPE files...")
        
        for file_path in file_paths:
            print(f"  Processing {file_path}...")
            try:
                with fits.open(file_path) as hdul:
                    # Find the EVENTS extension
                    events_ext = None
                    for ext in hdul:
                        if ext.name and 'EVENTS' in ext.name.upper():
                            events_ext = ext
                            break
                    
                    if events_ext is None:
                        # Try PRIMARY or first extension with data
                        if len(hdul) > 1 and len(hdul[1].data) > 0:
                            events_ext = hdul[1]
                        elif len(hdul) > 0 and len(hdul[0].data) > 0:
                            events_ext = hdul[0]
                    
                    if events_ext is None:
                        print(f"    Warning: No event data found in {file_path}")
                        continue
                    
                    # Extract detector ID if available
                    det_id = 'unknown'
                    if 'DETECTOR' in [col.name for col in events_ext.columns]:
                        det_id = str(events_ext.data['DETECTOR'][0])
                    elif 'DET' in [col.name for col in events_ext.columns]:
                        det_id = str(events_ext.data['DET'][0])
                    self.detector_ids.append(det_id)
                    
                    # Find time column - try multiple possibilities
                    time_col = None
                    time_col_names = ['TIME', 'MJD', 'MET', 'TSTART', 'STOP', 'TIMEDEL']
                    
                    for colname in time_col_names:
                        if colname in [c.name for c in events_ext.columns]:
                            time_col = colname
                            break
                    
                    if time_col is None:
                        print(f"    Warning: No time column found in {file_path}")
                        continue
                    
                    # Extract time data
                    times = events_ext.data[time_col]
                    
                    # Handle multi-dimensional time columns
                    if hasattr(times, 'shape') and len(times.shape) > 1:
                        # Take the first column if it's multi-dimensional
                        times = times[:, 0]
                    
                    # Convert to numpy array and filter
                    times = np.array(times, dtype=float)
                    valid_mask = np.isfinite(times) & (times > 0)
                    times = times[valid_mask]
                    
                    all_times.extend(times)
                    print(f"    Found {len(times)} valid events")
                    
            except Exception as e:
                print(f"    Error processing {file_path}: {e}")
                continue
        
        if len(all_times) == 0:
            raise ValueError("No valid time data found in any FITS file.")
            
        # Sort all times
        all_times = np.array(all_times)
        all_times.sort()
        
        self.time_data = all_times
        print(f"  Total: {len(all_times)} events across {len(file_paths)} files")
        print(f"  Time range: {all_times[0]:.2f} to {all_times[-1]:.2f}")
        print(f"  Duration: {(all_times[-1] - all_times[0])/60:.1f} minutes")
        
    def create_light_curve(self, bin_size=None):
        """
        Create light curve with configurable binning.
        """
        if bin_size is None:
            bin_size = self.bin_size
            
        if len(self.time_data) == 0:
            raise ValueError("No time data loaded.")
            
        time_min, time_max = self.time_data[0], self.time_data[-1]
        n_bins = int(np.ceil((time_max - time_min) / bin_size))
        
        counts, bin_edges = np.histogram(self.time_data, bins=n_bins, range=(time_min, time_max))
        time_bins = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        count_rates = counts / bin_size
        
        return time_bins, counts, count_rates
    
    def fold_light_curve(self, time_bins, count_rates, period=None, n_phase_bins=None):
        """
        Fold light curve with the given period.
        """
        if period is None:
            period = self.period
        if n_phase_bins is None:
            n_phase_bins = self.n_phase_bins
            
        # Calculate phases relative to first time
        t0 = time_bins[0]
        phases = ((time_bins - t0) % period) / period
        
        # Create phase bins
        phase_bins = np.linspace(0, 1, n_phase_bins + 1)
        phase_centers = (phase_bins[:-1] + phase_bins[1:]) / 2.0
        
        # Bin the folded data
        folded_counts, _ = np.histogram(phases, bins=phase_bins, weights=count_rates)
        norm, _ = np.histogram(phases, bins=phase_bins)
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            folded_rates = np.where(norm > 0, folded_counts / norm, 0)
        
        return phase_centers, folded_rates, phase_bins
    
    def detect_dips_advanced(self, phase_centers, folded_rates, phase_bins=None):
        """
        Advanced dip detection with multiple methods.
        """
        if phase_bins is None:
            phase_bins = np.linspace(0, 1, len(phase_centers) + 1)
            
        # Method 1: Threshold-based detection
        avg_rate = np.mean(folded_rates)
        if avg_rate <= 0:
            avg_rate = np.median(folded_rates[folded_rates > 0])
            if avg_rate <= 0:
                raise ValueError("Cannot determine average count rate.")
        
        normalized_rates = folded_rates / avg_rate
        min_rate = np.min(normalized_rates)
        max_rate = np.max(normalized_rates)
        
        # Method 2: Find the deepest dip and estimate its properties
        min_idx = np.argmin(normalized_rates)
        dip_center = phase_centers[min_idx]
        
        # Find the width at half minimum
        half_min = (min_rate + max_rate) / 2
        below_half_min = normalized_rates < half_min
        
        if np.sum(below_half_min) > 0:
            dip_phases = phase_centers[below_half_min]
            dip_start = np.min(dip_phases)
            dip_end = np.max(dip_phases)
            
            # Handle wrapping
            if dip_end < dip_start:
                dip_duration = (1 - dip_start) + dip_end
                dip_start_centered = dip_end
            else:
                dip_duration = dip_end - dip_start
                dip_start_centered = dip_start
        else:
            # Fallback: use expected dip fraction
            dip_start_centered = dip_center - self.dip_fraction / 2
            dip_end = dip_center + self.dip_fraction / 2
            dip_duration = self.dip_fraction
            
            if dip_start_centered < 0:
                dip_start_centered += 1
                dip_end += 1
            elif dip_end > 1:
                dip_start_centered -= 1
                dip_end -= 1
        
        # Method 3: Iterative threshold to match expected dip fraction
        best_threshold = None
        best_dip_fraction = None
        best_range = None
        
        for threshold_frac in np.linspace(0.1, 0.9, 50):
            threshold = min_rate + threshold_frac * (max_rate - min_rate)
            dip_mask = normalized_rates < threshold
            
            if np.sum(dip_mask) == 0:
                continue
                
            dip_phases = phase_centers[dip_mask]
            dip_start = np.min(dip_phases)
            dip_end = np.max(dip_phases)
            
            if dip_end < dip_start:
                current_dip_fraction = (1 - dip_start) + dip_end
            else:
                current_dip_fraction = dip_end - dip_start
            
            # Check if this is close to our expected dip fraction
            if (abs(current_dip_fraction - self.dip_fraction) < 0.05 or
                abs(current_dip_fraction - (1 - self.dip_fraction)) < 0.05):
                
                if (best_dip_fraction is None or 
                    abs(current_dip_fraction - self.dip_fraction) < abs(best_dip_fraction - self.dip_fraction)):
                    best_threshold = threshold
                    best_dip_fraction = current_dip_fraction
                    best_range = (dip_start, dip_end)
        
        # Use the best method result
        if best_range is not None:
            dip_start, dip_end = best_range
            dip_duration = best_dip_fraction
        else:
            # Use the half-minimum method
            dip_start = dip_start_centered
            dip_end = dip_start + dip_duration
            if dip_end > 1:
                dip_end -= 1
        
        # Ensure dip duration is positive
        if dip_end < dip_start:
            dip_duration = (1 - dip_start) + dip_end
        else:
            dip_duration = dip_end - dip_start
        
        return {
            'dip_start_phase': dip_start,
            'dip_end_phase': dip_end,
            'dip_duration': dip_duration,
            'dip_fraction': dip_duration,  # Actual detected fraction
            'threshold': best_threshold if best_threshold else (min_rate + max_rate) / 2,
            'normalized_rates': normalized_rates,
            'phases': phase_centers,
            'min_rate': min_rate,
            'max_rate': max_rate,
            'avg_rate': avg_rate
        }
    
    def create_good_time_intervals(self, time_bins, detection_results):
        """
        Create GTIs for dip and non-dip phases.
        """
        dip_start_phase = detection_results['dip_start_phase']
        dip_end_phase = detection_results['dip_end_phase']
        period = self.period
        t0 = time_bins[0]
        
        # Handle phase wrapping
        if dip_end_phase < dip_start_phase:
            dip_phase_ranges = [(dip_start_phase, 1.0), (0.0, dip_end_phase)]
        else:
            dip_phase_ranges = [(dip_start_phase, dip_end_phase)]
        
        # Classify each time bin
        dip_times = []
        non_dip_times = []
        
        for time_val in time_bins:
            phase = ((time_val - t0) % period) / period
            in_dip = False
            
            for start_phase, end_phase in dip_phase_ranges:
                if start_phase <= end_phase:
                    if start_phase <= phase <= end_phase:
                        in_dip = True
                        break
                else:
                    if phase >= start_phase or phase <= end_phase:
                        in_dip = True
                        break
            
            if in_dip:
                dip_times.append(time_val)
            else:
                non_dip_times.append(time_val)
        
        # Create continuous intervals
        dip_gtis = self._create_continuous_intervals(dip_times, time_bins)
        non_dip_gtis = self._create_continuous_intervals(non_dip_times, time_bins)
        
        return {
            'dip': dip_gtis,
            'non_dip': non_dip_gtis,
            'dip_phase_range': (dip_start_phase, dip_end_phase)
        }
    
    def _create_continuous_intervals(self, selected_times, all_times):
        """
        Create continuous intervals from selected time bins.
        """
        if len(selected_times) == 0:
            return []
            
        # Find indices of selected times
        selected_indices = []
        for t in selected_times:
            idx = np.where(np.abs(all_times - t) < 1e-6)[0]
            if len(idx) > 0:
                selected_indices.append(idx[0])
        
        if len(selected_indices) == 0:
            return []
            
        selected_indices = np.sort(selected_indices)
        
        # Find continuous ranges
        intervals = []
        start_idx = selected_indices[0]
        
        for i in range(1, len(selected_indices)):
            if selected_indices[i] != selected_indices[i-1] + 1:
                start_time = all_times[start_idx]
                end_time = all_times[selected_indices[i-1]] + self.bin_size
                intervals.append((start_time, end_time))
                start_idx = selected_indices[i]
        
        # Add last interval
        start_time = all_times[start_idx]
        end_time = all_times[selected_indices[-1]] + self.bin_size
        intervals.append((start_time, end_time))
        
        return intervals
    
    def analyze(self, file_paths):
        """
        Complete analysis pipeline.
        """
        # Load data
        self.load_ixpe_files(file_paths)
        
        # Create light curve
        time_bins, counts, count_rates = self.create_light_curve()
        
        # Fold light curve
        phase_centers, folded_rates, phase_bins = self.fold_light_curve(
            time_bins, count_rates
        )
        
        # Detect dips
        detection_results = self.detect_dips_advanced(phase_centers, folded_rates, phase_bins)
        
        # Create GTIs
        gti_results = self.create_good_time_intervals(time_bins, detection_results)
        
        # Store results
        self.dip_start_phase = detection_results['dip_start_phase']
        self.dip_duration_estimate = detection_results['dip_duration']
        self.good_time_intervals = gti_results
        
        return {
            'time_bins': time_bins,
            'count_rates': count_rates,
            'phase_centers': phase_centers,
            'folded_rates': folded_rates,
            'detection_results': detection_results,
            'good_time_intervals': gti_results,
            'period': self.period,
            'dip_start_phase': self.dip_start_phase,
            'dip_duration': self.dip_duration_estimate
        }
    
    def plot_results(self, results, output_prefix='dip_analysis'):
        """
        Create comprehensive diagnostic plots.
        """
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: Original light curve
        ax1 = plt.subplot(2, 2, 1)
        time_bins = results['time_bins']
        count_rates = results['count_rates']
        
        ax1.plot(time_bins, count_rates, 'b-', alpha=0.7, linewidth=1)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Count Rate (counts/s)')
        ax1.set_title('Original Light Curve')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Folded light curve
        ax2 = plt.subplot(2, 2, 2)
        phase_centers = results['phase_centers']
        folded_rates = results['folded_rates']
        
        ax2.plot(phase_centers, folded_rates, 'r-', alpha=0.7, linewidth=2)
        ax2.set_xlabel('Phase')
        ax2.set_ylabel('Folded Count Rate (counts/s)')
        ax2.set_title(f'Folded Light Curve (Period: {self.period/60:.1f} min)')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Normalized with dip detection
        ax3 = plt.subplot(2, 2, 3)
        detection_results = results['detection_results']
        normalized_rates = detection_results['normalized_rates']
        phases = detection_results['phases']
        threshold = detection_results['threshold']
        dip_start = detection_results['dip_start_phase']
        dip_end = detection_results['dip_end_phase']
        
        ax3.plot(phases, normalized_rates, 'g-', alpha=0.7, linewidth=2, label='Normalized Rate')
        ax3.axhline(y=threshold, color='k', linestyle='--', alpha=0.7, 
                   label=f'Threshold: {threshold:.3f}')
        ax3.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5, label='Average')
        
        # Mark dip region
        dip_phases = []
        dip_rates = []
        for i, phase in enumerate(phases):
            if dip_start <= dip_end:
                if dip_start <= phase <= dip_end:
                    dip_phases.append(phase)
                    dip_rates.append(normalized_rates[i])
            else:
                if phase >= dip_start or phase <= dip_end:
                    dip_phases.append(phase)
                    dip_rates.append(normalized_rates[i])
        
        if len(dip_phases) > 0:
            ax3.fill_between(dip_phases, dip_rates, alpha=0.3, color='red', label='Dip Region')
        
        ax3.set_xlabel('Phase')
        ax3.set_ylabel('Normalized Count Rate')
        ax3.set_title(f'Dip Detection (Start: {dip_start:.3f}, End: {dip_end:.3f}, Duration: {detection_results["dip_duration"]:.3f})')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: GTI visualization
        ax4 = plt.subplot(2, 2, 4)
        ax4.plot(time_bins, count_rates, 'b-', alpha=0.7, linewidth=1)
        
        gti_results = results['good_time_intervals']
        
        # Mark dip intervals
        for i, (start, end) in enumerate(gti_results['dip']):
            color = 'red'
            alpha = 0.3
            label = 'Dip' if i == 0 else ""
            ax4.axvspan(start, end, color=color, alpha=alpha, label=label)
        
        # Mark non-dip intervals
        for i, (start, end) in enumerate(gti_results['non_dip']):
            color = 'green'
            alpha = 0.3
            label = 'Non-Dip' if i == 0 else ""
            ax4.axvspan(start, end, color=color, alpha=alpha, label=label)
        
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('Count Rate (counts/s)')
        ax4.set_title('Good Time Intervals')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plots
        plt.savefig(f'{output_prefix}_plots.png', dpi=150, bbox_inches='tight')
        plt.savefig(f'{output_prefix}_plots.pdf', dpi=150, bbox_inches='tight')
        
        print(f"Plots saved to {output_prefix}_plots.png and {output_prefix}_plots.pdf")
        
        return fig
    
    def save_results(self, results, output_prefix='dip_analysis'):
        """
        Save analysis results to files.
        """
        detection_results = results['detection_results']
        gti_results = results['good_time_intervals']
        
        # Save detection results
        with open(f'{output_prefix}_results.txt', 'w') as f:
            f.write("IXPE Dip Detection Results\n")
            f.write("=" * 60 + "\n")
            f.write(f"Analysis Date: {Time.now().iso}\n")
            f.write(f"Input Files: {', '.join(self.detector_files)}\n")
            f.write(f"Detectors: {', '.join(self.detector_ids)}\n")
            f.write(f"Period: {self.period/60:.1f} minutes ({self.period:.1f} seconds)\n")
            f.write(f"Expected Dip Fraction: {self.dip_fraction:.3f}\n")
            f.write(f"Bin Size: {self.bin_size:.1f} seconds\n")
            f.write(f"Phase Bins: {self.n_phase_bins}\n")
            f.write("\nDetection Results:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Dip Start Phase: {detection_results['dip_start_phase']:.6f}\n")
            f.write(f"Dip End Phase: {detection_results['dip_end_phase']:.6f}\n")
            f.write(f"Dip Duration (phase units): {detection_results['dip_duration']:.6f}\n")
            f.write(f"Dip Fraction: {detection_results['dip_fraction']:.6f}\n")
            f.write(f"Detection Threshold: {detection_results['threshold']:.6f}\n")
            f.write(f"Min Normalized Rate: {detection_results['min_rate']:.6f}\n")
            f.write(f"Max Normalized Rate: {detection_results['max_rate']:.6f}\n")
            f.write(f"Average Rate: {detection_results['avg_rate']:.6f}\n")
            
            f.write("\nGood Time Intervals:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Dip Phase Range: {gti_results['dip_phase_range']}\n")
            
            total_dip_time = sum(end - start for start, end in gti_results['dip'])
            total_non_dip_time = sum(end - start for start, end in gti_results['non_dip'])
            total_time = results['time_bins'][-1] - results['time_bins'][0]
            
            f.write(f"\nTotal Observation Time: {total_time:.1f} s ({total_time/60:.1f} min)\n")
            f.write(f"Total Dip Time: {total_dip_time:.1f} s ({total_dip_time/60:.1f} min, {100*total_dip_time/total_time:.1f}%)\n")
            f.write(f"Total Non-Dip Time: {total_non_dip_time:.1f} s ({total_non_dip_time/60:.1f} min, {100*total_non_dip_time/total_time:.1f}%)\n")
            
            f.write(f"\nDip GTIs ({len(gti_results['dip'])} intervals):\n")
            for i, (start, end) in enumerate(gti_results['dip']):
                duration = end - start
                f.write(f"  {i+1}: {start:.6f} - {end:.6f} s (duration: {duration:.1f} s, {duration/60:.1f} min)\n")
            
            f.write(f"\nNon-Dip GTIs ({len(gti_results['non_dip'])} intervals):\n")
            for i, (start, end) in enumerate(gti_results['non_dip']):
                duration = end - start
                f.write(f"  {i+1}: {start:.6f} - {end:.6f} s (duration: {duration:.1f} s, {duration/60:.1f} min)\n")
        
        print(f"Results saved to {output_prefix}_results.txt")
        
        # Save GTI files
        with open(f'{output_prefix}_dip_gtis.txt', 'w') as f:
            f.write("# IXPE Dip Good Time Intervals\n")
            f.write("# Format: Start_Time_Seconds  End_Time_Seconds\n")
            f.write("# Generated by ixpe_dip_analysis.py\n")
            f.write(f"# Period: {self.period/60:.1f} min, Dip Phase: {detection_results['dip_start_phase']:.4f}-{detection_results['dip_end_phase']:.4f}\n")
            f.write("# Start (s)  End (s)\n")
            for start, end in gti_results['dip']:
                f.write(f"{start:.6f}  {end:.6f}\n")
        
        with open(f'{output_prefix}_non_dip_gtis.txt', 'w') as f:
            f.write("# IXPE Non-Dip Good Time Intervals\n")
            f.write("# Format: Start_Time_Seconds  End_Time_Seconds\n")
            f.write("# Generated by ixpe_dip_analysis.py\n")
            f.write(f"# Period: {self.period/60:.1f} min, Dip Phase: {detection_results['dip_start_phase']:.4f}-{detection_results['dip_end_phase']:.4f}\n")
            f.write("# Start (s)  End (s)\n")
            for start, end in gti_results['non_dip']:
                f.write(f"{start:.6f}  {end:.6f}\n")
        
        print(f"GTI files saved to {output_prefix}_dip_gtis.txt and {output_prefix}_non_dip_gtis.txt")

def main():
    """
    Main function.
    """
    parser = argparse.ArgumentParser(
        description='IXPE Dip Identification for 4U 1916-053',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ixpe_dip_analysis.py --files ixpe05003299_det*.fits.gz
  python ixpe_dip_analysis.py --files *.fits.gz --period 48.5 --dip-fraction 0.35
  python ixpe_dip_analysis.py --files data/*.fits.gz --bin-size 15 --n-phase-bins 100 --output my_analysis
        """
    )
    
    parser.add_argument('--files', nargs='+', required=True, 
                        help='IXPE FITS files to analyze')
    parser.add_argument('--period', type=float, default=50.0,
                        help='Orbital period in minutes (default: 50.0)')
    parser.add_argument('--dip-fraction', type=float, default=1/3,
                        help='Expected fraction of period in dip (default: 1/3)')
    parser.add_argument('--bin-size', type=float, default=10.0,
                        help='Bin size for light curve in seconds (default: 10.0)')
    parser.add_argument('--n-phase-bins', type=int, default=100,
                        help='Number of phase bins for folding (default: 100)')
    parser.add_argument('--time-column', type=str, default='TIME',
                        help='Time column name (default: TIME)')
    parser.add_argument('--output', type=str, default='dip_analysis',
                        help='Output file prefix (default: dip_analysis)')
    
    args = parser.parse_args()
    
    # Check files
    import os
    import sys
    missing_files = [f for f in args.files if not os.path.exists(f)]
    if missing_files:
        print(f"Error: Files not found: {', '.join(missing_files)}")
        sys.exit(1)
    
    print("IXPE Dip Identification Analysis")
    print("=" * 60)
    print(f"Input files: {', '.join(args.files)}")
    print(f"Period: {args.period} minutes")
    print(f"Dip fraction: {args.dip_fraction}")
    print(f"Bin size: {args.bin_size} seconds")
    print(f"Phase bins: {args.n_phase_bins}")
    print(f"Output prefix: {args.output}")
    print()
    
    # Create analyzer
    analyzer = IXPEDipAnalyzer(
        period_minutes=args.period,
        dip_fraction=args.dip_fraction
    )
    
    # Set parameters
    analyzer.bin_size = args.bin_size
    analyzer.time_column = args.time_column
    analyzer.n_phase_bins = args.n_phase_bins
    
    # Run analysis
    try:
        results = analyzer.analyze(args.files)
        
        # Print summary
        print("Analysis Results:")
        print("-" * 40)
        detection_results = results['detection_results']
        print(f"Dip Start Phase: {detection_results['dip_start_phase']:.6f}")
        print(f"Dip End Phase: {detection_results['dip_end_phase']:.6f}")
        print(f"Dip Duration (phase): {detection_results['dip_duration']:.6f}")
        print(f"Detected Dip Fraction: {detection_results['dip_fraction']:.6f}")
        print(f"Detection Threshold: {detection_results['threshold']:.6f}")
        
        gti_results = results['good_time_intervals']
        total_dip_time = sum(end - start for start, end in gti_results['dip'])
        total_non_dip_time = sum(end - start for start, end in gti_results['non_dip'])
        total_time = results['time_bins'][-1] - results['time_bins'][0]
        
        print(f"\nGood Time Intervals:")
        print(f"  Total observation time: {total_time:.1f} s ({total_time/60:.1f} min)")
        print(f"  Total dip time: {total_dip_time:.1f} s ({100*total_dip_time/total_time:.1f}%)")
        print(f"  Total non-dip time: {total_non_dip_time:.1f} s ({100*total_non_dip_time/total_time:.1f}%)")
        print(f"  Dip intervals: {len(gti_results['dip'])}")
        print(f"  Non-dip intervals: {len(gti_results['non_dip'])}")
        
        # Create plots
        analyzer.plot_results(results, args.output)
        
        # Save results
        analyzer.save_results(results, args.output)
        
        print(f"\nAnalysis complete! Results saved with prefix '{args.output}'")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()