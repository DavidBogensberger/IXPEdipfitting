#!/usr/bin/env python3
"""
IXPE Dip Identification Algorithm for 4U 1916-053

This script analyzes IXPE event data to identify dips in the light curve
of the X-ray binary source 4U 1916-053. It uses period folding and 
statistical analysis to detect dips with low count rates.

Usage:
    python dip_identification.py --files file1.fits.gz file2.fits.gz file3.fits.gz
    python dip_identification.py --help

Author: Vibe Code for David Bogensberger
Date: 2024
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

# Try to import astropy first, fall back to other options
try:
    from astropy.io import fits
    from astropy.time import Time
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False
    try:
        import pyfits as fits
        ASTROPY_AVAILABLE = True
    except ImportError:
        try:
            from astropy.io import fits
            ASTROPY_AVAILABLE = True
        except ImportError:
            ASTROPY_AVAILABLE = False

class IXPEDipAnalyzer:
    """
    Main class for analyzing IXPE data and identifying dips.
    """
    
    def __init__(self, period_minutes=50.0, dip_fraction=1/3):
        """
        Initialize the dip analyzer.
        
        Parameters
        ----------
        period_minutes : float
            Orbital period in minutes (default: 50.0)
        dip_fraction : float
            Fraction of period spent in dip (default: 1/3)
        """
        self.period = period_minutes * 60.0  # Convert to seconds
        self.dip_fraction = dip_fraction
        self.dip_duration = self.period * dip_fraction
        
        # Data storage
        self.time_data = []
        self.count_data = []
        self.detector_files = []
        
        # Results
        self.dip_start_phase = None
        self.dip_duration_estimate = None
        self.good_time_intervals = {
            'dip': [],
            'non_dip': []
        }
        
        # Analysis parameters
        self.time_column = 'TIME'
        self.bin_size = 10.0  # seconds for light curve binning
        self.min_count_rate = 0.1  # minimum count rate threshold
        
    def load_fits_files(self, file_paths):
        """
        Load and extract time and count data from IXPE FITS files.
        
        Parameters
        ----------
        file_paths : list
            List of paths to FITS files
        """
        if not ASTROPY_AVAILABLE:
            raise ImportError("No FITS library available. Please install astropy or pyfits.")
            
        self.detector_files = file_paths
        all_times = []
        all_counts = []
        
        print(f"Loading {len(file_paths)} FITS files...")
        
        for i, file_path in enumerate(file_paths):
            print(f"  Processing {file_path}...")
            try:
                with fits.open(file_path) as hdul:
                    # Find the event data extension
                    event_ext = None
                    for ext in hdul:
                        if ext.name and 'EVENTS' in ext.name.upper():
                            event_ext = ext
                            break
                    
                    if event_ext is None:
                        # Try the first extension with data
                        for ext in hdul[1:]:
                            if len(ext.data) > 0:
                                event_ext = ext
                                break
                    
                    if event_ext is None:
                        print(f"    Warning: No event data found in {file_path}")
                        continue
                    
                    # Extract time data
                    time_col = None
                    for col in event_ext.columns:
                        if self.time_column in col.name.upper():
                            time_col = col.name
                            break
                    
                    if time_col is None:
                        # Try common time column names
                        for colname in ['TIME', 'MJD', 'MET', 'TSTART', 'STOP']:
                            if colname in [c.name for c in event_ext.columns]:
                                time_col = colname
                                break
                    
                    if time_col is None:
                        print(f"    Warning: No time column found in {file_path}")
                        continue
                    
                    times = event_ext.data[time_col]
                    
                    # For IXPE, we might need to handle multiple columns
                    # If TIME is a multi-column, use the first one
                    if hasattr(times, 'shape') and len(times.shape) > 1:
                        times = times[:, 0]
                    
                    # Convert to numpy array
                    times = np.array(times, dtype=float)
                    
                    # Filter valid times
                    valid_mask = np.isfinite(times) & (times > 0)
                    times = times[valid_mask]
                    
                    all_times.extend(times)
                    
                    # For count data, we'll use event counts per bin
                    # For now, just store times - we'll bin them later
                    
            except Exception as e:
                print(f"    Error processing {file_path}: {e}")
                continue
        
        if len(all_times) == 0:
            raise ValueError("No valid time data found in any FITS file.")
            
        # Sort all times
        all_times = np.array(all_times)
        all_times.sort()
        
        self.time_data = all_times
        print(f"  Loaded {len(all_times)} events across {len(file_paths)} files")
        print(f"  Time range: {all_times[0]:.2f} to {all_times[-1]:.2f}")
        
    def create_light_curve(self, bin_size=None):
        """
        Create a light curve by binning the event times.
        
        Parameters
        ----------
        bin_size : float, optional
            Bin size in seconds. If None, uses self.bin_size
            
        Returns
        -------
        tuple : (time_bins, counts, count_rates)
            Binned time centers, counts per bin, and count rates
        """
        if bin_size is None:
            bin_size = self.bin_size
            
        if len(self.time_data) == 0:
            raise ValueError("No time data loaded. Call load_fits_files() first.")
            
        # Bin the times
        time_min, time_max = self.time_data[0], self.time_data[-1]
        n_bins = int(np.ceil((time_max - time_min) / bin_size))
        
        counts, bin_edges = np.histogram(self.time_data, bins=n_bins, range=(time_min, time_max))
        time_bins = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        
        # Calculate count rates (counts per second)
        count_rates = counts / bin_size
        
        # Apply minimum count rate threshold
        valid_mask = count_rates > self.min_count_rate
        
        return time_bins[valid_mask], counts[valid_mask], count_rates[valid_mask]
    
    def fold_light_curve(self, time_bins, count_rates, period=None):
        """
        Fold the light curve using the given period.
        
        Parameters
        ----------
        time_bins : array
            Time bin centers
        count_rates : array
            Count rates corresponding to time bins
        period : float, optional
            Period to fold with. If None, uses self.period
            
        Returns
        -------
        tuple : (phases, folded_rates, phase_bins)
            Phase values, folded count rates, and phase bin centers
        """
        if period is None:
            period = self.period
            
        # Calculate phases
        # Use the first time as reference
        t0 = time_bins[0]
        phases = ((time_bins - t0) % period) / period
        
        # Sort by phase
        sort_idx = np.argsort(phases)
        phases = phases[sort_idx]
        count_rates = count_rates[sort_idx]
        
        # Create phase bins
        n_phase_bins = 50  # Number of phase bins
        phase_bins = np.linspace(0, 1, n_phase_bins + 1)
        phase_centers = (phase_bins[:-1] + phase_bins[1:]) / 2.0
        
        # Bin the folded data
        folded_counts, _ = np.histogram(phases, bins=phase_bins, weights=count_rates)
        norm, _ = np.histogram(phases, bins=phase_bins)
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            folded_rates = np.where(norm > 0, folded_counts / norm, 0)
        
        return phase_centers, folded_rates, phase_bins
    
    def detect_dips(self, phase_centers, folded_rates, phase_bins=None):
        """
        Detect dips in the folded light curve.
        
        Parameters
        ----------
        phase_centers : array
            Phase bin centers
        folded_rates : array
            Folded count rates
        phase_bins : array, optional
            Phase bin edges
            
        Returns
        -------
        dict : Detection results including dip start phase and duration
        """
        if phase_bins is None:
            phase_bins = np.linspace(0, 1, len(phase_centers) + 1)
            
        # Normalize by average count rate
        avg_rate = np.mean(folded_rates)
        if avg_rate <= 0:
            raise ValueError("Average count rate is zero or negative.")
            
        normalized_rates = folded_rates / avg_rate
        
        # Find the minimum normalized rate (deepest dip)
        min_rate = np.min(normalized_rates)
        
        # Estimate dip threshold - we'll use a fraction of the way from min to max
        # This helps separate dip from continuum
        max_rate = np.max(normalized_rates)
        
        # Use a threshold that's partway between min and max
        # We'll try different thresholds and pick the best one
        best_threshold = None
        best_dip_fraction = None
        best_dip_phase_range = None
        
        # Try thresholds from 0.1 to 0.9 of the range
        for threshold_frac in np.linspace(0.1, 0.9, 20):
            threshold = min_rate + threshold_frac * (max_rate - min_rate)
            
            # Find phases below threshold
            dip_mask = normalized_rates < threshold
            
            if np.sum(dip_mask) == 0:
                continue
                
            # Find contiguous dip regions
            dip_phases = phase_centers[dip_mask]
            
            # Handle phase wrapping (dip might cross phase 0)
            # For now, assume single dip region
            
            # Calculate the fraction of phases in dip
            dip_fraction = np.sum(dip_mask) / len(dip_mask)
            
            # We want the dip fraction to be close to our expected dip_fraction
            # but allow some tolerance
            expected_dip_fraction = self.dip_fraction
            tolerance = 0.1  # 10% tolerance
            
            if (abs(dip_fraction - expected_dip_fraction) < tolerance or
                abs(dip_fraction - (1 - expected_dip_fraction)) < tolerance):
                
                # This looks like a reasonable dip detection
                dip_start = np.min(dip_phases)
                dip_end = np.max(dip_phases)
                
                # Handle wrapping
                if dip_end < dip_start:
                    # Dip wraps around phase 0
                    dip_duration = (1 - dip_start) + dip_end
                    dip_start_centered = dip_end  # Start of the main dip
                else:
                    dip_duration = dip_end - dip_start
                    dip_start_centered = dip_start
                
                # Store this candidate
                if best_dip_fraction is None or abs(dip_fraction - expected_dip_fraction) < abs(best_dip_fraction - expected_dip_fraction):
                    best_threshold = threshold
                    best_dip_fraction = dip_fraction
                    best_dip_phase_range = (dip_start_centered, dip_end)
        
        if best_dip_phase_range is None:
            # Fallback: use the lowest point as dip center
            min_idx = np.argmin(normalized_rates)
            dip_center = phase_centers[min_idx]
            dip_start = dip_center - self.dip_fraction / 2
            dip_end = dip_center + self.dip_fraction / 2
            
            # Handle wrapping
            if dip_start < 0:
                dip_start += 1
                dip_end += 1
            elif dip_end > 1:
                dip_start -= 1
                dip_end -= 1
                
            best_dip_phase_range = (dip_start, dip_end)
            best_dip_fraction = self.dip_fraction
            best_threshold = (min_rate + max_rate) / 2
        
        dip_start, dip_end = best_dip_phase_range
        dip_duration = dip_end - dip_start
        if dip_duration < 0:
            dip_duration += 1
            
        return {
            'dip_start_phase': dip_start,
            'dip_end_phase': dip_end,
            'dip_duration': dip_duration,
            'dip_fraction': best_dip_fraction,
            'threshold': best_threshold,
            'normalized_rates': normalized_rates,
            'phases': phase_centers
        }
    
    def create_good_time_intervals(self, time_bins, detection_results):
        """
        Create good time intervals for dip and non-dip phases.
        
        Parameters
        ----------
        time_bins : array
            Original time bin centers
        detection_results : dict
            Results from detect_dips()
            
        Returns
        -------
        dict : Good time intervals for dip and non-dip phases
        """
        dip_start_phase = detection_results['dip_start_phase']
        dip_end_phase = detection_results['dip_end_phase']
        period = self.period
        t0 = time_bins[0]
        
        # Handle phase wrapping
        if dip_end_phase < dip_start_phase:
            # Dip wraps around phase 0
            dip_phase_ranges = [
                (dip_start_phase, 1.0),
                (0.0, dip_end_phase)
            ]
        else:
            dip_phase_ranges = [(dip_start_phase, dip_end_phase)]
        
        # Convert phases to actual times
        dip_intervals = []
        non_dip_intervals = []
        
        for time_val in time_bins:
            # Calculate phase for this time
            phase = ((time_val - t0) % period) / period
            
            # Check if this time is in a dip
            in_dip = False
            for start_phase, end_phase in dip_phase_ranges:
                if start_phase <= end_phase:
                    if start_phase <= phase <= end_phase:
                        in_dip = True
                        break
                else:
                    # Wrapped case
                    if phase >= start_phase or phase <= end_phase:
                        in_dip = True
                        break
            
            if in_dip:
                dip_intervals.append(time_val)
            else:
                non_dip_intervals.append(time_val)
        
        # Create continuous intervals
        dip_gtis = self._create_continuous_intervals(dip_intervals, time_bins)
        non_dip_gtis = self._create_continuous_intervals(non_dip_intervals, time_bins)
        
        return {
            'dip': dip_gtis,
            'non_dip': non_dip_gtis,
            'dip_phase_range': (dip_start_phase, dip_end_phase)
        }
    
    def _create_continuous_intervals(self, selected_times, all_times):
        """
        Create continuous time intervals from selected time bins.
        """
        if len(selected_times) == 0:
            return []
            
        # Find the indices of selected times in the original time array
        selected_indices = []
        for t in selected_times:
            idx = np.where(np.abs(all_times - t) < 1e-6)[0]
            if len(idx) > 0:
                selected_indices.append(idx[0])
        
        if len(selected_indices) == 0:
            return []
            
        # Sort indices
        selected_indices = np.sort(selected_indices)
        
        # Find continuous ranges
        intervals = []
        start_idx = selected_indices[0]
        
        for i in range(1, len(selected_indices)):
            if selected_indices[i] != selected_indices[i-1] + 1:
                # Gap found, end current interval
                start_time = all_times[start_idx]
                end_time = all_times[selected_indices[i-1]] + self.bin_size
                intervals.append((start_time, end_time))
                start_idx = selected_indices[i]
        
        # Add the last interval
        start_time = all_times[start_idx]
        end_time = all_times[selected_indices[-1]] + self.bin_size
        intervals.append((start_time, end_time))
        
        return intervals
    
    def analyze(self, file_paths):
        """
        Perform complete analysis: load data, create light curve, 
        fold by period, detect dips, and create good time intervals.
        
        Parameters
        ----------
        file_paths : list
            List of FITS file paths
            
        Returns
        -------
        dict : Complete analysis results
        """
        # Step 1: Load data
        self.load_fits_files(file_paths)
        
        # Step 2: Create light curve
        time_bins, counts, count_rates = self.create_light_curve()
        
        # Step 3: Fold light curve
        phase_centers, folded_rates, phase_bins = self.fold_light_curve(
            time_bins, count_rates
        )
        
        # Step 4: Detect dips
        detection_results = self.detect_dips(phase_centers, folded_rates, phase_bins)
        
        # Step 5: Create good time intervals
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
        Create diagnostic plots of the analysis results.
        
        Parameters
        ----------
        results : dict
            Results from analyze()
        output_prefix : str
            Prefix for output file names
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Original light curve
        ax1 = axes[0, 0]
        time_bins = results['time_bins']
        count_rates = results['count_rates']
        
        ax1.plot(time_bins, count_rates, 'b-', alpha=0.7, linewidth=1)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Count Rate (counts/s)')
        ax1.set_title('Original Light Curve')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Folded light curve
        ax2 = axes[0, 1]
        phase_centers = results['phase_centers']
        folded_rates = results['folded_rates']
        
        ax2.plot(phase_centers, folded_rates, 'r-', alpha=0.7, linewidth=2)
        ax2.set_xlabel('Phase')
        ax2.set_ylabel('Folded Count Rate (counts/s)')
        ax2.set_title(f'Folded Light Curve (Period: {self.period/60:.1f} min)')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Normalized folded light curve with dip detection
        ax3 = axes[1, 0]
        detection_results = results['detection_results']
        normalized_rates = detection_results['normalized_rates']
        phases = detection_results['phases']
        threshold = detection_results['threshold']
        dip_start = detection_results['dip_start_phase']
        dip_end = detection_results['dip_end_phase']
        
        ax3.plot(phases, normalized_rates, 'g-', alpha=0.7, linewidth=2, label='Normalized Rate')
        ax3.axhline(y=threshold, color='k', linestyle='--', alpha=0.7, label=f'Threshold: {threshold:.3f}')
        
        # Mark dip region
        dip_phases = []
        for phase in phases:
            if dip_start <= dip_end:
                if dip_start <= phase <= dip_end:
                    dip_phases.append(phase)
            else:
                if phase >= dip_start or phase <= dip_end:
                    dip_phases.append(phase)
        
        if len(dip_phases) > 0:
            dip_rates = []
            for phase in dip_phases:
                idx = np.where(np.abs(phases - phase) < 1e-6)[0][0]
                dip_rates.append(normalized_rates[idx])
            
            ax3.fill_between(dip_phases, dip_rates, alpha=0.3, color='red', label='Dip Region')
        
        ax3.set_xlabel('Phase')
        ax3.set_ylabel('Normalized Count Rate')
        ax3.set_title(f'Dip Detection (Start: {dip_start:.3f}, End: {dip_end:.3f}, Duration: {detection_results["dip_duration"]:.3f})')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Good time intervals visualization
        ax4 = axes[1, 1]
        
        # Plot original light curve with GTI overlay
        ax4.plot(time_bins, count_rates, 'b-', alpha=0.7, linewidth=1)
        
        # Mark dip and non-dip intervals
        gti_results = results['good_time_intervals']
        
        for start, end in gti_results['dip']:
            ax4.axvspan(start, end, color='red', alpha=0.3, label='Dip' if start == gti_results['dip'][0][0] else "")
        
        for start, end in gti_results['non_dip']:
            ax4.axvspan(start, end, color='green', alpha=0.3, label='Non-Dip' if start == gti_results['non_dip'][0][0] else "")
        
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
        
        Parameters
        ----------
        results : dict
            Results from analyze()
        output_prefix : str
            Prefix for output file names
        """
        # Save detection results
        with open(f'{output_prefix}_detection_results.txt', 'w') as f:
            f.write("IXPE Dip Detection Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Analysis Date: {Time.now().iso}\n")
            f.write(f"Input Files: {', '.join(self.detector_files)}\n")
            f.write(f"Period: {self.period/60:.1f} minutes\n")
            f.write(f"Expected Dip Fraction: {self.dip_fraction:.3f}\n")
            f.write("\nDetection Results:\n")
            f.write("-" * 30 + "\n")
            
            detection_results = results['detection_results']
            f.write(f"Dip Start Phase: {detection_results['dip_start_phase']:.4f}\n")
            f.write(f"Dip End Phase: {detection_results['dip_end_phase']:.4f}\n")
            f.write(f"Dip Duration (phase): {detection_results['dip_duration']:.4f}\n")
            f.write(f"Dip Fraction: {detection_results['dip_fraction']:.4f}\n")
            f.write(f"Detection Threshold: {detection_results['threshold']:.4f}\n")
            
            f.write("\nGood Time Intervals:\n")
            f.write("-" * 30 + "\n")
            
            gti_results = results['good_time_intervals']
            f.write(f"Dip Phase Range: {gti_results['dip_phase_range']}\n")
            
            f.write(f"\nDip GTIs:\n")
            for i, (start, end) in enumerate(gti_results['dip']):
                f.write(f"  {i+1}: {start:.2f} - {end:.2f} (duration: {end-start:.2f} s)\n")
            
            f.write(f"\nNon-Dip GTIs:\n")
            for i, (start, end) in enumerate(gti_results['non_dip']):
                f.write(f"  {i+1}: {start:.2f} - {end:.2f} (duration: {end-start:.2f} s)\n")
        
        print(f"Results saved to {output_prefix}_detection_results.txt")
        
        # Save GTIs in a format that can be used for filtering
        with open(f'{output_prefix}_dip_gtis.txt', 'w') as f:
            f.write("# Dip Good Time Intervals\n")
            f.write("# Start Time (s)  End Time (s)\n")
            for start, end in gti_results['dip']:
                f.write(f"{start:.6f}  {end:.6f}\n")
        
        with open(f'{output_prefix}_non_dip_gtis.txt', 'w') as f:
            f.write("# Non-Dip Good Time Intervals\n")
            f.write("# Start Time (s)  End Time (s)\n")
            for start, end in gti_results['non_dip']:
                f.write(f"{start:.6f}  {end:.6f}\n")
        
        print(f"GTI files saved to {output_prefix}_dip_gtis.txt and {output_prefix}_non_dip_gtis.txt")

def main():
    """
    Main function to run the dip identification analysis.
    """
    parser = argparse.ArgumentParser(
        description='IXPE Dip Identification for 4U 1916-053',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dip_identification.py --files file1.fits.gz file2.fits.gz file3.fits.gz
  python dip_identification.py --files *.fits.gz --period 48.5 --dip-fraction 0.35
  python dip_identification.py --files data/*.fits.gz --bin-size 15 --output my_analysis
        """
    )
    
    parser.add_argument('--files', nargs='+', required=True, 
                        help='FITS files to analyze')
    parser.add_argument('--period', type=float, default=50.0,
                        help='Orbital period in minutes (default: 50.0)')
    parser.add_argument('--dip-fraction', type=float, default=1/3,
                        help='Fraction of period spent in dip (default: 1/3)')
    parser.add_argument('--bin-size', type=float, default=10.0,
                        help='Bin size for light curve in seconds (default: 10.0)')
    parser.add_argument('--time-column', type=str, default='TIME',
                        help='Time column name in FITS files (default: TIME)')
    parser.add_argument('--output', type=str, default='dip_analysis',
                        help='Output file prefix (default: dip_analysis)')
    parser.add_argument('--min-count-rate', type=float, default=0.1,
                        help='Minimum count rate threshold (default: 0.1)')
    
    args = parser.parse_args()
    
    # Check if files exist
    missing_files = [f for f in args.files if not os.path.exists(f)]
    if missing_files:
        print(f"Error: The following files do not exist: {', '.join(missing_files)}")
        sys.exit(1)
    
    print("IXPE Dip Identification Analysis")
    print("=" * 50)
    print(f"Input files: {', '.join(args.files)}")
    print(f"Period: {args.period} minutes")
    print(f"Dip fraction: {args.dip_fraction}")
    print(f"Bin size: {args.bin_size} seconds")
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
    analyzer.min_count_rate = args.min_count_rate
    
    # Run analysis
    try:
        results = analyzer.analyze(args.files)
        
        # Print summary
        print("Analysis Results:")
        print("-" * 30)
        print(f"Dip Start Phase: {results['dip_start_phase']:.4f}")
        print(f"Dip End Phase: {results['dip_end_phase']:.4f}")
        print(f"Dip Duration (phase): {results['dip_duration']:.4f}")
        print(f"Detection Threshold: {results['detection_results']['threshold']:.4f}")
        
        gti_results = results['good_time_intervals']
        total_dip_time = sum(end - start for start, end in gti_results['dip'])
        total_non_dip_time = sum(end - start for start, end in gti_results['non_dip'])
        total_time = results['time_bins'][-1] - results['time_bins'][0]
        
        print(f"\nGood Time Intervals:")
        print(f"  Total observation time: {total_time:.1f} s")
        print(f"  Total dip time: {total_dip_time:.1f} s ({100*total_dip_time/total_time:.1f}%)")
        print(f"  Total non-dip time: {total_non_dip_time:.1f} s ({100*total_non_dip_time/total_time:.1f}%)")
        print(f"  Number of dip intervals: {len(gti_results['dip'])}")
        print(f"  Number of non-dip intervals: {len(gti_results['non_dip'])}")
        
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
    import os
    import sys
    main()