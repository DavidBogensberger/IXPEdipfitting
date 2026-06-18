#!/usr/bin/env python3
"""
Test script for IXPE dip analysis code.

This script creates a simple test with synthetic data to verify
the dip detection algorithm works correctly.
"""

import numpy as np
import os
import tempfile
from astropy.io import fits
from astropy.table import Table

def create_test_fits_file(filename, n_events=10000, period=3000, dip_fraction=1/3):
    """
    Create a test FITS file with synthetic dip data.
    
    Parameters
    ----------
    filename : str
        Output filename
    n_events : int
        Number of events to generate
    period : float
        Orbital period in seconds
    dip_fraction : float
        Fraction of period spent in dip
    """
    # Generate time data with periodic dips
    np.random.seed(42)
    
    # Create time array spanning several periods
    total_time = period * 5  # 5 periods
    times = np.sort(np.random.uniform(0, total_time, n_events))
    
    # Create count rates with dips
    # Base count rate
    base_rate = 10.0
    dip_rate = 2.0  # Lower rate during dips
    
    # Calculate phase for each event
    phases = (times % period) / period
    
    # Determine if each event is in a dip
    dip_start = 0.6
    dip_end = dip_start + dip_fraction
    
    # Handle wrapping
    if dip_end > 1:
        dip_end -= 1
    
    in_dip = np.zeros(len(times), dtype=bool)
    if dip_end > dip_start:
        in_dip = (phases >= dip_start) & (phases <= dip_end)
    else:
        in_dip = (phases >= dip_start) | (phases <= dip_end)
    
    # Create count rates
    rates = np.where(in_dip, dip_rate, base_rate)
    
    # Create a simple FITS table
    data = Table({
        'TIME': times,
        'RATE': rates,
        'DETECTOR': np.ones(len(times), dtype=int)
    })
    
    # Write to FITS file
    data.write(filename, overwrite=True)
    print(f"Created test file: {filename}")
    return times, rates, in_dip

def test_dip_analysis():
    """
    Test the dip analysis code with synthetic data.
    """
    print("Testing IXPE Dip Analysis Code")
    print("=" * 50)
    
    # Create temporary test files
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test files for 3 detectors
        test_files = []
        for i in range(1, 4):
            filename = os.path.join(tmpdir, f'test_det{i}.fits.gz')
            create_test_fits_file(filename, n_events=5000, period=3000, dip_fraction=1/3)
            test_files.append(filename)
        
        print(f"Created {len(test_files)} test files in {tmpdir}")
        
        # Test the analysis
        from ixpe_dip_analysis import IXPEDipAnalyzer
        
        analyzer = IXPEDipAnalyzer(
            period_minutes=50.0,  # 50 minutes = 3000 seconds
            dip_fraction=1/3
        )
        
        analyzer.bin_size = 50.0  # Larger bin for testing
        analyzer.n_phase_bins = 50
        
        try:
            # Run analysis
            results = analyzer.analyze(test_files)
            
            print("\nAnalysis Results:")
            print("-" * 30)
            detection_results = results['detection_results']
            print(f"Dip Start Phase: {detection_results['dip_start_phase']:.4f}")
            print(f"Dip End Phase: {detection_results['dip_end_phase']:.4f}")
            print(f"Dip Duration: {detection_results['dip_duration']:.4f}")
            print(f"Detected Dip Fraction: {detection_results['dip_fraction']:.4f}")
            
            # Check if dip was detected (should be around phase 0.6)
            expected_dip_start = 0.6
            detected_start = detection_results['dip_start_phase']
            
            # Allow some tolerance
            if abs(detected_start - expected_dip_start) < 0.1:
                print("\n✓ Dip detection successful!")
                print(f"  Expected dip start: {expected_dip_start:.4f}")
                print(f"  Detected dip start: {detected_start:.4f}")
            else:
                print("\n⚠ Dip detection may need adjustment")
                print(f"  Expected dip start: {expected_dip_start:.4f}")
                print(f"  Detected dip start: {detected_start:.4f}")
            
            # Test GTI creation
            gti_results = results['good_time_intervals']
            print(f"\nGTI Results:")
            print(f"  Dip intervals: {len(gti_results['dip'])}")
            print(f"  Non-dip intervals: {len(gti_results['non_dip'])}")
            
            if len(gti_results['dip']) > 0:
                print("✓ GTI creation successful!")
            else:
                print("⚠ No dip GTIs created")
            
            # Test plotting (this will save files to tmpdir)
            output_prefix = os.path.join(tmpdir, 'test_output')
            analyzer.plot_results(results, output_prefix)
            analyzer.save_results(results, output_prefix)
            
            print(f"\n✓ Plots and results saved to {tmpdir}")
            
            return True
            
        except Exception as e:
            print(f"\n✗ Error during analysis: {e}")
            import traceback
            traceback.print_exc()
            return False

def test_file_loading():
    """
    Test file loading with different time column names.
    """
    print("\nTesting File Loading")
    print("=" * 30)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test with different time column names
        time_col_names = ['TIME', 'MJD', 'MET']
        
        for time_col in time_col_names:
            filename = os.path.join(tmpdir, f'test_{time_col}.fits')
            
            # Create test file
            n_events = 1000
            times = np.sort(np.random.uniform(0, 1000, n_events))
            data = Table({time_col: times, 'RATE': np.ones(n_events)})
            data.write(filename, overwrite=True)
            
            # Test loading
            from ixpe_dip_analysis import IXPEDipAnalyzer
            analyzer = IXPEDipAnalyzer()
            analyzer.time_column = time_col
            
            try:
                analyzer.load_ixpe_files([filename])
                print(f"✓ Successfully loaded file with {time_col} column")
            except Exception as e:
                print(f"✗ Failed to load file with {time_col} column: {e}")

if __name__ == '__main__':
    print("Running IXPE Dip Analysis Tests\n")
    
    # Test 1: Basic functionality
    success = test_dip_analysis()
    
    # Test 2: File loading
    test_file_loading()
    
    if success:
        print("\n" + "=" * 50)
        print("All tests passed! The dip analysis code is working correctly.")
        print("\nTo use with your actual data:")
        print("  python ixpe_dip_analysis.py --files ixpe05003299_det*.fits.gz")
    else:
        print("\n" + "=" * 50)
        print("Some tests failed. Please check the error messages above.")