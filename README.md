# IXPE Dip Identification for 4U 1916-053

This repository contains Python code to identify dips in IXPE light curves for the X-ray binary source 4U 1916-053.

## Overview

The algorithm:
1. Reads event data from IXPE FITS files (multiple detectors)
2. Creates light curves with configurable binning
3. Folds the light curve using the ~50-minute orbital period
4. Detects dips based on count rate drops below a calculated threshold
5. Generates Good Time Intervals (GTIs) for dip and non-dip phases
6. Creates diagnostic plots to verify the detection

## Requirements

- Python 3.6+
- numpy
- matplotlib
- astropy

Install requirements:
```bash
pip install numpy matplotlib astropy
```

## Usage

### Basic Analysis

```bash
python dip_identification.py --files ixpe05003299_det1_evt2_clean_v01.fits.gz \
                             ixpe05003299_det2_evt2_clean_v01.fits.gz \
                             ixpe05003299_det3_evt2_clean_v01.fits.gz
```

### Custom Parameters

```bash
# Adjust period and dip fraction
python dip_identification.py --files *.fits.gz --period 48.5 --dip-fraction 0.35

# Change binning and output prefix
python dip_identification.py --files *.fits.gz --bin-size 15 --output my_analysis

# All options
python dip_identification.py --help
```

## Output Files

The script creates several output files:

1. **`{prefix}_plots.png`** - Diagnostic plots showing:
   - Original light curve
   - Folded light curve
   - Dip detection with threshold
   - Good Time Intervals overlay

2. **`{prefix}_detection_results.txt`** - Text summary of detection results

3. **`{prefix}_dip_gtis.txt`** - Dip GTIs in format:
   ```
   # Dip Good Time Intervals
   # Start Time (s)  End Time (s)
   12345.678900  12346.123456
   12350.123456  12351.678900
   ```

4. **`{prefix}_non_dip_gtis.txt`** - Non-dip GTIs in same format

## Using the GTI Files

You can use the GTI files to filter your data. For example, with astropy:

```python
from astropy.io import fits
import numpy as np

# Load GTIs
with open('dip_analysis_dip_gtis.txt') as f:
    lines = f.readlines()
dip_gtis = []
for line in lines[2:]:  # Skip header lines
    if line.strip():
        start, end = map(float, line.split())
        dip_gtis.append((start, end))

# Filter events
event_data = fits.getdata('ixpe05003299_det1_evt2_clean_v01.fits.gz')
time_data = event_data['TIME']

# Select events in dip intervals
dip_mask = np.zeros(len(time_data), dtype=bool)
for start, end in dip_gtis:
    dip_mask |= (time_data >= start) & (time_data <= end)

dip_events = event_data[dip_mask]
```

## Algorithm Details

### Period Folding
- Uses the specified period (default: 50 minutes) to fold the light curve
- Phase 0 is set to the start of the first time bin
- Creates 50 phase bins by default

### Dip Detection
- Normalizes count rates by the average rate
- Tests multiple threshold levels to find the best match to expected dip fraction
- Handles phase wrapping (dips that cross phase 0)
- Falls back to using the minimum point if threshold method fails

### GTI Creation
- Creates continuous time intervals for dip and non-dip phases
- Handles the periodic nature of the dips
- Outputs in simple text format for easy parsing

## Customization

You can modify the script to:
- Change the number of phase bins
- Adjust the threshold detection algorithm
- Modify the GTI format
- Add additional analysis steps

## Support

For issues or questions, please provide:
- The exact command you ran
- The output/error messages
- Information about your FITS file structure (if different from standard IXPE)

## License

This code is provided as-is for research use. Please acknowledge the original author (David Bogensberger) and this analysis method in any publications.