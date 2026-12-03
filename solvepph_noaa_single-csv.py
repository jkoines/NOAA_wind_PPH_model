#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 11:39:59 2026

@author: joshkoines
"""

import numpy as np
import os
import pandas as pd
import xarray as xr

"Code finds PPH for NOAA/SPC Storm Reports using the single SPC "
"Severe Weather Database file (e.g. 1955-2025_wind.csv)"

"NAM211 : 80KM grids"
"NAM212 : 40KM grids"
"NAM215 : 20KM grids"
"NAM218 : 12KM grids"

"Before running, you must have changed the following "
"1) Adjusted grid_spacing_km to match your desired grid spacing"
"2) Changed output folder name to match your grid spacing"
"3) Set the correct path for the grid file in the try block (grid_ds)"
"4) Set the correct path to the SPC wind file (storm_files)"

grid_spacing_km = 80
sigma_grid_units = 12  # Change this to adjust the spread

# Create output directory
output_folder = "noaa_pph_nam211"
os.makedirs(output_folder, exist_ok=True)

start_year = 2000  # first year processed
end_year = 2025    # last year processed (inclusive)

# Download and load grid
url = 'https://github.com/UNC-Cofires/SCS_API/tree/jack-workplace/grids'

try:
    # Set to your folder pathway below
    grid_ds = xr.open_dataset("/Users/joshkoines/Desktop/IRMII/nam211.nc")
    grid212_lat = grid_ds["gridlat"].values  # (ny, nx)
    grid212_lon = grid_ds["gridlon"].values  # (ny, nx)
except Exception as e:
    print(f"Error loading grid file: {e}")
    exit(1)

# SPC single-file input (one file covering every year)
# Set to your folder pathway below
storm_files = {
    "wind": "/Users/joshkoines/Desktop/IRMII/1955-2025_wind.csv"
}

# Distance function for PPH
def euclidean_distance_km(grid_lat, grid_lon, report_lat, report_lon):
    lat_km = 111.32 * (grid_lat - report_lat)
    lon_km = 111.32 * np.cos(np.radians(report_lat)) * (grid_lon - report_lon)
    return np.sqrt(lat_km**2 + lon_km**2)

# Go through each storm type
for storm_type, file_path in storm_files.items():
    print(f"\nProcessing {storm_type} reports...")

    # Create output subfolder for this storm type
    output_subfolder = os.path.join(output_folder, storm_type)
    os.makedirs(output_subfolder, exist_ok=True)

    if not os.path.exists(file_path):
        print(f"    File does not exist: {file_path}")
        continue

    try:
        # Read and clean data
        # SPC columns used: yr, mo, dy (date parts), slat, slon (report location)
        data = pd.read_csv(file_path, low_memory=False)
        data.columns = data.columns.str.strip().str.lower()

        for col in ['yr', 'mo', 'dy', 'slat', 'slon']:
            # to_numeric also handles zero-padded text like '02'
            data[col] = pd.to_numeric(data[col], errors='coerce')

        # Remove rows with missing data
        initial_count = len(data)
        data = data.dropna(subset=['yr', 'mo', 'dy', 'slat', 'slon'])
        data[['yr', 'mo', 'dy']] = data[['yr', 'mo', 'dy']].astype(int)

        # Keep only the requested years
        data = data[(data['yr'] >= start_year) & (data['yr'] <= end_year)]

        # Filter to CONUS bounds (also drops SPC's 0/0 placeholder coordinates)
        data = data[(data['slat'] >= 24.52) & (data['slat'] <= 49.385) &
                    (data['slon'] >= -124.74) & (data['slon'] <= -66.95)]

        print(f"    {len(data)} of {initial_count} reports kept "
              f"for {start_year}-{end_year}")

        if len(data) == 0:
            print(f"    No valid data for {start_year}-{end_year}")
            continue

    except Exception as e:
        print(f"    Error processing file {file_path}: {e}")
        continue

    # Apply prefactor: (1 / (2π sigma²))
    gauss_pref = 1.0 / (2.0 * np.pi * sigma_grid_units**2)

    # Process each day
    for (year, month, day), day_data in data.groupby(['yr', 'mo', 'dy'], sort=True):

        if len(day_data) == 0:
            continue

        # Initialize the sum for PPH
        gaussian_sum = np.zeros_like(grid212_lat, dtype=np.float64)

        # Compute the PPH
        for report_lat, report_lon in zip(day_data['slat'].values,
                                          day_data['slon'].values):
            d_km = euclidean_distance_km(
                grid212_lat, grid212_lon,
                report_lat, report_lon
            )

            # Convert to grid units
            d_grid = d_km / grid_spacing_km

            # Summing the Nth terms
            gaussian_sum += np.exp(-0.5 * (d_grid / sigma_grid_units) ** 2)

        daily_pph = gauss_pref * gaussian_sum
        rounded_pph = np.round(daily_pph, 10)

        # Saving
        file_name_out = f"pph_{year}_{month:02d}_{day:02d}.csv"
        output_file = os.path.join(output_subfolder, file_name_out)

        try:
            df = pd.DataFrame(rounded_pph)
            df.to_csv(output_file, index=False)

            print(f"Calculated PPH for {storm_type} on {year}-{month:02d}-{day:02d} ")

        except Exception as e:
            print(f"    Error saving PPH for {year}-{month:02d}-{day:02d}: {e}")
            continue

print("\nNOAA PPH processing complete!")
