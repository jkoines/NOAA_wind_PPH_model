#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 11:57:56 2026

@author: joshkoines
"""

import os
import re
import glob
from datetime import date

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Patch
from matplotlib.colors import BoundaryNorm, ListedColormap

"Graphs mean annual PPH event days for any range of years, and/or one map "
"per day, using the daily PPH CSVs written by the NOAA/SPC PPH script "
"(pph_YYYY_MM_DD.csv files)."

"Attempts to replicate the visualizations in Practically Perfect Hindcasts "
"of Severe Convective Storms. All credit to the original research paper; "
"its code can be found here:"
url = 'https://github.com/ahaberlie/PPer_Climo'

"Before running, you must have adjusted the following "
"1) GRID_FILE: the same grid file the PPH script used (e.g. nam211.nc)"
"2) PPH_FOLDER: the PPH script's output_folder (e.g. noaa_pph_nam211)"
"3) YEAR_RANGES: the year range(s) you want mapped"
"4) 'scales' in plot_pph_analysis if your grid spacing or sigma changes"
"5) MAKE_ANNUAL_MAPS / MAKE_DAILY_MAPS: which kind of maps to make"

# ======================= USER SETTINGS =======================

# Must be the SAME grid the PPH script used, or the CSV shapes won't match
GRID_FILE = "/Users/joshkoines/Desktop/IRMII/nam211.nc"

# The PPH script's output_folder. Daily files live in PPH_FOLDER/<storm_type>/
PPH_FOLDER = "/Users/joshkoines/Desktop/IRMII/noaa_pph_nam211"

# One map per (start_year, end_year) pair, both ends inclusive.
# Examples: [(2000, 2025)] for one map, or
#           [(2000, 2012), (2013, 2025)] to compare two periods
# Daily maps are made for every report day in any of these ranges.
YEAR_RANGES = [(2000, 2025)]

# Thresholds to map. The PPH script currently only produces wind.
# On the daily maps, each threshold is drawn as a black outline.
storm_configs = {
    'wind': [0.15],     # .15 = slight, .6 = moderate
    # 'torn': [0.05],   # .05 = slight, .3 = moderate
    # 'hail': [0.15],   # .15 = slight, .6 = moderate
}

# Which maps to make
MAKE_ANNUAL_MAPS = True     # mean annual event days (the original maps)
MAKE_DAILY_MAPS = True      # one PPH map per report day

# Save each annual map as a PNG in FIGURE_FOLDER (in addition to showing it)
SAVE_FIGURES = True
FIGURE_FOLDER = "pph_maps"

# Daily maps are saved (never shown) to
#   DAILY_FIGURE_FOLDER/<storm_type>/<year>/pph_<storm_type>_YYYY_MM_DD.png
DAILY_FIGURE_FOLDER = "pph_daily_maps"
DAILY_DPI = 100             # lower = smaller files, faster
SKIP_EXISTING = True        # don't redraw days that already have a PNG

# =============================================================

# Load grid coordinates
grid_ds = xr.open_dataset(GRID_FILE)
lats = grid_ds["gridlat"].values
lons = grid_ds["gridlon"].values

# CONUS mask (same bounds the PPH script uses to filter reports)
conus_mask = ((lats >= 24.52) & (lats <= 49.385) &
              (lons >= -124.74) & (lons <= -66.95))

# Use Albers Equal Area projection
from_proj = ccrs.PlateCarree()
projection = ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=37.5, false_easting=0.0,
                                  false_northing=0.0, standard_parallels=(29.5, 45.5), globe=None)

# Cities plotted
cities = {'Denver, CO': (-104.9903, 39.7392),
          'Omaha, NE': (-95.9345, 41.2565),
          'Charlotte, NC': (-80.8431, 35.2271),
          'San Antonio, TX': (-98.4936, 29.4241),
          'Dallas, TX': (-96.7977, 32.7815),
          'Oklahoma City, OK': (-97.5164, 35.4676),
          'St. Louis, MO': (-90.1994, 38.6270),
          'Minneapolis, MN': (-93.2650, 44.9778),
          'Bismarck, ND': (-100.773703, 46.801942),
          'Chicago, IL': (-87.6298, 41.8781),
          'Washington, DC': (-77.0369, 38.9072)}

FILE_PATTERN = re.compile(r"pph_(\d{4})_(\d{2})_(\d{2})\.csv$")

storm_names = {
    'torn': 'Tornado',
    'hail': 'Hail',
    'wind': 'Wind'
}


# Maps America
def draw_geography(ax):
    """Add geographic features to the map"""
    ax.add_feature(cfeature.OCEAN, color='lightblue', zorder=9)
    ax.add_feature(cfeature.LAND, color='darkgray', zorder=2)

    ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor='black', zorder=8)
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor='black', linewidth=0.8, zorder=9)
    ax.add_feature(cfeature.LAKES.with_scale('50m'), facecolor='lightblue', edgecolor='black', linewidth=0.8, zorder=9)
    return ax


# Creates the key
def generate_legend(ax, title, bounds, colors, fontsize=13, propsize=13):
    legend_handles = []

    for i in range(len(bounds)):
        patch = Patch(facecolor=colors[i], edgecolor='k', label=bounds[i])
        legend_handles.append(patch)

    cax = ax.legend(handles=legend_handles, framealpha=1, title=title,
                    prop={'size': propsize}, ncol=3, loc=3)
    cax.set_zorder(10)
    cax.get_frame().set_edgecolor('k')
    cax.get_title().set_fontsize('{}'.format(fontsize))

    return ax


# Plots the city markers
def draw_cities(ax):
    for city_name, city_loc in cities.items():
        ax.plot(city_loc[0], city_loc[1], 'w.', markersize=20,
                transform=from_proj, zorder=10)
        ax.plot(city_loc[0], city_loc[1], 'k.', markersize=13,
                transform=from_proj, zorder=10)


# Visualizes the PPHs
def draw_pper_map(pper_values, map_title, map_color_scale, map_colors):
    cmap = ListedColormap(map_colors)
    norm = BoundaryNorm(map_color_scale, ncolors=cmap.N)

    ax = plt.subplot(1, 1, 1, projection=projection)
    ax.set_extent([-120, -73, 18.5, 52.5], crs=from_proj)
    ax = draw_geography(ax)

    # Mask both zero values AND values outside CONUS
    res = np.ma.masked_where((pper_values == 0) | (~conus_mask), pper_values)

    ax.pcolormesh(lons, lats, res, zorder=6,
                  cmap=cmap, norm=norm, transform=ccrs.PlateCarree())

    # Add state lines above the data
    ax.add_feature(cfeature.STATES.with_scale('50m'), linewidth=1.0, edgecolor='black', zorder=7)

    labels = ["≥ {}".format(v) for v in map_color_scale[:-1]]
    generate_legend(ax, map_title, labels, map_colors, fontsize=25, propsize=25)

    return ax


# Finds every daily PPH file for a storm type, grouped by year
def find_pph_files(storm_type):
    folder = os.path.join(PPH_FOLDER, storm_type)
    files_by_year = {}

    for path in sorted(glob.glob(os.path.join(folder, "pph_*.csv"))):
        match = FILE_PATTERN.search(os.path.basename(path))
        if match:
            year = int(match.group(1))
            files_by_year.setdefault(year, []).append(path)

    return files_by_year


# Reads one daily PPH CSV and checks it matches the grid
def read_pph_csv(csv_path):
    pph_daily = pd.read_csv(csv_path).values

    if pph_daily.shape != lats.shape:
        raise ValueError(
            f"{csv_path} has shape {pph_daily.shape} but the grid in "
            f"{GRID_FILE} has shape {lats.shape}. Make sure GRID_FILE "
            f"is the same grid the PPH script used."
        )

    return pph_daily


# Counts, for every year and threshold, how many days each grid point
# had PPH >= threshold. Each daily file is read once, no matter how many
# thresholds or year ranges are requested.
def count_event_days_by_year(storm_type, severities, years):
    files_by_year = find_pph_files(storm_type)
    counts = {sev: {} for sev in severities}

    for year in years:
        for sev in severities:
            counts[sev][year] = np.zeros(lats.shape, dtype=np.int32)

        for csv_path in files_by_year.get(year, []):
            try:
                pph_daily = read_pph_csv(csv_path)
            except ValueError:
                raise
            except Exception as e:
                print(f"    Error reading {csv_path}: {e}")
                continue

            for sev in severities:
                counts[sev][year] += (pph_daily >= sev)

    return counts, files_by_year


# Mean annual event days over [start_year, end_year].
# Days with no file are days with no reports (PPH = 0 everywhere),
# so they correctly count as non-event days.
def mean_annual_days(counts_by_year, start_year, end_year):
    years = range(start_year, end_year + 1)
    total = sum(counts_by_year[y] for y in years)
    return total / len(years)


# Main plotting function
def plot_pph_analysis(year_ranges, storm_configs):

    # Label positions
    plab_x = .025
    plab_y = .95
    maxlab_x = .025
    maxlab_y = .24

    # Color schemes and scales for each storm type
    color_schemes = {
        'torn': ['#ffffff', '#fdd49e', '#fdbb84', '#fc8d59', '#e34a33', '#b30000'],
        'hail': ['#ffffff', '#d9f0a3', '#addd8e', '#78c679', '#41ab5d', '#238443'],
        'wind': ['#ffffff', '#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08519c']
    }

    # Color bin edges in mean annual event days. Adjust these if your
    # grid spacing or sigma changes (they shift the event-day counts).
    scales = {
        'torn': {
            0.05: [0.025, .5, 2, 3, 4, 5, 100],
            0.30: [0.0125, 0.15, .3, .45, .6, .75, 100]
        },
        'hail': {
            0.15: [0.0125, .5, 4, 8, 12, 15, 100],
            0.60: [0.0125, .5, 1, 2, 3, 4, 100]
        },
        'wind': {
            0.15: [0.025, 1, 3, 7, 12, 17, 100],
            0.60: [0.0125, .5, 1, 2, 2.5, 3, 100]
        }
    }

    # Every year touched by any requested range
    all_years = sorted({y for start, end in year_ranges for y in range(start, end + 1)})

    if SAVE_FIGURES:
        os.makedirs(FIGURE_FOLDER, exist_ok=True)

    for storm_type, severities in storm_configs.items():
        print(f"\nReading {storm_type} PPH files from {os.path.join(PPH_FOLDER, storm_type)}...")
        counts, files_by_year = count_event_days_by_year(storm_type, severities, all_years)

        if not files_by_year:
            print(f"    No PPH files found for {storm_type}. Skipping.")
            continue

        available = sorted(files_by_year)
        print(f"    Found files for {available[0]}-{available[-1]}")

        for start_year, end_year in year_ranges:
            # Years with zero files were most likely never run through the
            # PPH script, which would silently pull the mean down
            missing = [y for y in range(start_year, end_year + 1) if y not in files_by_year]
            if missing:
                print(f"    WARNING: no PPH files for {missing} in {start_year}-{end_year}. "
                      f"Those years count as zero event days. Rerun the PPH script "
                      f"over these years if that's not intended.")

            n_days = sum(len(files_by_year.get(y, [])) for y in range(start_year, end_year + 1))
            print(f"    {start_year}-{end_year}: {n_days} report days across "
                  f"{end_year - start_year + 1} years")

            for severity in severities:
                title = "Mean Annual Event Days"
                name = f"{severity * 100:.0f}%"
                key = f'{name} {storm_names[storm_type]}'

                pper_scale = scales.get(storm_type, {}).get(
                    severity, [0, 0.5, 1.0, 2.0, 4.0, 8.0, 100])  # fallback scale

                data = mean_annual_days(counts[severity], start_year, end_year)

                # Max inside CONUS only
                max_val = float(np.max(np.where(conus_mask, data, 0)))
                print(f"    {key}: max {max_val:.3f} mean annual event days")

                fig = plt.figure(figsize=(15, 15))
                ax = draw_pper_map(data, title, pper_scale, color_schemes[storm_type])

                # Mark maximum locations (skip if nothing reached the threshold)
                if max_val > 0:
                    y_max, x_max = np.where((data == max_val) & conus_mask)
                    for i in range(len(y_max)):
                        ax.plot(lons[y_max[i], x_max[i]], lats[y_max[i], x_max[i]], "k+",
                                mew=3, ms=20, transform=ccrs.PlateCarree(), zorder=20)
                else:
                    print(f"    WARNING: no grid point reached {name} in {start_year}-{end_year}; "
                          f"the map will be empty.")

                draw_cities(ax)

                # Add text labels
                ax.text(plab_x, plab_y, f"{key} ({start_year} - {end_year})",
                        transform=ax.transAxes, fontsize=25,
                        bbox=dict(facecolor='w', edgecolor='k', boxstyle='round'), zorder=15)

                ax.text(maxlab_x, maxlab_y, "Max (+): {:.2f}".format(max_val),
                        transform=ax.transAxes, fontsize=25,
                        bbox=dict(facecolor='w', edgecolor='k', boxstyle='round'), zorder=15)

                if SAVE_FIGURES:
                    out_path = os.path.join(
                        FIGURE_FOLDER,
                        f"pph_{storm_type}_{name.rstrip('%')}pct_{start_year}-{end_year}.png")
                    fig.savefig(out_path, dpi=150, bbox_inches='tight')
                    print(f"    Saved {out_path}")

                plt.show()
                plt.close(fig)


# ======================= DAILY MAPS =======================

# SPC-style probability bins for a single day's PPH (values are 0-1).
# The last edge is just a cap above 100%.
daily_scales = {
    'torn': [0.02, 0.05, 0.10, 0.15, 0.30, 0.45, 0.60, 1.01],
    'hail': [0.05, 0.15, 0.30, 0.45, 0.60, 1.01],
    'wind': [0.05, 0.15, 0.30, 0.45, 0.60, 1.01],
}

daily_colors = {
    'torn': ['#008b00', '#8b4726', '#ffc800', '#ff0000', '#ff00ff', '#912cee', '#104e8b'],
    'hail': ['#8b4726', '#ffc800', '#ff0000', '#ff00ff', '#912cee'],
    'wind': ['#8b4726', '#ffc800', '#ff0000', '#ff00ff', '#912cee'],
}


# Removes a contour set from the map (works on old and new matplotlib)
def remove_contours(cs):
    try:
        cs.remove()
    except (AttributeError, ValueError):
        for coll in cs.collections:
            coll.remove()


# Makes one PNG per report day in the requested year range(s).
# Days with no CSV had no reports (PPH = 0 everywhere), so they are skipped.
# The base map (geography, states, cities, legend) is drawn once per storm
# type and only the PPH layer is swapped out each day, which is much faster
# than rebuilding the whole figure thousands of times.
def plot_daily_pph(year_ranges, storm_configs):

    all_years = sorted({y for start, end in year_ranges for y in range(start, end + 1)})

    for storm_type, severities in storm_configs.items():
        files_by_year = find_pph_files(storm_type)

        # Every (date, path) in the requested years
        day_files = []
        for year in all_years:
            for path in files_by_year.get(year, []):
                y, m, d = map(int, FILE_PATTERN.search(os.path.basename(path)).groups())
                day_files.append((date(y, m, d), path))

        print(f"\nDaily {storm_type} maps: {len(day_files)} report days in "
              f"{all_years[0]}-{all_years[-1]}")
        if not day_files:
            print(f"    No PPH files found for {storm_type}. Skipping.")
            continue

        bins = daily_scales[storm_type]
        colors = daily_colors[storm_type]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(bins, ncolors=cmap.N)
        thresholds = sorted(severities)

        # ---- Base map, drawn once ----
        fig = plt.figure(figsize=(15, 15))
        ax = plt.subplot(1, 1, 1, projection=projection)
        ax.set_extent([-120, -73, 18.5, 52.5], crs=from_proj)
        draw_geography(ax)
        ax.add_feature(cfeature.STATES.with_scale('50m'), linewidth=1.0, edgecolor='black', zorder=7)
        draw_cities(ax)

        labels = [f"≥ {v * 100:.0f}%" for v in bins[:-1]]
        generate_legend(ax, f"{storm_names[storm_type]} PPH", labels, colors, fontsize=25, propsize=25)

        title_text = ax.text(.025, .95, "", transform=ax.transAxes, fontsize=25,
                             bbox=dict(facecolor='w', edgecolor='k', boxstyle='round'), zorder=15)
        max_text = ax.text(.025, .24, "", transform=ax.transAxes, fontsize=25,
                           bbox=dict(facecolor='w', edgecolor='k', boxstyle='round'), zorder=15)

        made, skipped = 0, 0
        for i, (day, csv_path) in enumerate(day_files, start=1):
            out_dir = os.path.join(DAILY_FIGURE_FOLDER, storm_type, str(day.year))
            out_path = os.path.join(out_dir, f"pph_{storm_type}_{day:%Y_%m_%d}.png")

            if SKIP_EXISTING and os.path.exists(out_path):
                skipped += 1
                continue

            try:
                pph = read_pph_csv(csv_path)
            except ValueError:
                plt.close(fig)
                raise
            except Exception as e:
                print(f"    Error reading {csv_path}: {e}")
                continue

            pph_conus = np.where(conus_mask, pph, 0.0)
            max_val = float(pph_conus.max())

            # Shade the PPH (hide values below the lowest bin and outside CONUS)
            res = np.ma.masked_where((pph < bins[0]) | (~conus_mask), pph)
            mesh = ax.pcolormesh(lons, lats, res, zorder=6, cmap=cmap, norm=norm,
                                 transform=ccrs.PlateCarree())

            # Outline each storm_configs threshold that was reached
            reached = [t for t in thresholds if max_val >= t]
            cs = None
            if reached:
                cs = ax.contour(lons, lats, pph_conus, levels=reached, colors='k',
                                linewidths=2.5, transform=ccrs.PlateCarree(), zorder=8)

            # Mark the daily max
            y_max, x_max = np.unravel_index(np.argmax(pph_conus), pph_conus.shape)
            max_marker = ax.plot(lons[y_max, x_max], lats[y_max, x_max], "k+", mew=3, ms=20,
                                 transform=ccrs.PlateCarree(), zorder=20)[0]

            title_text.set_text(f"{storm_names[storm_type]} PPH ({day:%b %d, %Y})")
            max_text.set_text(f"Max (+): {max_val * 100:.0f}%")

            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(out_path, dpi=DAILY_DPI, bbox_inches='tight')
            made += 1

            # Clear this day's layers before the next one
            mesh.remove()
            max_marker.remove()
            if cs is not None:
                remove_contours(cs)

            if i % 100 == 0 or i == len(day_files):
                print(f"    {i}/{len(day_files)} days done ({day:%Y-%m-%d})")

        plt.close(fig)
        print(f"    Made {made} maps, skipped {skipped} that already existed. "
              f"Saved under {os.path.join(DAILY_FIGURE_FOLDER, storm_type)}")


# Run the analysis
if __name__ == "__main__":
    if MAKE_ANNUAL_MAPS:
        plot_pph_analysis(YEAR_RANGES, storm_configs)
    if MAKE_DAILY_MAPS:
        plot_daily_pph(YEAR_RANGES, storm_configs)
