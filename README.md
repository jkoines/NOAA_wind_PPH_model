# NOAA_wind_PPH_model
A model that takes 80 km grids and a .csv from the NOAA to create a Practically Perfect Hindcast model. 

Sources: 
https://journals.ametsoc.org/view/journals/bams/102/1/BAMS-D-19-0321.A.xml
https://github.com/UNC-Cofires/SCS_API/tree/jack-workplace


Instructions:

1. Download NAM211 for 80 km grids
2. Download wind data from NOAA's storm prediction center, under "Severe Weather Database Files (1950-202X)" (https://www.spc.noaa.gov/wcm/). Specifically under the "All wind in one" zip file.
3. Use the above files and a range of years as inputs for "solvepph_noaa_single-csv.py". This will create a Practically Perfect Hindcast code for each day between those years. Disclaimer: the wind data should be one single csv. 
4. Use the folder generated from #3 (daily PPH files) for "pph_ranged_graph.py". This will create a single mean PPH image across the range of years.
5. Use the folder generated from #3 (daily PPH files) for "pph_maps.py". This will create a PPH image for every day across the range of years. 
