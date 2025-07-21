# data_processing.py

import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns

def clean_data(df):
    
    # del df['Unnamed: 0']
    # Remove unnecessary columns
    # del df['DISTANCE_SA1']

    for col in df.columns:
        if 'Network' in col:
            del df[col]
        if 'DISTANCE_SA1'in col:
            del df['DISTANCE_SA1']

    # Remove the whole origin with Nan Value >>> Ensures consistency among options
    removed_originis = list(set(df[df.isna().any(axis=1)]['ORIGSA1_2021'].values.tolist()))

    df = df[~df['ORIGSA1_2021'].isin(removed_originis)].reset_index(drop = True)


    # Remove nodes with zero degree
    del_zero = df[['ORIGSA1_2021', 'chosen']].groupby(['ORIGSA1_2021']).sum().reset_index()
    list_zero = del_zero[del_zero['chosen'] == 0]['ORIGSA1_2021'].values.tolist()

    df = df[~df['ORIGSA1_2021'].isin(list_zero)].reset_index(drop=True)


    # # Count +inf and -inf in each column
    # inf_counts = df[list(df.columns)].apply(lambda col: np.isinf(col).sum())
    # pos_inf_counts = df[list(df.columns)].apply(lambda col: (col == np.inf).sum())
    # neg_inf_counts = df[list(df.columns)].apply(lambda col: (col == -np.inf).sum())


    df = df[list(df.columns)].replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)



    # Check distribution of Trip Generated per node (O_i)
    data_trip_node = df[['ORIGSA1_2021', 'Weighted_Trips_SA1']].groupby('ORIGSA1_2021').sum()['Weighted_Trips_SA1'].values.tolist()

    # Check distribution of node degrees

    data_degree = df.groupby('ORIGSA1_2021').count()['DESTSA1_2021'].values.tolist()
    data_degree.sort()

    # Check distribution of y_ij

    # data_trip_yij = df[df['Weighted_Trips_SA1'] != 0]['Weighted_Trips_SA1'].values.tolist()
    data_trip_yij = df[df['Weighted_Trips_SA1'] != 0]['Weighted_Trips_SA1'].values.tolist()
    data_trip_yij.sort()

    # Create subplots
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1 - Distribution of Trip Generated per node (O_i)
    sns.histplot(data_trip_node, bins=20, kde=True, ax=ax[0])
    ax[0].set_title("Trip Generated per Node")
    ax[0].set_xlabel("Weighted Trips (O_i)")
    ax[0].set_ylabel("Frequency")

    # Plot 2 - Distribution of Node Degrees
    sns.histplot(data_degree, bins=20, kde=True, ax=ax[1])
    ax[1].set_title("Node Degree Distribution")
    ax[1].set_xlabel("Node Degree")
    ax[1].set_ylabel("Frequency")

    # Plot 3 - Distribution of y_ij
    sns.histplot(data_trip_yij, bins=20, kde=True, ax=ax[2])
    ax[2].set_title("Distribution of y_ij (Weighted Trips)")
    ax[2].set_xlabel("Weighted Trips (y_ij)")
    ax[2].set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()

    # Get the node positions
    # sa1_qld = gpd.read_file('SA1_QLD/QLD.shp')
    # sa1_qld = sa1_qld[['SA1_CODE21', 'geometry']]
    # sa1_qld['SA1_CODE21'] = sa1_qld['SA1_CODE21'].astype(int)
    # sa1_qld = sa1_qld[sa1_qld['SA1_CODE21'].isin(list(set(df['ORIGSA1_2021'].values.tolist())) + list(set(df['DESTSA1_2021'].values.tolist())))].reset_index(drop=True)


    # # Calculate centroid of each polygon and add latitude/longitude columns
    # sa1_qld = sa1_qld.to_crs(epsg=3857)  # Web Mercator projection
    # sa1_qld['centroid'] = sa1_qld['geometry'].centroid

    # # # Convert back to geographic CRS for lat/lon extraction
    # sa1_qld = sa1_qld.to_crs(epsg=4326)
    # sa1_qld['latitude'] = sa1_qld['centroid'].y
    # sa1_qld['longitude'] = sa1_qld['centroid'].x

    # sa1_qld = sa1_qld[['SA1_CODE21', 'latitude', 'longitude']]


    # # Convert DataFrame to GeoDataFrame (assuming original CRS is EPSG:3857)
    # sa1_qld_gdf = gpd.GeoDataFrame(
    #     sa1_qld, 
    #     geometry=gpd.points_from_xy(sa1_qld['longitude'], sa1_qld['latitude']),  # (x=longitude, y=latitude)
    #     crs="EPSG:3857"  # Change this to the correct CRS if different
    # )

    # # Transform to EPSG:4326 (Lat, Lon)
    # sa1_qld_gdf = sa1_qld_gdf.to_crs(epsg=4326)

    # # Update dataframe with new coordinates
    # sa1_qld['latitude'] = sa1_qld_gdf.geometry.y
    # sa1_qld['longitude'] = sa1_qld_gdf.geometry.x

    # print("Percentage of 1 values after processing: %", 100*(df.groupby('chosen').count().iloc[1, 0]/df.groupby('chosen').count().iloc[0, 0]))
    print("Percentage of 1 values after processing: %", 100*(df.groupby('chosen').count().iloc[1, 0]/(df.groupby('chosen').count().iloc[0, 0]+df.groupby('chosen').count().iloc[1, 0])))
    return df


