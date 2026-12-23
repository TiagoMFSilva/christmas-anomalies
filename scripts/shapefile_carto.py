#%%
import cartopy.io.shapereader as shpreader
import geopandas as gpd
#%%

path = shpreader.natural_earth(resolution='10m', 
                               category='cultural', 
                               name='admin_0_countries')
gdf = gpd.read_file(path)

slim_gdf = gdf[['ADM0_A3', 'ISO_A2', 
                'NAME_EN', 'ISO_A2_EH', 
                'WB_A2', 
                'POP_EST', 'CONTINENT',
                'geometry']]
slim_filename = '../datasets/countries_10m.shp'
slim_gdf.to_file(slim_filename, driver='ESRI Shapefile')
# %%
