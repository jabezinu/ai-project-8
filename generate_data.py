import pandas as pd
import numpy as np
import random

# Setting seeds for reproducibility
np.random.seed(42)
random.seed(42)

def generate_crop_data(n_samples=1000):
    crops = ['BANANA', 'SOYABEAN', 'MAIZE', 'WHEAT', 'RICE', 'COTTON', 'SUGARCANE', 'TOMATO', 'POTATO', 'ONION']
    soils = ['DRY', 'HUMID', 'WET']
    regions = ['DESERT', 'SEMI ARID', 'SEMI HUMID', 'HUMID']
    weather_conditions = ['NORMAL', 'SUNNY', 'WINDY', 'RAINY']
    temp_ranges = ['10-20', '20-30', '30-40', '40-50']
    
    data = []
    
    for _ in range(n_samples):
        crop = random.choice(crops)
        soil = random.choice(soils)
        region = random.choice(regions)
        temp_range = random.choice(temp_ranges)
        weather = random.choice(weather_conditions)
        
        # Base water requirement (middle value for a typical crop)
        base_water = 5.0
        
        # Effect of Temperature
        temp_low = int(temp_range.split('-')[0])
        temp_factor = (temp_low - 10) / 10 * 1.5 # Increases water with temp
        
        # Effect of Soil
        soil_factors = {'DRY': 1.2, 'HUMID': 1.0, 'WET': 0.7}
        soil_factor = soil_factors[soil]
        
        # Effect of Region
        region_factors = {'DESERT': 1.5, 'SEMI ARID': 1.3, 'SEMI HUMID': 1.1, 'HUMID': 0.9}
        region_factor = region_factors[region]
        
        # Effect of Weather
        weather_factors = {'NORMAL': 1.0, 'SUNNY': 1.3, 'WINDY': 1.1, 'RAINY': 0.1}
        weather_factor = weather_factors[weather]
        
        # Calculate Water Requirement
        water_req = base_water + temp_factor
        water_req *= soil_factor * region_factor * weather_factor
        
        # Add some noise
        water_req += np.random.normal(0, 0.2)
        water_req = max(0.1, water_req) # Ensure positive
        
        data.append([crop, soil, region, temp_range, weather, round(water_req, 2)])
        
    df = pd.DataFrame(data, columns=['CROP TYPE', 'SOIL TYPE', 'REGION', 'TEMPERATURE', 'WEATHER CONDITION', 'WATER REQUIREMENT'])
    return df

if __name__ == "__main__":
    df = generate_crop_data(2000)
    df.to_csv('crop_water_data.csv', index=False)
    print("Dataset generated successfully: crop_water_data.csv")
    print(df.head())
