import math
from dataclasses import dataclass
from weather_api import WeatherData

@dataclass
class PerceivedWeather:
    actual_temp: float
    feels_like: float
    wind_chill: float
    heat_index: float
    comfort_level: str      # "Very Cold", "Cold", "Cool", "Comfortable", "Warm", "Hot", "Very Hot"
    discomfort_factors: list[str]

def calculate_wind_chill(temp_c: float, wind_kmh: float) -> float:
    """
    Calculate wind chill using the North American formula.
    Valid for temps <= 10°C and wind >= 4.8 km/h.
    """
    if temp_c > 10 or wind_kmh < 4.8:
        return temp_c
    
    # Convert to the formula units
    wind_chill = (
        13.12 
        + 0.6215 * temp_c 
        - 11.37 * (wind_kmh ** 0.16) 
        + 0.3965 * temp_c * (wind_kmh ** 0.16)
    )
    return round(wind_chill, 1)

def calculate_heat_index(temp_c: float, humidity: float) -> float:
    """
    Calculate heat index (humidex) for warm conditions.
    Valid for temps >= 27°C and humidity >= 40%.
    """
    if temp_c < 27 or humidity < 40:
        return temp_c
    
    # Convert to Fahrenheit for the standard formula
    temp_f = temp_c * 9/5 + 32
    
    # Rothfusz regression
    hi = (
        -42.379 
        + 2.04901523 * temp_f 
        + 10.14333127 * humidity
        - 0.22475541 * temp_f * humidity
        - 0.00683783 * temp_f**2
        - 0.05481717 * humidity**2
        + 0.00122874 * temp_f**2 * humidity
        + 0.00085282 * temp_f * humidity**2
        - 0.00000199 * temp_f**2 * humidity**2
    )
    
    # Convert back to Celsius
    return round((hi - 32) * 5/9, 1)

def calculate_apparent_temperature(
    temp_c: float, 
    humidity: float, 
    wind_kmh: float,
    cloud_cover: float = 50
) -> float:
    """
    Calculate apparent temperature using the Australian Bureau of Meteorology formula.
    This works across all temperature ranges.
    
    AT = Ta + 0.33×e − 0.70×ws − 4.00
    
    where:
    - Ta = air temperature (°C)
    - e = water vapor pressure (hPa)
    - ws = wind speed (m/s)
    """
    # Calculate water vapor pressure
    # e = (humidity/100) × 6.105 × exp((17.27 × Ta)/(237.7 + Ta))
    e = (humidity / 100) * 6.105 * math.exp((17.27 * temp_c) / (237.7 + temp_c))
    
    # Convert wind speed to m/s
    wind_ms = wind_kmh / 3.6
    
    # Apparent temperature
    at = temp_c + 0.33 * e - 0.70 * wind_ms - 4.00
    
    # Adjust for solar radiation (simplified: less clouds = warmer feel during day)
    # This is a simplified adjustment
    solar_adjustment = (100 - cloud_cover) / 100 * 2  # up to +2°C on clear day
    at += solar_adjustment * 0.5  # dampened effect
    
    return round(at, 1)

def get_comfort_level(feels_like: float) -> str:
    """Map feels-like temperature to comfort level."""
    if feels_like < -15:
        return "Extreme Cold"
    elif feels_like < -5:
        return "Very Cold"
    elif feels_like < 5:
        return "Cold"
    elif feels_like < 12:
        return "Cool"
    elif feels_like < 18:
        return "Mild"
    elif feels_like < 24:
        return "Comfortable"
    elif feels_like < 28:
        return "Warm"
    elif feels_like < 33:
        return "Hot"
    else:
        return "Extreme Heat"

def get_discomfort_factors(weather: WeatherData) -> list[str]:
    """Identify factors that make it uncomfortable."""
    factors = []
    
    if weather.wind_speed > 20:
        factors.append(f"Strong wind ({weather.wind_speed:.0f} km/h)")
    elif weather.wind_speed > 10:
        factors.append(f"Breezy ({weather.wind_speed:.0f} km/h)")
    
    if weather.humidity > 80:
        factors.append(f"Very humid ({weather.humidity:.0f}%)")
    elif weather.humidity > 65:
        factors.append(f"Humid ({weather.humidity:.0f}%)")
    elif weather.humidity < 30:
        factors.append(f"Very dry ({weather.humidity:.0f}%)")
    
    if weather.precipitation > 0:
        factors.append(f"Precipitation ({weather.precipitation:.1f} mm)")
    
    if weather.uv_index >= 8:
        factors.append(f"Very high UV ({weather.uv_index:.0f})")
    elif weather.uv_index >= 6:
        factors.append(f"High UV ({weather.uv_index:.0f})")
    
    return factors

def analyze_weather(weather: WeatherData) -> PerceivedWeather:
    """
    Main function: analyze weather and return perceived conditions.
    """
    wind_chill = calculate_wind_chill(weather.temperature, weather.wind_speed)
    heat_index = calculate_heat_index(weather.temperature, weather.humidity)
    
    # Use the most relevant metric
    if weather.temperature <= 10:
        feels_like = calculate_apparent_temperature(
            weather.temperature, 
            weather.humidity, 
            weather.wind_speed,
            weather.cloud_cover
        )
        # Blend with wind chill for cold conditions
        feels_like = (feels_like + wind_chill) / 2
    elif weather.temperature >= 27:
        feels_like = calculate_apparent_temperature(
            weather.temperature, 
            weather.humidity, 
            weather.wind_speed,
            weather.cloud_cover
        )
        # Blend with heat index for hot conditions
        feels_like = (feels_like + heat_index) / 2
    else:
        feels_like = calculate_apparent_temperature(
            weather.temperature, 
            weather.humidity, 
            weather.wind_speed,
            weather.cloud_cover
        )
    
    return PerceivedWeather(
        actual_temp=weather.temperature,
        feels_like=round(feels_like, 1),
        wind_chill=wind_chill,
        heat_index=heat_index,
        comfort_level=get_comfort_level(feels_like),
        discomfort_factors=get_discomfort_factors(weather)
    )


# Test
if __name__ == "__main__":
    # Simulate cold windy day
    test_weather = WeatherData(
        temperature=5,
        humidity=70,
        wind_speed=25,
        precipitation=0,
        cloud_cover=60,
        uv_index=2,
        description="Cloudy"
    )
    
    result = analyze_weather(test_weather)
    print(f"Actual: {result.actual_temp}°C")
    print(f"Feels like: {result.feels_like}°C")
    print(f"Comfort level: {result.comfort_level}")
    print(f"Discomfort factors: {result.discomfort_factors}")

