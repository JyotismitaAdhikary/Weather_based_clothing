import requests
from dataclasses import dataclass
from typing import Optional

@dataclass
class WeatherData:
    temperature: float        # °C
    humidity: float           # %
    wind_speed: float         # km/h
    precipitation: float      # mm
    cloud_cover: float        # %
    uv_index: float
    description: str
    
    def to_dict(self):
        return {
            'temperature': self.temperature,
            'humidity': self.humidity,
            'wind_speed': self.wind_speed,
            'precipitation': self.precipitation,
            'cloud_cover': self.cloud_cover,
            'uv_index': self.uv_index
        }

def get_weather(latitude: float, longitude: float) -> Optional[WeatherData]:
    """
    Fetch current weather from Open-Meteo API (free, no key needed).
    """
    url = "https://api.open-meteo.com/v1/forecast"
    
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": [
            "temperature_2m",
            "relative_humidity_2m", 
            "precipitation",
            "cloud_cover",
            "wind_speed_10m",
            "uv_index"
        ],
        "wind_speed_unit": "kmh",
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        current = data["current"]
        
        return WeatherData(
            temperature=current["temperature_2m"],
            humidity=current["relative_humidity_2m"],
            wind_speed=current["wind_speed_10m"],
            precipitation=current["precipitation"],
            cloud_cover=current["cloud_cover"],
            uv_index=current["uv_index"],
            description=_get_description(current)
        )
    except Exception as e:
        print(f"Error fetching weather: {e}")
        return None

def _get_description(current: dict) -> str:
    """Generate simple weather description."""
    if current["precipitation"] > 0:
        return "Rainy"
    elif current["cloud_cover"] > 70:
        return "Cloudy"
    elif current["cloud_cover"] > 30:
        return "Partly cloudy"
    else:
        return "Clear"

def get_coordinates(city: str) -> tuple[float, float]:
    """
    Get coordinates for a city using Open-Meteo Geocoding API.
    """
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": city, "count": 1}
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if "results" in data and len(data["results"]) > 0:
            result = data["results"][0]
            return result["latitude"], result["longitude"]
    except Exception as e:
        print(f"Error geocoding: {e}")
    
    return None, None


# Quick test
if __name__ == "__main__":
    lat, lon = get_coordinates("Warsaw")
    print(f"Warsaw coordinates: {lat}, {lon}")
    
    weather = get_weather(lat, lon)
    if weather:
        print(f"\nCurrent weather in Warsaw:")
        print(f"  Temperature: {weather.temperature}°C")
        print(f"  Humidity: {weather.humidity}%")
        print(f"  Wind: {weather.wind_speed} km/h")
        print(f"  Conditions: {weather.description}")

