#!/usr/bin/env python3
"""
Weather-Based Clothing Advisor
All-in-one script combining weather API, feels-like calculations,
and clothing recommendations.
"""

import sys
import math
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from datetime import datetime

# ============================================================
# WEATHER API
# ============================================================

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
    """Fetch current weather from Open-Meteo API (free, no key needed)."""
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

def get_coordinates(city: str) -> tuple:
    """Get coordinates for a city using Open-Meteo Geocoding API."""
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

# ============================================================
# FEELS-LIKE CALCULATIONS
# ============================================================

@dataclass
class PerceivedWeather:
    actual_temp: float
    feels_like: float
    wind_chill: float
    heat_index: float
    comfort_level: str
    discomfort_factors: list

def calculate_wind_chill(temp_c: float, wind_kmh: float) -> float:
    """Calculate wind chill (valid for temps <= 10°C and wind >= 4.8 km/h)."""
    if temp_c > 10 or wind_kmh < 4.8:
        return temp_c
    
    wind_chill = (
        13.12 
        + 0.6215 * temp_c 
        - 11.37 * (wind_kmh ** 0.16) 
        + 0.3965 * temp_c * (wind_kmh ** 0.16)
    )
    return round(wind_chill, 1)

def calculate_heat_index(temp_c: float, humidity: float) -> float:
    """Calculate heat index (valid for temps >= 27°C and humidity >= 40%)."""
    if temp_c < 27 or humidity < 40:
        return temp_c
    
    temp_f = temp_c * 9/5 + 32
    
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
    
    return round((hi - 32) * 5/9, 1)

def calculate_apparent_temperature(
    temp_c: float, 
    humidity: float, 
    wind_kmh: float,
    cloud_cover: float = 50
) -> float:
    """Calculate apparent temperature using Australian BOM formula."""
    e = (humidity / 100) * 6.105 * math.exp((17.27 * temp_c) / (237.7 + temp_c))
    wind_ms = wind_kmh / 3.6
    at = temp_c + 0.33 * e - 0.70 * wind_ms - 4.00
    solar_adjustment = (100 - cloud_cover) / 100 * 2
    at += solar_adjustment * 0.5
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

def get_discomfort_factors(weather: WeatherData) -> list:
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
    """Analyze weather and return perceived conditions."""
    wind_chill = calculate_wind_chill(weather.temperature, weather.wind_speed)
    heat_index = calculate_heat_index(weather.temperature, weather.humidity)
    
    if weather.temperature <= 10:
        feels_like = calculate_apparent_temperature(
            weather.temperature, weather.humidity, 
            weather.wind_speed, weather.cloud_cover
        )
        feels_like = (feels_like + wind_chill) / 2
    elif weather.temperature >= 27:
        feels_like = calculate_apparent_temperature(
            weather.temperature, weather.humidity, 
            weather.wind_speed, weather.cloud_cover
        )
        feels_like = (feels_like + heat_index) / 2
    else:
        feels_like = calculate_apparent_temperature(
            weather.temperature, weather.humidity, 
            weather.wind_speed, weather.cloud_cover
        )
    
    return PerceivedWeather(
        actual_temp=weather.temperature,
        feels_like=round(feels_like, 1),
        wind_chill=wind_chill,
        heat_index=heat_index,
        comfort_level=get_comfort_level(feels_like),
        discomfort_factors=get_discomfort_factors(weather)
    )

# ============================================================
# CLOTHING RECOMMENDER
# ============================================================

@dataclass
class ClothingRecommendation:
    warmth_level: int
    layers: list
    accessories: list
    footwear: str
    special_items: list
    tips: list
    confidence: float

CLOTHING_DB = {
    1: {
        "layers": ["Light breathable t-shirt or tank top", "Shorts or light skirt"],
        "accessories": ["Sun hat", "Sunglasses"],
        "footwear": "Sandals or breathable sneakers",
        "tips": ["Stay hydrated", "Seek shade when possible", "Use sunscreen"]
    },
    2: {
        "layers": ["Light cotton t-shirt", "Shorts or light pants"],
        "accessories": ["Sunglasses", "Optional cap"],
        "footwear": "Breathable sneakers or sandals",
        "tips": ["Light colors reflect heat", "Stay hydrated"]
    },
    3: {
        "layers": ["T-shirt or light blouse", "Light pants or skirt"],
        "accessories": ["Optional sunglasses"],
        "footwear": "Sneakers or casual shoes",
        "tips": ["Comfortable weather for most activities"]
    },
    4: {
        "layers": ["Long-sleeve shirt or light sweater", "Jeans or casual pants"],
        "accessories": [],
        "footwear": "Sneakers or casual shoes",
        "tips": ["Perfect layering weather"]
    },
    5: {
        "layers": ["Long-sleeve shirt", "Light jacket or cardigan", "Jeans"],
        "accessories": ["Light scarf optional"],
        "footwear": "Closed shoes",
        "tips": ["Bring a layer in case it gets cooler"]
    },
    6: {
        "layers": ["Base layer or t-shirt", "Sweater or fleece", "Light jacket", "Jeans or warm pants"],
        "accessories": ["Light scarf"],
        "footwear": "Closed shoes or boots",
        "tips": ["Layering is key"]
    },
    7: {
        "layers": ["Thermal base layer", "Warm sweater", "Winter jacket", "Warm pants"],
        "accessories": ["Scarf", "Light gloves", "Beanie or warm hat"],
        "footwear": "Insulated boots or warm shoes",
        "tips": ["Cover extremities", "Dress in layers"]
    },
    8: {
        "layers": ["Thermal base layer", "Fleece mid-layer", "Heavy winter coat", "Insulated pants"],
        "accessories": ["Warm scarf", "Insulated gloves", "Warm hat covering ears"],
        "footwear": "Insulated winter boots",
        "tips": ["Minimize exposed skin", "Layer up"]
    },
    9: {
        "layers": ["Thermal underwear", "Fleece layer", "Down jacket", "Windproof outer shell", "Snow pants"],
        "accessories": ["Balaclava or face covering", "Heavy insulated gloves", "Warm hat"],
        "footwear": "Heavy insulated boots with warm socks",
        "tips": ["Limit time outdoors", "Watch for frostbite signs"]
    },
    10: {
        "layers": ["Full thermal base layer", "Multiple insulating layers", "Arctic-rated coat", "Insulated snow pants"],
        "accessories": ["Full face protection", "Arctic gloves", "Insulated hood"],
        "footwear": "Arctic-rated boots with multiple sock layers",
        "tips": ["Avoid going outside if possible", "Frostbite can occur in minutes"]
    }
}

def feels_like_to_warmth_level(feels_like: float) -> int:
    """Convert feels-like temperature to warmth level (1-10)."""
    if feels_like > 35:
        return 1
    elif feels_like > 28:
        return 2
    elif feels_like > 24:
        return 3
    elif feels_like > 18:
        return 4
    elif feels_like > 12:
        return 5
    elif feels_like > 5:
        return 6
    elif feels_like > -5:
        return 7
    elif feels_like > -15:
        return 8
    elif feels_like > -25:
        return 9
    else:
        return 10

def get_special_items(weather: WeatherData, perceived: PerceivedWeather) -> list:
    """Determine special items based on conditions."""
    items = []
    
    if weather.precipitation > 0:
        items.append("☔ Umbrella or rain jacket")
    if weather.uv_index >= 6:
        items.append("🧴 Sunscreen (SPF 30+)")
    if weather.uv_index >= 3:
        items.append("🕶️ Sunglasses")
    if weather.wind_speed > 30:
        items.append("🧥 Windproof outer layer")
    if weather.humidity < 30 and perceived.feels_like < 10:
        items.append("💧 Lip balm / moisturizer (dry air)")
    
    return items

def recommend_clothing(
    weather: WeatherData, 
    perceived: PerceivedWeather,
    user_preference: str = "normal"
) -> ClothingRecommendation:
    """Generate clothing recommendation based on weather and user preference."""
    warmth_level = feels_like_to_warmth_level(perceived.feels_like)
    
    if user_preference == "runs_cold":
        warmth_level = min(10, warmth_level + 1)
    elif user_preference == "runs_warm":
        warmth_level = max(1, warmth_level - 1)
    
    base = CLOTHING_DB[warmth_level]
    special = get_special_items(weather, perceived)
    tips = base["tips"].copy()
    
    if perceived.discomfort_factors:
        tips.append(f"Note: {', '.join(perceived.discomfort_factors)}")
    
    return ClothingRecommendation(
        warmth_level=warmth_level,
        layers=base["layers"],
        accessories=base["accessories"],
        footwear=base["footwear"],
        special_items=special,
        tips=tips,
        confidence=0.7
    )

# ============================================================
# ML RECOMMENDER (learns from feedback)
# ============================================================

class MLClothingRecommender:
    """ML-enhanced recommender that learns from user feedback."""
    
    def __init__(self):
        self.model = None
        self.model_path = Path("models/clothing_model.pkl")
        self.feedback_path = Path("data/user_feedback.csv")
        self._load_model()
    
    def _load_model(self):
        """Load trained model if exists."""
        try:
            import joblib
            if self.model_path.exists():
                self.model = joblib.load(self.model_path)
                print("✅ ML model loaded")
        except Exception:
            self.model = None
    
    def _weather_to_features(self, weather: WeatherData, perceived: PerceivedWeather) -> np.ndarray:
        """Convert weather data to ML features."""
        return np.array([
            weather.temperature, weather.humidity, weather.wind_speed,
            weather.precipitation, weather.cloud_cover, weather.uv_index,
            perceived.feels_like, perceived.wind_chill, perceived.heat_index
        ]).reshape(1, -1)
    
    def predict_warmth_adjustment(self, weather: WeatherData, perceived: PerceivedWeather) -> int:
        """Predict warmth adjustment based on learned preferences."""
        if self.model is None:
            return 0
        
        features = self._weather_to_features(weather, perceived)
        try:
            adjustment = self.model.predict(features)[0]
            return int(np.clip(adjustment, -2, 2))
        except Exception:
            return 0
    
    def recommend(self, weather: WeatherData, perceived: PerceivedWeather, 
                  user_preference: str = "normal") -> ClothingRecommendation:
        """Generate ML-enhanced recommendation."""
        base_rec = recommend_clothing(weather, perceived, user_preference)
        
        if self.model is not None:
            adjustment = self.predict_warmth_adjustment(weather, perceived)
            new_warmth = int(np.clip(base_rec.warmth_level + adjustment, 1, 10))
            
            if new_warmth != base_rec.warmth_level:
                adjusted_base = CLOTHING_DB[new_warmth]
                return ClothingRecommendation(
                    warmth_level=new_warmth,
                    layers=adjusted_base["layers"],
                    accessories=adjusted_base["accessories"],
                    footwear=adjusted_base["footwear"],
                    special_items=base_rec.special_items,
                    tips=adjusted_base["tips"] + ["(Personalized based on your history)"],
                    confidence=0.85
                )
        
        return base_rec
    
    def record_feedback(self, weather: WeatherData, perceived: PerceivedWeather,
                        recommended_warmth: int, actual_comfort: str):
        """Record user feedback for model training."""
        if actual_comfort == "too_cold":
            correct_warmth = recommended_warmth + 1
        elif actual_comfort == "too_warm":
            correct_warmth = recommended_warmth - 1
        else:
            correct_warmth = recommended_warmth
        
        feedback_row = {
            "timestamp": datetime.now().isoformat(),
            "temperature": weather.temperature,
            "humidity": weather.humidity,
            "wind_speed": weather.wind_speed,
            "precipitation": weather.precipitation,
            "cloud_cover": weather.cloud_cover,
            "uv_index": weather.uv_index,
            "feels_like": perceived.feels_like,
            "wind_chill": perceived.wind_chill,
            "heat_index": perceived.heat_index,
            "recommended_warmth": recommended_warmth,
            "actual_comfort": actual_comfort,
            "correct_warmth": correct_warmth,
            "adjustment_needed": correct_warmth - recommended_warmth
        }
        
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        df_new = pd.DataFrame([feedback_row])
        
        if self.feedback_path.exists():
            df_existing = pd.read_csv(self.feedback_path)
            df = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df = df_new
        
        df.to_csv(self.feedback_path, index=False)
        print(f"✅ Feedback recorded. Total samples: {len(df)}")
    
    def train_model(self, min_samples: int = 20):
        """Train the ML model on collected feedback."""
        from sklearn.ensemble import RandomForestRegressor
        import joblib
        
        if not self.feedback_path.exists():
            print("❌ No feedback data available.")
            return
        
        df = pd.read_csv(self.feedback_path)
        
        if len(df) < min_samples:
            print(f"❌ Need at least {min_samples} samples. Current: {len(df)}")
            return
        
        feature_cols = [
            "temperature", "humidity", "wind_speed", "precipitation",
            "cloud_cover", "uv_index", "feels_like", "wind_chill", "heat_index"
        ]
        
        X = df[feature_cols].values
        y = df["adjustment_needed"].values
        
        model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X, y)
        
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.model_path)
        self.model = model
        print(f"✅ Model trained on {len(df)} samples and saved!")

# ============================================================
# MAIN APPLICATION
# ============================================================

def print_header():
    print("\n" + "=" * 60)
    print("  🧥 WHAT SHOULD I WEAR TODAY?")
    print("  Smart clothing recommendations based on how it FEELS")
    print("=" * 60)

def print_weather(weather: WeatherData, perceived: PerceivedWeather):
    print("\n" + "-" * 60)
    print("  📊 CURRENT CONDITIONS")
    print("-" * 60)
    print(f"  🌡️  Temperature:    {weather.temperature}°C")
    print(f"  🤔 Feels like:     {perceived.feels_like}°C")
    print(f"  💧 Humidity:       {weather.humidity}%")
    print(f"  💨 Wind:           {weather.wind_speed} km/h")
    print(f"  ☁️  Cloud cover:    {weather.cloud_cover}%")
    print(f"  ☀️  UV Index:       {weather.uv_index}")
    print(f"  🌤️  Conditions:     {weather.description}")
    print(f"  😊 Comfort level:  {perceived.comfort_level}")
    
    if perceived.discomfort_factors:
        print(f"\n  ⚠️  Discomfort factors:")
        for factor in perceived.discomfort_factors:
            print(f"      • {factor}")

def print_recommendation(rec: ClothingRecommendation):
    print("\n" + "-" * 60)
    print("  👕 CLOTHING RECOMMENDATION")
    print("-" * 60)
    
    warmth_bar = "🔥" * (10 - rec.warmth_level) + "❄️" * rec.warmth_level
    print(f"\n  Warmth level: {warmth_bar} ({rec.warmth_level}/10)")
    
    print(f"\n  📦 LAYERS:")
    for layer in rec.layers:
        print(f"      • {layer}")
    
    if rec.accessories:
        print(f"\n  🧣 ACCESSORIES:")
        for acc in rec.accessories:
            print(f"      • {acc}")
    
    print(f"\n  👟 FOOTWEAR:")
    print(f"      • {rec.footwear}")
    
    if rec.special_items:
        print(f"\n  🎒 DON'T FORGET:")
        for item in rec.special_items:
            print(f"      • {item}")
    
    print(f"\n  💡 TIPS:")
    for tip in rec.tips:
        print(f"      • {tip}")

def get_user_preference() -> str:
    """Ask user about their temperature sensitivity."""
    print("\n🌡️  How do you usually feel?")
    print("  1. I tend to feel cold (need more warmth)")
    print("  2. Normal")
    print("  3. I tend to feel warm (need less warmth)")
    
    while True:
        choice = input("  Enter 1, 2, or 3 [default: 2]: ").strip()
        if choice == "" or choice == "2":
            return "normal"
        elif choice == "1":
            return "runs_cold"
        elif choice == "3":
            return "runs_warm"
        print("  Invalid choice. Please enter 1, 2, or 3.")

def collect_feedback(recommender: MLClothingRecommender, weather: WeatherData, 
                     perceived: PerceivedWeather, rec: ClothingRecommendation):
    """Collect feedback after the user goes outside."""
    print("\n📝 FEEDBACK (helps improve recommendations)")
    print("-" * 40)
    print("  After going outside, how did you feel?")
    print("  1. Too cold - needed more layers")
    print("  2. Perfect - recommendation was spot on")
    print("  3. Too warm - needed fewer layers")
    print("  4. Skip feedback")
    
    while True:
        choice = input("  Enter 1, 2, 3, or 4: ").strip()
        if choice == "1":
            recommender.record_feedback(weather, perceived, rec.warmth_level, "too_cold")
            print("  ✅ Thanks! I'll recommend warmer clothes next time.")
            break
        elif choice == "2":
            recommender.record_feedback(weather, perceived, rec.warmth_level, "perfect")
            print("  ✅ Great! Recommendation confirmed.")
            break
        elif choice == "3":
            recommender.record_feedback(weather, perceived, rec.warmth_level, "too_warm")
            print("  ✅ Thanks! I'll recommend lighter clothes next time.")
            break
        elif choice == "4":
            print("  Skipped.")
            break
        print("  Invalid choice.")

def main():
    print_header()
    
    # Get location
    city = input("\n📍 Enter your city (or press Enter for Warsaw): ").strip()
    if not city:
        city = "Warsaw"
    
    # Get coordinates
    print(f"\n🔍 Looking up {city}...")
    lat, lon = get_coordinates(city)
    
    if lat is None:
        print(f"❌ Could not find coordinates for '{city}'")
        sys.exit(1)
    
    print(f"   Found: {lat:.2f}°N, {lon:.2f}°E")
    
    # Fetch weather
    print("\n🌤️  Fetching current weather...")
    weather = get_weather(lat, lon)
    
    if weather is None:
        print("❌ Could not fetch weather data")
        sys.exit(1)
    
    # Analyze perceived temperature
    perceived = analyze_weather(weather)
    
    # Print weather info
    print_weather(weather, perceived)
    
    # Get user preference
    preference = get_user_preference()
    
    # Initialize ML recommender
    recommender = MLClothingRecommender()
    
    # Get recommendation
    recommendation = recommender.recommend(weather, perceived, preference)
    
    # Print recommendation
    print_recommendation(recommendation)
    
    # Option to provide feedback
    feedback_choice = input("\n🔄 Would you like to provide feedback later? (y/n): ").strip().lower()
    if feedback_choice == 'y':
        input("\nPress Enter after you've been outside to provide feedback...")
        collect_feedback(recommender, weather, perceived, recommendation)
        
        # Offer to retrain if enough samples
        if recommender.feedback_path.exists():
            df = pd.read_csv(recommender.feedback_path)
            if len(df) >= 20 and len(df) % 10 == 0:
                train_choice = input(f"\n🧠 You have {len(df)} samples. Train ML model? (y/n): ").strip().lower()
                if train_choice == 'y':
                    recommender.train_model()
    
    print("\n" + "=" * 60)
    print("  Stay comfortable! 👋")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()

