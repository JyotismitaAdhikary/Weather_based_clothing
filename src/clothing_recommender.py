import json
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import numpy as np
#import feels_like
#import weather_api 
from feels_like import * #PerceivedWeather
from weather_api import * #WeatherData

@dataclass
class ClothingRecommendation:
    warmth_level: int           # 1-10 scale
    layers: list[str]
    accessories: list[str]
    footwear: str
    special_items: list[str]    # umbrella, sunglasses, etc.
    tips: list[str]
    confidence: float           # 0-1, higher if ML model is used

# Clothing database organized by warmth level
CLOTHING_DB = {
    # Warmth level 1: Extreme heat (feels like > 35°C)
    1: {
        "layers": ["Light breathable t-shirt or tank top", "Shorts or light skirt"],
        "accessories": ["Sun hat", "Sunglasses"],
        "footwear": "Sandals or breathable sneakers",
        "tips": ["Stay hydrated", "Seek shade when possible", "Use sunscreen"]
    },
    # Warmth level 2: Hot (feels like 28-35°C)
    2: {
        "layers": ["Light cotton t-shirt", "Shorts or light pants"],
        "accessories": ["Sunglasses", "Optional cap"],
        "footwear": "Breathable sneakers or sandals",
        "tips": ["Light colors reflect heat", "Stay hydrated"]
    },
    # Warmth level 3: Warm (feels like 24-28°C)
    3: {
        "layers": ["T-shirt or light blouse", "Light pants or skirt"],
        "accessories": ["Optional sunglasses"],
        "footwear": "Sneakers or casual shoes",
        "tips": ["Comfortable weather for most activities"]
    },
    # Warmth level 4: Comfortable (feels like 18-24°C)
    4: {
        "layers": ["Long-sleeve shirt or light sweater", "Jeans or casual pants"],
        "accessories": [],
        "footwear": "Sneakers or casual shoes",
        "tips": ["Perfect layering weather"]
    },
    # Warmth level 5: Mild (feels like 12-18°C)
    5: {
        "layers": ["Long-sleeve shirt", "Light jacket or cardigan", "Jeans"],
        "accessories": ["Light scarf optional"],
        "footwear": "Closed shoes",
        "tips": ["Bring a layer in case it gets cooler"]
    },
    # Warmth level 6: Cool (feels like 5-12°C)
    6: {
        "layers": ["Base layer or t-shirt", "Sweater or fleece", "Light jacket", "Jeans or warm pants"],
        "accessories": ["Light scarf"],
        "footwear": "Closed shoes or boots",
        "tips": ["Layering is key"]
    },
    # Warmth level 7: Cold (feels like -5 to 5°C)
    7: {
        "layers": ["Thermal base layer", "Warm sweater", "Winter jacket", "Warm pants"],
        "accessories": ["Scarf", "Light gloves", "Beanie or warm hat"],
        "footwear": "Insulated boots or warm shoes",
        "tips": ["Cover extremities", "Dress in layers"]
    },
    # Warmth level 8: Very cold (feels like -15 to -5°C)
    8: {
        "layers": ["Thermal base layer", "Fleece mid-layer", "Heavy winter coat", "Insulated pants"],
        "accessories": ["Warm scarf", "Insulated gloves", "Warm hat covering ears"],
        "footwear": "Insulated winter boots",
        "tips": ["Minimize exposed skin", "Layer up"]
    },
    # Warmth level 9: Extreme cold (feels like -25 to -15°C)
    9: {
        "layers": ["Thermal underwear", "Fleece layer", "Down jacket", "Windproof outer shell", "Snow pants"],
        "accessories": ["Balaclava or face covering", "Heavy insulated gloves", "Warm hat"],
        "footwear": "Heavy insulated boots with warm socks",
        "tips": ["Limit time outdoors", "Watch for frostbite signs"]
    },
    # Warmth level 10: Dangerous cold (feels like < -25°C)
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

def get_special_items(weather: WeatherData, perceived: PerceivedWeather) -> list[str]:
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
    user_preference: str = "normal"  # "runs_cold", "normal", "runs_warm"
) -> ClothingRecommendation:
    """
    Generate clothing recommendation based on weather and user preference.
    """
    # Base warmth level from feels-like temperature
    warmth_level = feels_like_to_warmth_level(perceived.feels_like)
    
    # Adjust for user preference
    if user_preference == "runs_cold":
        warmth_level = min(10, warmth_level + 1)
    elif user_preference == "runs_warm":
        warmth_level = max(1, warmth_level - 1)
    
    # Get base recommendation
    base = CLOTHING_DB[warmth_level]
    
    # Get special items
    special = get_special_items(weather, perceived)
    
    # Compile tips
    tips = base["tips"].copy()
    
    # Add condition-specific tips
    if perceived.discomfort_factors:
        tips.append(f"Note: {', '.join(perceived.discomfort_factors)}")
    
    return ClothingRecommendation(
        warmth_level=warmth_level,
        layers=base["layers"],
        accessories=base["accessories"],
        footwear=base["footwear"],
        special_items=special,
        tips=tips,
        confidence=0.7  # Rule-based confidence
    )


# ============================================================
# ML-ENHANCED RECOMMENDER
# ============================================================

class MLClothingRecommender:
    """
    Machine learning enhanced recommender that learns from user feedback.
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        self.model = None
        self.model_path = model_path or Path("models/clothing_model.pkl")
        self.feedback_path = Path("data/user_feedback.csv")
        self._load_model()
    
    def _load_model(self):
        """Load trained model if exists."""
        try:
            import joblib
            if self.model_path.exists():
                self.model = joblib.load(self.model_path)
                print("ML model loaded successfully")
        except Exception as e:
            print(f"No ML model loaded: {e}")
            self.model = None
    
    def _weather_to_features(self, weather: WeatherData, perceived: PerceivedWeather) -> np.ndarray:
        """Convert weather data to ML features."""
        return np.array([
            weather.temperature,
            weather.humidity,
            weather.wind_speed,
            weather.precipitation,
            weather.cloud_cover,
            weather.uv_index,
            perceived.feels_like,
            perceived.wind_chill,
            perceived.heat_index
        ]).reshape(1, -1)
    
    def predict_warmth_adjustment(
        self, 
        weather: WeatherData, 
        perceived: PerceivedWeather
    ) -> int:
        """
        Predict warmth level adjustment based on learned user preferences.
        Returns adjustment (-2 to +2) to apply to rule-based warmth level.
        """
        if self.model is None:
            return 0  # No adjustment if no model
        
        features = self._weather_to_features(weather, perceived)
        
        try:
            adjustment = self.model.predict(features)[0]
            return int(np.clip(adjustment, -2, 2))
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0
    
    def recommend(
        self, 
        weather: WeatherData, 
        perceived: PerceivedWeather,
        user_preference: str = "normal"
    ) -> ClothingRecommendation:
        """
        Generate ML-enhanced recommendation.
        """
        # Get base recommendation
        base_rec = recommend_clothing(weather, perceived, user_preference)
        
        # Apply ML adjustment if model exists
        if self.model is not None:
            adjustment = self.predict_warmth_adjustment(weather, perceived)
            new_warmth = np.clip(base_rec.warmth_level + adjustment, 1, 10)
            
            if new_warmth != base_rec.warmth_level:
                # Get adjusted recommendation
                adjusted_base = CLOTHING_DB[int(new_warmth)]
                return ClothingRecommendation(
                    warmth_level=int(new_warmth),
                    layers=adjusted_base["layers"],
                    accessories=adjusted_base["accessories"],
                    footwear=adjusted_base["footwear"],
                    special_items=base_rec.special_items,
                    tips=adjusted_base["tips"] + [f"(Personalized based on your history)"],
                    confidence=0.85
                )
        
        return base_rec
    
    def record_feedback(
        self, 
        weather: WeatherData, 
        perceived: PerceivedWeather,
        recommended_warmth: int,
        actual_comfort: str  # "too_cold", "perfect", "too_warm"
    ):
        """
        Record user feedback for model training.
        """
        import pandas as pd
        from datetime import datetime
        
        # Calculate the "correct" warmth level based on feedback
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
        
        # Append to CSV
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        
        df_new = pd.DataFrame([feedback_row])
        
        if self.feedback_path.exists():
            df_existing = pd.read_csv(self.feedback_path)
            df = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df = df_new
        
        df.to_csv(self.feedback_path, index=False)
        print(f"Feedback recorded. Total samples: {len(df)}")
    
    def train_model(self, min_samples: int = 20):
        """
        Train the ML model on collected feedback.
        """
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import cross_val_score
        import joblib
        
        if not self.feedback_path.exists():
            print("No feedback data available for training.")
            return
        
        df = pd.read_csv(self.feedback_path)
        
        if len(df) < min_samples:
            print(f"Need at least {min_samples} samples. Current: {len(df)}")
            return
        
        # Features
        feature_cols = [
            "temperature", "humidity", "wind_speed", "precipitation",
            "cloud_cover", "uv_index", "feels_like", "wind_chill", "heat_index"
        ]
        
        X = df[feature_cols].values
        y = df["adjustment_needed"].values
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        
        # Cross-validation


        # Define cross-validation folds safely
        cv_value = min(5 * (10 - rec.warmth_level), 10)

        # Cross-validation
        scores = cross_val_score(model, X, y, cv=cv_value)

        # Optional: display warmth visually
        warmth_str = f"{'❄️' * rec.warmth_level} ({rec.warmth_level}/10)"
        #scores = cross_val_score(model, X, y, cv=min(5 * (10 - rec.warmth_level)}{'❄️' * rec.warmth_level} ({rec.warmth_level}/10)"))
    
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
            print("  ✅ Thanks! I'll recommend warmer clothes next time in similar conditions.")
            break
        elif choice == "2":
            recommender.record_feedback(weather, perceived, rec.warmth_level, "perfect")
            print("  ✅ Great! Recommendation confirmed.")
            break
        elif choice == "3":
            recommender.record_feedback(weather, perceived, rec.warmth_level, "too_warm")
            print("  ✅ Thanks! I'll recommend lighter clothes next time in similar conditions.")
            break
        elif choice == "4":
            print("  Skipped.")
            break
        print("  Invalid choice.")

def main():
    #print_header()
    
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
    #weather = get_weather(lat, lon)
    weather = get_weather(lat, lon)
    if weather:
        print(f"\nCurrent weather in Warsaw:")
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
        import pandas as pd
        from pathlib import Path
        feedback_path = Path("data/user_feedback.csv")
        if feedback_path.exists():
            df = pd.read_csv(feedback_path)
            if len(df) >= 20 and len(df) % 10 == 0:
                train_choice = input(f"\n🧠 You have {len(df)} feedback samples. Train ML model? (y/n): ").strip().lower()
                if train_choice == 'y':
                    recommender.train_model()
    
    print("\n" + "=" * 60)
    print("  Stay comfortable! 👋")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()

