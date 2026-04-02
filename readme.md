# Weather-Based Clothing Recommender

A small project that suggests what to wear based on real-time weather conditions and how they actually *feel*, not just temperature.

Instead of relying only on raw temperature, the model takes into account:
- humidity
- wind speed
- cloud cover
- UV index

and converts them into a "perceived weather" estimate before making recommendations.

---

##  How it works

1. **City input**
   - User enters a city name

2. **Geocoding**
   - The city is converted into latitude/longitude using Open-Meteo

3. **Weather data**
   - Current weather is fetched from the Open-Meteo API

4. **Perceived weather**
   - A custom model estimates how the weather actually feels

5. **ML model**
   - A Random Forest model predicts clothing adjustments

6. **Output**
   - Suggested layers, accessories, footwear, and tips

---
---

## Dependencies

The project uses a small set of standard scientific Python libraries:

- **numpy** – for numerical operations  
- **scikit-learn** – for the Random Forest model and cross-validation  
- **requests** – to fetch weather and geocoding data from the Open-Meteo API  
- **dataclasses** – to structure weather and recommendation data (built-in for Python ≥3.7)  
- **pathlib** – for handling file paths (standard library)  
- **json** – for reading/writing data (standard library)  

---
## Running the project

```bash
python test.py
