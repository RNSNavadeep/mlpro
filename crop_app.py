import streamlit as st
import pandas as pd
import joblib
import os

# Set page configuration with a premium look
st.set_page_config(
    page_title="🌾 Smart Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern visual design and premium look
st.markdown("""
<style>
    .main {
        background-color: #f5f7f8;
    }
    .reportview-container {
        background: #f5f7f8;
    }
    h1 {
        color: #1e4d2b;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
    }
    h3 {
        color: #2e6f40;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    .stButton>button {
        background-color: #2e6f40;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #1e4d2b;
        box-shadow: 0 4px 12px rgba(46, 111, 64, 0.3);
        transform: translateY(-2px);
    }
    .card {
        background-color: white;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 20px;
        border-left: 5px solid #2e6f40;
    }
    .metric-label {
        font-weight: 600;
        color: #4a5568;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.title("🌾 Smart Crop Recommendation System")
st.markdown("### Optimize your agricultural yield with precision machine learning")
st.write("This application uses the trained Random Forest classifier to recommend the ideal crop to grow based on specific soil properties and environmental factors.")

# Sidebar for Info & Details
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1592417817098-8f3d6eb19675?auto=format&fit=crop&q=80&w=400", use_container_width=True)
    st.markdown("## About the System")
    st.write("""
    Using precise parameters helps prevent crop failure and maximize yield. 
    Adjust the values in the dashboard to represent your soil test results and local weather reports.
    """)
    st.markdown("---")
    st.markdown("### Inputs Required:")
    st.markdown("""
    - **N-P-K ratios:** Primary macronutrients needed by crops.
    - **Temperature:** Ambient air temperature.
    - **Humidity:** Water vapor content in the air.
    - **pH:** Acidity/alkalinity of your soil (optimum is usually 6.0 - 7.5).
    - **Rainfall:** Annual average rainfall in the region.
    """)

# Load Model
@st.cache_resource
def load_model():
    model_path = "model1.joblib"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.error("⚠️ **Model file `model1.joblib` not found!** Please ensure you have run `train1.py` successfully to generate the model file.")
else:
    # Creating input layout
    st.markdown("<div class='card'><h3>🧪 Enter Soil & Environmental Metrics</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("<p class='metric-label'>Primary Soil Nutrients (NPK)</p>", unsafe_allow_html=True)
        n = st.number_input("Nitrogen (N) ratio in soil", min_value=0, max_value=200, value=90, help="Nitrogen is essential for leaf growth.")
        p = st.number_input("Phosphorus (P) ratio in soil", min_value=0, max_value=200, value=42, help="Phosphorus supports root development and flowering.")
        k = st.number_input("Potassium (K) ratio in soil", min_value=0, max_value=300, value=43, help="Potassium enhances disease resistance and overall plant health.")
        
    with col2:
        st.markdown("<p class='metric-label'>Environmental Factors</p>", unsafe_allow_html=True)
        temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=20.8, format="%.2f", help="Average local temperature.")
        humidity = st.number_input("Relative Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, format="%.2f", help="Average relative humidity.")
        
    with col3:
        st.markdown("<p class='metric-label'>Soil & Weather</p>", unsafe_allow_html=True)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, format="%.2f", help="Soil pH measures acidity/alkalinity. 7.0 is neutral.")
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.9, format="%.2f", help="Average localized rainfall.")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Predict button
    if st.button("🔮 Predict Best Crop"):
        # Create input dataframe matching feature names
        input_data = pd.DataFrame({
            "N": [n],
            "P": [p],
            "K": [k],
            "temperature": [temp],
            "humidity": [humidity],
            "ph": [ph],
            "rainfall": [rainfall]
        })
        
        try:
            prediction = model.predict(input_data)
            predicted_crop = prediction[0]
            
            # Display Prediction
            st.markdown("---")
            st.subheader("🎉 Prediction Result")
            st.success(f"The recommended crop to grow in these conditions is: **{predicted_crop.upper()}**")
            
            # Custom crop details/tips based on crop type
            st.markdown("### 💡 Recommendations & Insights")
            
            crop_tips = {
                "rice": "Rice requires high rainfall or heavy irrigation and consistent warmth. Clayey or loamy soils that hold water are ideal.",
                "maize": "Maize grows best in well-drained, fertile soils with plenty of sunlight. It requires moderate water and nitrogen-rich soil.",
                "chickpea": "Chickpeas thrive in cool weather and dry conditions. They are sensitive to waterlogging and grow well in light to medium soils.",
                "kidneybeans": "Kidney beans require moderate warmth and dry, sandy loam soil with good drainage.",
                "pigeonpeas": "Pigeon peas are drought-resistant and can grow in poor soils, but they require good drainage.",
                "mothbeans": "Moth beans are exceptionally heat and drought-tolerant, making them ideal for arid regions.",
                "mungbean": "Mung beans grow quickly and require warm conditions. They can adapt to various soil types but need good drainage.",
                "blackgram": "Black gram is a warm-season crop that thrives in loamy soils with moderate moisture.",
                "lentil": "Lentils prefer cool temperatures and are highly sensitive to waterlogging. They grow well in clay loam soils.",
                "pomegranate": "Pomegranates prefer hot, dry summers and cool winters. They are highly adaptable to different soil types.",
                "banana": "Bananas need hot, humid tropical climates and deep, well-draining soil rich in organic matter.",
                "mango": "Mangos prefer tropical/subtropical climates with distinct dry seasons. They grow best in deep loam soils.",
                "grapes": "Grapes require dry, warm climates with plenty of sunlight and deep, well-drained soil.",
                "watermelon": "Watermelons need plenty of heat, sunshine, and sandy, well-drained soils.",
                "muskmelon": "Muskmelons require warm, dry weather and fertile, sandy-loam soils.",
                "apple": "Apples require cool temperatures (temperate climates) and deep, well-drained loam soil.",
                "orange": "Oranges need subtropical climates with mild winters and well-drained, sandy-loam or clay-loam soils.",
                "papaya": "Papayas require hot, humid climates and rich, well-drained soils. They are very sensitive to frost and waterlogging.",
                "coconut": "Coconuts thrive in coastal, tropical climates with high humidity, rainfall, and sandy soil.",
                "cotton": "Cotton requires a warm climate, moderate rainfall, and deep, fertile clayey soils.",
                "jute": "Jute is a water-loving crop that thrives in hot, humid climates and fertile alluvial soils.",
                "coffee": "Coffee grows best in cool, humid upland climates with rich, organic, acidic soils."
            }
            
            crop_name = str(predicted_crop).lower()
            if crop_name in crop_tips:
                st.info(crop_tips[crop_name])
            else:
                st.info("Ensure proper irrigation and fertilisation based on soil health reports for the recommended crop.")
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            st.info("Please verify that the trained model expects the exact features: N, P, K, temperature, humidity, ph, rainfall.")
