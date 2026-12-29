import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="AquaCore - AI Water Intelligence Platform",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 100%);
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(18, 25, 45, 0.7);
        border-radius: 14px;
        padding: 1rem;
        border: 1px solid rgba(0, 180, 255, 0.2);
        backdrop-filter: blur(10px);
    }
    
    /* Status indicators */
    .safe-status {
        color: #00e59b;
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    .danger-status {
        color: #ff4b4b;
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    /* Custom button */
    .stButton > button {
        background: linear-gradient(135deg, #0077cc, #00b4ff);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
        border-radius: 8px;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(8, 21, 37, 0.95);
    }
</style>
""", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        return joblib.load('model.pkl')
    except Exception as e:
        st.error(f"Could not load model.pkl: {e}")
        return None

# WHO Standards
WHO_STANDARDS = {
    'pH': (6.5, 8.5, ''),
    'Hardness': (0, 500, 'mg/L'),
    'Total Dissolved Solids': (0, 1000, 'mg/L'),
    'Chloramines': (0, 4, 'mg/L'),
    'Sulfate': (0, 250, 'mg/L'),
    'Conductivity': (0, 400, 'μS/cm'),
    'Organic Carbon': (0, 2, 'mg/L'),
    'Trihalomethanes': (0, 80, 'μg/L'),
    'Turbidity': (0, 1, 'NTU')
}

# Prediction function
def predict_water_quality(model, params):
    """Make prediction using loaded model or heuristic rules"""
    
    if model is not None:
        try:
            # Prepare features in the right order
            features = np.array([[
                params['pH'],
                params['Hardness'],
                params['Total Dissolved Solids'],
                params['Chloramines'],
                params['Sulfate'],
                params['Conductivity'],
                params['Organic Carbon'],
                params['Trihalomethanes'],
                params['Turbidity']
            ]])
            
            # Make prediction
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]
            classes = list(model.classes_)
            if 0 not in classes or 1 not in classes:
                raise ValueError("Model classes must include 0 (unsafe) and 1 (safe).")

            is_safe = bool(prediction == 1)
            safe_prob = probabilities[classes.index(1)] * 100
            unsafe_prob = probabilities[classes.index(0)] * 100
            
            return {
                'is_safe': is_safe,
                'safe_probability': round(safe_prob, 1),
                'unsafe_probability': round(unsafe_prob, 1),
                'confidence': round(max(safe_prob, unsafe_prob), 1)
            }
        except Exception as e:
            st.error(f"Model prediction error: {e}")
            return fallback_prediction(params)
    else:
        return fallback_prediction(params)

def fallback_prediction(params):
    """Heuristic fallback based on WHO standards"""
    risk = 0
    
    # pH check
    ph = params['pH']
    if ph < 6.5 or ph > 8.5:
        risk += 0.22
    
    # TDS check
    if params['Total Dissolved Solids'] > 1000:
        risk += min(0.18, (params['Total Dissolved Solids'] - 1000) / 5000 * 0.18)
    
    # Chloramines check
    if params['Chloramines'] > 4:
        risk += min(0.20, (params['Chloramines'] - 4) / 8 * 0.20)
    
    # Sulfate check
    if params['Sulfate'] > 250:
        risk += min(0.12, (params['Sulfate'] - 250) / 300 * 0.12)
    
    # Conductivity check
    if params['Conductivity'] > 400:
        risk += min(0.10, (params['Conductivity'] - 400) / 800 * 0.10)
    
    # Organic Carbon check
    if params['Organic Carbon'] > 2:
        risk += min(0.15, (params['Organic Carbon'] - 2) / 18 * 0.15)
    
    # Trihalomethanes check
    if params['Trihalomethanes'] > 80:
        risk += min(0.12, (params['Trihalomethanes'] - 80) / 120 * 0.12)
    
    # Turbidity check
    if params['Turbidity'] > 1:
        risk += min(0.18, (params['Turbidity'] - 1) / 9 * 0.18)
    
    risk = min(1, max(0, risk))
    is_safe = risk < 0.5
    safe_prob = (1 - risk) * 100
    unsafe_prob = risk * 100
    
    return {
        'is_safe': is_safe,
        'safe_probability': round(safe_prob, 1),
        'unsafe_probability': round(unsafe_prob, 1),
        'confidence': round(max(safe_prob, unsafe_prob), 1)
    }

# Initialize session state for history
if 'history' not in st.session_state:
    st.session_state.history = []

# Sidebar - Input Parameters
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/water.png", width=80)
    st.title("💧 AquaCore")
    st.markdown("### Water Intelligence Platform")
    st.markdown("---")
    
    st.markdown("### 📊 Water Parameters")
    
    # Input widgets for all parameters
    ph = st.slider("pH Level", 0.0, 14.0, 7.0, 0.1, 
                   help="WHO recommended range: 6.5 - 8.5")
    
    hardness = st.number_input("Hardness (mg/L)", 0, 800, 150,
                               help="Maximum recommended: 500 mg/L")
    
    tds = st.number_input("Total Dissolved Solids (mg/L)", 0, 50000, 10000,
                          help="Maximum recommended: 1000 mg/L")
    
    chloramines = st.number_input("Chloramines (mg/L)", 0.0, 20.0, 7.0, 0.1,
                                  help="Maximum recommended: 4 mg/L")
    
    sulfate = st.number_input("Sulfate (mg/L)", 0, 800, 300,
                              help="Maximum recommended: 250 mg/L")
    
    conductivity = st.number_input("Conductivity (μS/cm)", 0, 2000, 400,
                                   help="Maximum recommended: 400 μS/cm")
    
    organic_carbon = st.number_input("Organic Carbon (mg/L)", 0.0, 30.0, 10.0, 0.1,
                                     help="Maximum recommended: 2 mg/L")
    
    thm = st.number_input("Trihalomethanes (μg/L)", 0.0, 200.0, 60.0, 0.1,
                          help="Maximum recommended: 80 μg/L")
    
    turbidity = st.number_input("Turbidity (NTU)", 0.0, 10.0, 4.0, 0.1,
                                help="Maximum recommended: 1 NTU")
    
    st.markdown("---")
    
    # Analyze button
    analyze_button = st.button("🚀 Run AI Analysis", use_container_width=True)
    
    params = {
        'pH': ph,
        'Hardness': hardness,
        'Total Dissolved Solids': tds,
        'Chloramines': chloramines,
        'Sulfate': sulfate,
        'Conductivity': conductivity,
        'Organic Carbon': organic_carbon,
        'Trihalomethanes': thm,
        'Turbidity': turbidity
    }

# Main content area
st.markdown("# 🌊 AquaCore Water Intelligence Platform")
st.markdown("### AI-Powered Water Quality Assessment | WHO 2021 Standards")

# Load model
model = load_model()

# Check if analysis should run
if analyze_button:
    with st.spinner("🧠 AI is analyzing water parameters..."):
        result = predict_water_quality(model, params)
        
        # Add to history
        entry = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **params,
            'result': 'SAFE' if result['is_safe'] else 'UNSAFE',
            'safe_prob': result['safe_probability'],
            'unsafe_prob': result['unsafe_probability'],
            'confidence': result['confidence']
        }
        st.session_state.history.append(entry)
        
        # Display results
        st.markdown("---")
        
        # Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            status_color = "safe-status" if result['is_safe'] else "danger-status"
            status_text = "✅ SAFE" if result['is_safe'] else "⚠️ UNSAFE"
            st.metric("Status", status_text)
        
        with col2:
            st.metric("Safe Probability", f"{result['safe_probability']}%", 
                     delta="Potable" if result['is_safe'] else "Risky")
        
        with col3:
            st.metric("Unsafe Probability", f"{result['unsafe_probability']}%")
        
        with col4:
            st.metric("Confidence", f"{result['confidence']}%")
        
        # Main result card
        st.markdown("---")
        
        colA, colB = st.columns([1, 2])
        
        with colA:
            if result['is_safe']:
                st.success("### 💧 Water is Safe for Consumption")
                st.markdown("All parameters are within WHO recommended limits.")
            else:
                st.error("### 🚫 Water is Unsafe - Do Not Consume")
                st.markdown("Parameters exceed WHO safety thresholds.")
        
        with colB:
            # Create gauge chart for probability
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = result['safe_probability'],
                title = {'text': "Safety Score", 'font': {'size': 20}},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "#00e59b" if result['is_safe'] else "#ff4b4b"},
                    'steps': [
                        {'range': [0, 50], 'color': "rgba(255,75,75,0.3)"},
                        {'range': [50, 100], 'color': "rgba(0,229,155,0.3)"}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)
        
        # Parameter Comparison Chart
        st.markdown("---")
        st.markdown("### 📊 Parameter Analysis vs WHO Standards")
        
        # Create comparison dataframe
        param_names = list(params.keys())
        param_values = list(params.values())
        safe_min = [WHO_STANDARDS[p][0] for p in param_names]
        safe_max = [WHO_STANDARDS[p][1] for p in param_names]
        
        # Create bar chart
        fig2 = go.Figure()
        
        fig2.add_trace(go.Bar(
            name='Current Value',
            x=param_names,
            y=param_values,
            marker_color=['#00b4ff' if safe_min[i] <= param_values[i] <= safe_max[i] 
                         else '#ff4b4b' for i in range(len(param_names))],
            text=[f"{v} {WHO_STANDARDS[p][2]}" for p, v in zip(param_names, param_values)],
            textposition='outside'
        ))
        
        fig2.add_trace(go.Scatter(
            name='WHO Safe Range',
            x=param_names,
            y=safe_max,
            mode='markers',
            marker=dict(symbol='triangle-down', size=10, color='#00e59b'),
            error_y=dict(
                type='data',
                symmetric=False,
                array=[0]*len(param_names),
                arrayminus=[safe_max[i] - safe_min[i] for i in range(len(param_names))],
                color='rgba(0,229,155,0.5)',
                thickness=2
            )
        ))
        
        fig2.update_layout(
            title="Parameter Comparison with WHO Standards",
            xaxis_title="Parameters",
            yaxis_title="Value",
            height=400,
            showlegend=True,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig2, use_container_width=True)
        
        # Insights
        st.markdown("---")
        st.markdown("### 🧠 AI Insights")
        
        issues = []
        for param in param_names:
            value = params[param]
            min_val, max_val, unit = WHO_STANDARDS[param]
            if value < min_val or value > max_val:
                issues.append(f"• **{param}**: {value} {unit} (Safe range: {min_val}-{max_val} {unit})")
        
        if issues:
            st.warning("⚠️ **Parameters Exceeding WHO Standards:**")
            for issue in issues:
                st.markdown(issue)
        else:
            st.success("✅ **All parameters within WHO safe limits!**")
        
        # Additional recommendations
        st.info("💡 **Recommendations:** " + (
            "Water quality is acceptable for consumption. Regular monitoring recommended."
            if result['is_safe']
            else "Immediate action required. Water treatment necessary before consumption. Consult water quality expert."
        ))

# Tabs for different sections
tab1, tab2, tab3, tab4 = st.tabs(["📈 Analytics", "📜 History", "📋 Standards", "ℹ️ About"])

with tab1:
    st.markdown("### 📊 Analytics Dashboard")
    
    if len(st.session_state.history) > 0:
        # Create history dataframe
        history_df = pd.DataFrame(st.session_state.history)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Feature importance (based on heuristic or actual model)
            st.markdown("#### Feature Importance")
            importance_data = {
                'pH': 0.22,
                'Chloramines': 0.20,
                'Turbidity': 0.18,
                'TDS': 0.18,
                'Organic Carbon': 0.15,
                'Sulfate': 0.12,
                'THMs': 0.12,
                'Conductivity': 0.10
            }
            
            fig3 = px.bar(
                x=list(importance_data.values()),
                y=list(importance_data.keys()),
                orientation='h',
                title="Parameter Impact on Water Quality",
                labels={'x': 'Impact Score', 'y': 'Parameter'},
                color=list(importance_data.values()),
                color_continuous_scale='blues'
            )
            fig3.update_layout(height=400)
            st.plotly_chart(fig3, use_container_width=True)
        
        with col2:
            # Safe rate trend
            st.markdown("#### Safe Rate Trend")
            trend_data = history_df[['timestamp', 'safe_prob']].tail(10)
            fig4 = px.line(
                trend_data,
                x='timestamp',
                y='safe_prob',
                title="Safety Score Trend (Last 10 Tests)",
                labels={'safe_prob': 'Safety Score (%)', 'timestamp': 'Test Time'}
            )
            fig4.update_layout(height=400)
            st.plotly_chart(fig4, use_container_width=True)
        
        # Session pie chart
        st.markdown("#### Session Summary")
        safe_count = len(history_df[history_df['result'] == 'SAFE'])
        unsafe_count = len(history_df[history_df['result'] == 'UNSAFE'])
        
        col3, col4, col5 = st.columns(3)
        with col3:
            fig5 = px.pie(
                values=[safe_count, unsafe_count],
                names=['Safe', 'Unsafe'],
                title=f"Total Tests: {len(history_df)}",
                color_discrete_sequence=['#00e59b', '#ff4b4b']
            )
            st.plotly_chart(fig5, use_container_width=True)
        
        with col4:
            st.metric("Total Tests", len(history_df))
        with col5:
            st.metric("Safe Rate", f"{(safe_count/len(history_df)*100):.1f}%" if len(history_df) > 0 else "0%")
    else:
        st.info("No data available. Run some analyses first!")

with tab2:
    st.markdown("### 📜 Prediction History")
    
    if len(st.session_state.history) > 0:
        # Create dataframe for display
        display_df = pd.DataFrame(st.session_state.history[::-1])  # Reverse for newest first
        
        # Format for display
        display_df['safe_prob'] = display_df['safe_prob'].apply(lambda x: f"{x}%")
        display_df['unsafe_prob'] = display_df['unsafe_prob'].apply(lambda x: f"{x}%")
        
        # Select columns to show
        show_cols = ['timestamp', 'pH', 'Hardness', 'Total Dissolved Solids', 
                    'Chloramines', 'Sulfate', 'Conductivity', 'Organic Carbon',
                    'Trihalomethanes', 'Turbidity', 'result', 'safe_prob', 'confidence']
        
        st.dataframe(display_df[show_cols], use_container_width=True)
        
        # CSV Download button
        csv = display_df.to_csv(index=False)
        st.download_button(
            label="📥 Download History as CSV",
            data=csv,
            file_name=f"aquacore_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No prediction history yet. Run some analyses to see them here!")

with tab3:
    st.markdown("### 📋 WHO Drinking Water Standards (2021)")
    
    # Display standards in a nice table
    standards_df = pd.DataFrame([
        {
            'Parameter': param,
            'Minimum': std[0],
            'Maximum': std[1],
            'Unit': std[2]
        }
        for param, std in WHO_STANDARDS.items()
    ])
    
    st.dataframe(standards_df, use_container_width=True)
    
    st.markdown("---")
    st.markdown("#### 📝 Notes:")
    st.markdown("""
    - These standards are based on WHO Guidelines for Drinking-water Quality, 4th edition
    - Values outside these ranges may indicate contamination or health risks
    - Some parameters have aesthetic or operational guidelines rather than health-based limits
    """)

with tab4:
    st.markdown("### ℹ️ About AquaCore Platform")
    
    st.markdown("""
    **AquaCore** is an enterprise-grade AI dashboard for water quality prediction, combining machine learning with WHO drinking water standards.
    
    #### 🧠 AI Model
    - Trained on Kaggle Water Potability dataset (3,276 samples, 9 features)
    - Uses Random Forest classifier with feature importance analysis
    - Achieves high accuracy in predicting water potability
    
    #### 📊 Parameters Analyzed
    - pH Level
    - Hardness
    - Total Dissolved Solids (TDS)
    - Chloramines
    - Sulfate
    - Conductivity
    - Organic Carbon
    - Trihalomethanes (THMs)
    - Turbidity
    
    #### 🎯 Key Features
    - Real-time AI predictions
    - Interactive parameter adjustment
    - Historical tracking and export
    - Visual analytics and insights
    - WHO standards compliance checking
    
    #### ⚠️ Disclaimer
    This tool is for educational and portfolio purposes. Predictions should not replace certified laboratory analysis for real-world water safety decisions.
    
    #### 🔗 Links
    - [WHO Drinking Water Guidelines](https://www.who.int/publications/i/item/9789241549950)
    - [Kaggle Dataset](https://www.kaggle.com/datasets/adityakadiwal/water-potability)
    """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #7aaec8;'>💧 AquaCore — AI Water Intelligence Platform | Powered by Machine Learning</p>", 
    unsafe_allow_html=True
)