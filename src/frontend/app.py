import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io

# Page config
st.set_page_config(
    page_title="Personal Finance Categorizer",
    page_icon="💰",
    layout="wide"
)

# Constants
API_URL = "http://localhost:8000"
MODEL_PATH = "models/model_natural.joblib"
ENCODER_PATH = "models/label_encoder_natural.joblib"

@st.cache_resource
def load_local_model():
    """Load model locally for standalone mode"""
    try:
        import joblib
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, encoder
    except Exception as e:
        return None, None

def predict_local(model, encoder, row):
    """Perform prediction locally"""
    try:
        # Prepare input dataframe
        trans_date = pd.to_datetime(row['Date'])
        input_df = pd.DataFrame([{
            'Transaction Description': str(row['Transaction Description']),
            'Type': row.get('Type', 'Expense'),
            'Amount': float(row['Amount']),
            'month': trans_date.month,
            'day_of_week': trans_date.dayofweek,
            'is_weekend': 1 if trans_date.dayofweek >= 5 else 0
        }])
        
        # Predict
        prediction_encoded = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        
        # Decode
        predicted_category = encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(max(probabilities))
        
        return predicted_category, confidence
    except Exception as e:
        return "Error", 0.0

def main():
    st.title("💰 Personal Finance Categorizer")
    st.markdown("Upload your bank statement to automatically categorize transactions and visualize your spending.")

    # Sidebar
    st.sidebar.header("System Status")
    
    # Check API status
    api_online = False
    try:
        response = requests.get(f"{API_URL}/health", timeout=1)
        if response.status_code == 200:
            api_online = True
            st.sidebar.success("✅ API: Online")
    except:
        st.sidebar.warning("⚠️ API: Offline")
    
    # Load local model if API is offline
    local_model, local_encoder = None, None
    if not api_online:
        st.sidebar.info("Switching to Standalone Mode")
        local_model, local_encoder = load_local_model()
        if local_model:
            st.sidebar.success("✅ Local Model: Loaded")
        else:
            st.sidebar.error("❌ Local Model: Not Found")
            st.sidebar.warning("Please ensure 'models/' directory is present.")

    st.sidebar.header("Upload Data")
    uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        # Load data
        try:
            df = pd.read_csv(uploaded_file)
            
            # Basic validation
            required_cols = ['Date', 'Transaction Description', 'Amount']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
                st.info("Expected columns: Date, Transaction Description, Amount, [Type]")
                return
                
            # Data Preview
            st.subheader("1. Data Preview")
            st.dataframe(df.head())
            
            # Categorize Button
            if st.button("🚀 Categorize Transactions"):
                if not api_online and not local_model:
                    st.error("System is offline. Cannot categorize.")
                    return

                with st.spinner("Categorizing transactions..."):
                    # Prepare for prediction
                    results = []
                    progress_bar = st.progress(0)
                    
                    for i, row in df.iterrows():
                        category = "Unknown"
                        confidence = 0.0
                        
                        if api_online:
                            # API Prediction
                            try:
                                payload = {
                                    "transaction_id": str(i),
                                    "date": str(row['Date']),
                                    "amount": float(row['Amount']),
                                    "Transaction Description": str(row['Transaction Description']),
                                    "type": row.get('Type', 'Expense')
                                }
                                response = requests.post(f"{API_URL}/predict", json=payload)
                                if response.status_code == 200:
                                    pred = response.json()
                                    category = pred['predicted_category']
                                    confidence = pred['confidence']
                            except:
                                pass
                        elif local_model:
                            # Local Prediction
                            category, confidence = predict_local(local_model, local_encoder, row)
                        
                        results.append({
                            **row.to_dict(),
                            "Predicted Category": category,
                            "Confidence": confidence
                        })
                        
                        # Update progress
                        progress_bar.progress((i + 1) / len(df))
                    
                    # Create result dataframe
                    result_df = pd.DataFrame(results)
                    
                    # Store in session state
                    st.session_state['result_df'] = result_df
                    st.success("Categorization Complete!")
            
            # Display results if available
            if 'result_df' in st.session_state:
                result_df = st.session_state['result_df']
                
                st.subheader("2. Categorized Data")
                st.dataframe(result_df)
                
                # Download button
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="Download Categorized CSV",
                    data=csv,
                    file_name="categorized_transactions.csv",
                    mime="text/csv"
                )
                
                # Visualizations
                st.subheader("3. Spending Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Pie Chart: Spending by Category
                    if 'Type' in result_df.columns:
                        expenses = result_df[result_df['Type'] == 'Expense']
                    else:
                        expenses = result_df
                        
                    if not expenses.empty:
                        fig_pie = px.pie(
                            expenses, 
                            values='Amount', 
                            names='Predicted Category', 
                            title='Expenses by Category'
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)
                    else:
                        st.info("No expenses found to visualize.")
                
                with col2:
                    # Bar Chart: Income vs Expense
                    if 'Type' in result_df.columns:
                        summary = result_df.groupby('Type')['Amount'].sum().reset_index()
                        fig_bar = px.bar(
                            summary, 
                            x='Type', 
                            y='Amount', 
                            color='Type', 
                            title='Income vs Expenses'
                        )
                        st.plotly_chart(fig_bar, use_container_width=True)
                
                # Trend Analysis
                st.subheader("4. Monthly Trends")
                try:
                    result_df['Date'] = pd.to_datetime(result_df['Date'])
                    result_df['Month'] = result_df['Date'].dt.to_period('M').astype(str)
                    
                    if 'Type' in result_df.columns:
                        trend_data = result_df[result_df['Type'] == 'Expense']
                    else:
                        trend_data = result_df
                        
                    monthly_spend = trend_data.groupby(['Month', 'Predicted Category'])['Amount'].sum().reset_index()
                    
                    if not monthly_spend.empty:
                        fig_trend = px.bar(
                            monthly_spend, 
                            x='Month', 
                            y='Amount', 
                            color='Predicted Category', 
                            title='Monthly Spending Trend by Category'
                        )
                        st.plotly_chart(fig_trend, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not generate trend chart: {e}")

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        # Show demo instructions
        st.info("👆 Upload a CSV file to get started.")
        st.markdown("""
        **CSV Format Required:**
        - `Date`: YYYY-MM-DD
        - `Transaction Description`: Merchant name and description
        - `Amount`: Transaction value
        - `Type`: Income or Expense (Optional)
        """)

if __name__ == "__main__":
    main()
