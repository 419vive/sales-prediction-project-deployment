# Streamlit Web Application for Sales Prediction
# This creates a user-friendly web interface for your machine learning model

# Import required libraries for web app development
import streamlit as st  # Web app framework - creates interactive web pages
import pandas as pd     # Data manipulation library - handles data tables
import pickle          # Python module for loading saved models and scalers

# Load the saved XGBoost model from file
with open('best_xgboost_model.pkl', 'rb') as model_file:  # 'rb' = read binary mode
    xgb = pickle.load(model_file)  # Load the trained XGBoost model into memory
print("✅ XGBoost model loaded successfully!")

# Load the saved scaler from file
with open('scaler.pkl', 'rb') as scaler_file:  # 'rb' = read binary mode
    scaler = pickle.load(scaler_file)  # Load the MinMaxScaler into memory
print("✅ Scaler loaded successfully!")

# Create HTML header with developer attribution
html_attribution = """
    <div style="background-color:#28a745;padding:20px;margin-bottom:20px">
    <p style="color:white;text-align:center;font-size:22px;">Developed by Jerry Lai</p>
    </div>
    """
st.markdown(html_attribution, unsafe_allow_html=True)  # Display the green header with developer name

# Create HTML subtitle for the application
html_temp_subtitle = """
    <div style="background-color:#007bff;padding:10px;margin-bottom:20px">
    <h2 style="color:white;text-align:center;">Sales Prediction</h2>
    </div>
    """
st.markdown(html_temp_subtitle, unsafe_allow_html=True)  # Display the blue header with app title

# Define function to collect user input features
def user_input_features():
    # Create input fields for advertising budgets
    i1 = st.number_input('TV')        # Number input field for TV advertising budget
    i2 = st.number_input('Radio')     # Number input field for Radio advertising budget
    i3 = st.number_input('Newspaper') # Number input field for Newspaper advertising budget
    
    # Create a dictionary with the input values
    data = {'TV': i1, 'Radio': i2, 'Newspaper': i3}  # Store inputs in dictionary format
    
    # Convert dictionary to pandas DataFrame for model processing
    features = pd.DataFrame(data, index=[0])  # Create DataFrame with single row
    return features  # Return the DataFrame with user inputs

# Display input section header
st.subheader('Enter Input ')  # Show "Enter Input" as a subtitle
df = user_input_features()    # Call function to get user inputs

# Display the input parameters as a table
st.subheader('Input parameters')  # Show "Input parameters" as a subtitle
st.write(df)  # Display the input data as a table

# Ensure the DataFrame has the expected column order
expected_features = ['TV', 'Radio', 'Newspaper']  # Define the required column order
df = df[expected_features]  # Reorder columns to match model expectations

# Create prediction button and handle prediction logic
if st.button('Predict'):  # Create a button labeled "Predict"
    # Scale the input features using the loaded scaler
    scaled_features = scaler.transform(df)  # Apply the same scaling used during training
    
    # Make prediction using the loaded XGBoost model
    prediction = xgb.predict(scaled_features)  # Get sales prediction from model
    
    # Extract the predicted sales value
    predicted_sales = prediction[0]  # Get the first (and only) prediction value
    
    # Display the prediction results
    st.subheader('Prediction')  # Show "Prediction" as a subtitle
    st.write(f"The predicted sales amount is: **{predicted_sales}**")  # Display prediction in bold

print("🚀 Streamlit app is ready to run!")
print("📱 Use 'streamlit run streamlit_app.py' to start the web application!")
