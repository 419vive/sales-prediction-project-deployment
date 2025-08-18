# Importing necessary libraries
import pandas as pd  # For data manipulation and analysis
import seaborn as sns  # For statistical data visualization
from sklearn.model_selection import train_test_split  # To split data into training and testing sets
from sklearn.neighbors import KNeighborsRegressor  # K-Nearest Neighbors regressor model
from sklearn.metrics import mean_squared_error, r2_score  # For model evaluation
import matplotlib.pyplot as plt  # For creating static, animated, and interactive visualizations
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (saves files without GUI)
import warnings  # To manage warnings
warnings.filterwarnings('ignore')  # Ignore warnings for cleaner output
import numpy as np  # For numerical operations
from sklearn.feature_selection import mutual_info_regression  # To estimate mutual information for a continuous target variable.
from sklearn.linear_model import LassoCV  # Lasso model with iterative fitting along a regularization path.

# Read the CSV file from the same directory as this script
import os
script_dir = os.path.dirname(os.path.abspath(__file__))  # Get the directory where this script is located
csv_path = os.path.join(script_dir, "Advertising.csv")  # Create the full path to the CSV file
df = pd.read_csv(csv_path)  # Load the advertising dataset

# Display first few rows of the data
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Display dataset information (data types, non-null values, memory usage)
print("\nDataset Information:")
df.info()

# Handling missing Duplicated data

# Check for missing values in each column
print("\nMissing values per column:")
print(df.isnull().sum())  # Count how many missing/null values exist in each column

# Check for duplicate rows
print("\nDuplicate rows count:")
print(df.duplicated().sum())  # Count how many rows are exact copies of other rows

# Check dataset dimensions (rows, columns)
print("\nDataset shape (rows, columns):")
print(df.shape)  # Shows (number_of_rows, number_of_columns)

# Statistical Summary
# Generate descriptive statistics for all numerical columns
numerical_summary = df.describe().transpose()  # Creates a table with mean, std, min, max, etc. for each column

# Create a color palette for visualization
palette = sns.color_palette("viridis", as_cmap=True)  # "viridis" is a colorblind-friendly color scheme

# Display the statistical summary table
print("\nStatistical Summary:")
print(numerical_summary)  # Shows count, mean, std, min, 25%, 50%, 75%, max for each column

# Create HTML output with colored styling (Alternative to Jupyter)
styled_table = numerical_summary.style.background_gradient(cmap=palette)
html_output = styled_table.to_html()

# Save to HTML file
with open("statistical_summary.html", "w") as f:
    f.write(f"""
    <html>
    <head><title>Statistical Summary - Sales Prediction</title></head>
    <body>
    <h1>📊 Statistical Summary with Color Coding</h1>
    <p><strong>Darker colors = Lower values | Brighter colors = Higher values</strong></p>
    {html_output}
    </body>
    </html>
    """)

print("✅ Beautiful colored table saved as 'statistical_summary.html'")
print("📂 Open this file in your browser to see the colored visualization!")

## TL;DR 📝

# **TV ads = 💰 Big money, big results**
# - Companies spend $147k average on TV
# - Range: $700 to $296k (huge variation = huge opportunity)

# **Sales results:**
# - Average: $14k per campaign  
# - Range: $1.6k to $27k

# **Bottom line:** 
# **Focus on TV advertising.** It gets the biggest budgets because it works best. Everything else is secondary.

# **One sentence:** TV ads drive sales, so spend most of your advertising budget there. 📺🎯

# EDA & Data visualization
# Select only numerical columns for correlation analysis
numerical_columns = df.select_dtypes(include=['number']).columns  # Get all numeric columns
numerical_df = df[numerical_columns]
correlation_matrix = numerical_df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap (Numerical Columns)')

# Save the chart as an image file in the same directory as this script
chart_path = os.path.join(script_dir, 'correlation_heatmap.png')
plt.savefig(chart_path, dpi=300, bbox_inches='tight')

plt.close()  # Close figure to free memory

print("✅ Correlation heatmap saved as 'correlation_heatmap.png'")
print("📂 You can also open the PNG file anytime!")

# Distribution Analysis for Each Numerical Column
# Loop through each numerical column to create detailed visualizations
print(f"\n🚀 Starting distribution analysis for {len(numerical_columns)} columns...")
print(f"📊 Columns to analyze: {list(numerical_columns)}")

for column in numerical_columns:  # Go through each numeric column one by one
    print(f"\n📈 Analyzing column: {column}")
    print("⏳ Creating charts... (look for chart window to open)")
    # Create a figure with 3 subplots side by side (1 row, 3 columns)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4))  # Create 3 charts in one row
    
    # Chart 1: Histogram - Shows how data is distributed (frequency of values)
    sns.histplot(df[column], kde=False, color='skyblue', ax=ax1)  # Create a histogram (bar chart showing distribution)
    ax1.set_title(f'Distribution of {column}')  # Set the title of the first chart
    ax1.set_ylabel('Frequency')  # Label for y-axis (how often each value appears)
    
    # Chart 2: Boxplot - Shows outliers, median, and quartiles
    sns.boxplot(x=df[column], color='lightgreen', ax=ax2)  # Create a box plot (shows data spread and outliers)
    ax2.set_title(f'Boxplot of {column}')  # Set the title of the second chart
    
    # Chart 3: Log transformation - Only if data is heavily skewed (lopsided)
    if df[column].skew() > 1:  # Check if data is heavily skewed (most values on one side)
        df[column+'_log'] = np.log1p(df[column])  # Apply log transformation to make data more normal
        sns.histplot(df[column+'_log'], kde=False, color='orange', ax=ax3)  # Create histogram of transformed data
        ax3.set_title(f'Log-transformed Distribution of {column}')  # Title for transformed chart
    else:  # If data is not skewed enough
        ax3.set_title(f'Log-transformed plot not necessary for {column}')  # Explain why no transformation
        ax3.axis('off')  # Turn off the empty chart

    plt.tight_layout()  # Make sure charts don't overlap
    
    # Save each set of charts as a separate image file
    chart_filename = os.path.join(script_dir, f'distribution_analysis_{column}.png')
    plt.savefig(chart_filename, dpi=300, bbox_inches='tight')
    plt.close()  # Close figure to free memory
    print(f"✅ Distribution analysis for {column} saved as: distribution_analysis_{column}.png")
    
print("✅ All distribution analysis charts saved!")
print("📊 Check your folder for individual chart files!")





# scatter and pair plots¶


# Scatter Plot Matrix Function - Shows relationships between ALL pairs of numerical variables
def scatter_plots(df, numerical_columns):  # Define a function to create scatter plot matrix
    num_cols = len(numerical_columns)  # Count how many numerical columns we have
    # Create a grid of subplots (one for each pair of variables)
    fig, axes = plt.subplots(num_cols, num_cols, figsize=(16, 16))  # Create a square grid of charts
    
    # Loop through each row and column to create scatter plots
    for i in range(num_cols):  # Loop through rows (x-axis variables)
        for j in range(num_cols):  # Loop through columns (y-axis variables)
            if i != j:  # Only create scatter plot if comparing different variables
                # Create scatter plot comparing variable i vs variable j
                sns.scatterplot(ax=axes[i, j], x=df[numerical_columns[i]], y=df[numerical_columns[j]])  # Plot dots showing relationship
                axes[i, j].set_title(f'{numerical_columns[i]} vs {numerical_columns[j]}')  # Set title for each chart
                axes[i, j].set_xlabel(numerical_columns[i])  # Label x-axis with variable name
                axes[i, j].set_ylabel(numerical_columns[j])  # Label y-axis with variable name
            else:  # If comparing a variable to itself (diagonal)
                axes[i, j].axis('off')  # Turn off the chart (no point comparing variable to itself)
    
    plt.tight_layout()  # Adjust spacing so charts don't overlap
    # Save the scatter plot matrix
    scatter_path = os.path.join(script_dir, 'scatter_plot_matrix.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close figure to free memory

# Pair Plot Function - Creates beautiful pairwise relationship plots
def pair_plots(df, numerical_columns):  # Define function for seaborn's advanced pair plots
    pair_plot = sns.pairplot(df[numerical_columns])  # Create pair plot (scatter + histograms on diagonal)
    pair_plot.fig.suptitle('Pair Plots of Numerical Columns', y=1.02)  # Add main title at the top
    plt.tight_layout()  # Adjust layout for better appearance
    # Save the pair plot
    pair_path = os.path.join(script_dir, 'pair_plot_analysis.png')
    plt.savefig(pair_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close figure to free memory

# Execute both plotting functions
print("\n🔗 Creating scatter plot matrix...")
scatter_plots(df, numerical_columns)  # Call the scatter plot function
print("✅ Scatter plot matrix saved as 'scatter_plot_matrix.png'")

print("\n🎨 Creating pair plots...")
pair_plots(df, numerical_columns)  # Call the pair plot function  
print("✅ Pair plots saved as 'pair_plot_analysis.png'")

print("\n🎉 All relationship analysis charts completed!")

# Data Cleaning - Remove unnecessary columns
# Define which columns to drop (remove from dataset)
drop_col = ['Unnamed: 0']  # List of column names we want to remove (just index numbers, not useful for analysis)

# Drop the unwanted columns from dataframe
df.drop(drop_col, inplace=True, axis=1)  # Remove columns: inplace=True means modify original dataframe, axis=1 means remove columns (not rows)

print(f"\n🧹 Data cleaning completed!")
print(f"📊 Removed useless columns: {drop_col}")
print(f"✅ Dataset now has {df.shape[1]} columns and {df.shape[0]} rows")
print(f"📋 Remaining columns: {list(df.columns)}")

# Prepare data for machine learning - Separate features from target
# Create a copy of cleaned dataframe for machine learning
df1 = df  # Create a working copy (df1 = dataframe for machine learning)

# Check the dimensions of our dataset
df1.shape  # Shows (number_of_rows, number_of_columns) - tells us dataset size

# Define target variable (what we want to predict)
y = df1['Sales']  # Extract the 'Sales' column as our target/dependent variable (what we're trying to predict)

# Define feature variables (what we use to make predictions)
x = df1.drop(['Sales'], axis=1)  # Remove 'Sales' column to get features/independent variables (TV, Radio, Newspaper)

# Check columns
print(df1.columns)

# Feature Scaling - Make all numbers 0-1 range for fair comparison
from sklearn.preprocessing import MinMaxScaler  # Import scaling tool
scaler = MinMaxScaler()  # Create scaler (converts big/small numbers to 0-1 scale)
df1 = scaler.fit_transform(df1)  # Transform data: learns min/max then scales everything to 0-1
print(df1)  # Show scaled data (all values now between 0 and 1)

# Display the column names to confirm our feature selection
print(f"\n🎯 Machine Learning Data Preparation:")
print(f"📊 Dataset shape: {df1.shape}")
print(f"🔮 Target variable (y): Sales")
print(f"🧩 Feature variables (x): {list(x.columns)}")
print(f"✅ Ready for model training!")

# Splitting data (EXACTLY like mentor's code)
from sklearn.model_selection import train_test_split  # Import the train_test_split function
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)  # Split data: 80% train, 20% test

# Display training data (just like mentor)
print("X_train:")
print(X_train)  # Show training features

print("\ny_train:")
print(y_train)  # Show training targets

# Training and evaluation of model - Linear Regression
# Import the Linear Regression algorithm from scikit-learn
from sklearn.linear_model import LinearRegression  # Machine learning algorithm that finds the best straight line through data points

# Create a Linear Regression model object
linear_reg = LinearRegression()  # Create an empty model (like getting a blank calculator ready to learn patterns)

# Train the model using training data
linear_reg.fit(X_train, y_train)  # Teach the model: show it advertising budgets (X_train) and their sales results (y_train)

print("✅ Linear Regression model trained successfully!")
print("🎯 Model learned the relationship between advertising spend and sales")

# Model Prediction and Evaluation
# Make predictions using the trained model
y_pred_train = linear_reg.predict(X_train)  # Test model on training data (data it already saw)
y_pred_test = linear_reg.predict(X_test)    # Test model on testing data (new unseen data - the real test!)

# Evaluate the model performance using metrics
# MSE = Mean Squared Error (lower is better - measures prediction mistakes)
train_mse = mean_squared_error(y_train, y_pred_train)  # How wrong were predictions on training data?
test_mse = mean_squared_error(y_test, y_pred_test)     # How wrong were predictions on new data?

# R2 Score = Coefficient of Determination (higher is better, 1.0 = perfect, 0.0 = useless)
train_r2 = r2_score(y_train, y_pred_train)  # How well model explains training data (0-100%)
test_r2 = r2_score(y_test, y_pred_test)     # How well model explains new data (0-100%)

# Display model performance results
print(f"\n📊 Model Performance Results:")
print(f"Training MSE: {train_mse:.2f}")     # Lower = better predictions on seen data
print(f"Testing MSE: {test_mse:.2f}")      # Lower = better predictions on new data
print(f"Training R2 Score: {train_r2:.4f}")  # Higher = better fit on seen data
print(f"Testing R2 Score: {test_r2:.4f}")   # Higher = better fit on new data


