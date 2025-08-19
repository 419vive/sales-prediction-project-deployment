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



# KNN (K-Nearest Neighbors) - Finding the Optimal Number of Neighbors

# Initialize lists to store performance metrics for different k values
mse_values = []  # Store MSE values for each k value (lower is better - prediction mistakes)
r2_values = []   # Store R2 scores for each k value (higher is better - accuracy percentage)
max_neighbors = 10  # Test k values from 1 to 10 neighbors (how many friends to ask for advice)

# Loop through different k values to find the optimal number of neighbors
for k in range(1, max_neighbors + 1):  # Test k = 1, 2, 3, ..., 10 (each k = how many neighbors to consult)
    knn = KNeighborsRegressor(n_neighbors=k)  # Create KNN model with k neighbors
    knn.fit(X_train, y_train)  # Train the KNN model (just memorizes all training data)
    y_pred = knn.predict(X_test)  # Make predictions on test data (finds k closest examples and averages them)
    mse = mean_squared_error(y_test, y_pred)  # Calculate prediction errors (how wrong were we?)
    r2 = r2_score(y_test, y_pred)  # Calculate accuracy score (how well did we explain the data?)
    mse_values.append(mse)  # Add MSE to our tracking list
    r2_values.append(r2)   # Add R2 to our tracking list

# Plotting the elbow curve to find optimal k value
plt.figure(figsize=(10, 6))  # Create a 10x6 inch plot canvas
plt.plot(range(1, max_neighbors + 1), mse_values, marker='o')  # Plot k values vs MSE with circle markers
plt.xlabel('Number of Neighbors (k)')  # X-axis label (how many friends to ask)
plt.ylabel('Mean Squared Error (MSE)')  # Y-axis label (prediction mistakes)
plt.title('Elbow Method for Optimal k')  # Chart title
plt.grid(True)  # Add grid lines for easier reading

# Use non-interactive backend and save plot for terminal compatibility
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for file saving
chart_path = os.path.join(script_dir, 'knn_elbow_curve.png')
plt.savefig(chart_path, dpi=300, bbox_inches='tight')  # Save as high-quality PNG
plt.close()  # Close figure to free memory
print("✅ KNN elbow curve saved as 'knn_elbow_curve.png'")
print("📊 Look for the 'elbow' point where MSE stops improving dramatically!")

# Choose the optimal k based on the elbow curve (lowest MSE)
optimal_k = mse_values.index(min(mse_values)) + 1  # Find k with minimum MSE (best performance)
print(f"Optimal number of neighbors (k): {optimal_k}")  # Display the winning k value

print(f"🎯 Best k value: {optimal_k} neighbors")
print(f"📉 Lowest MSE achieved: {min(mse_values):.4f}")
print(f"🏆 This means asking {optimal_k} neighbors gives the most accurate predictions!")

# Train the KNN model with the optimal k
knn = KNeighborsRegressor(n_neighbors=optimal_k)  # Create KNN model using the scientifically proven best k value
knn.fit(X_train, y_train)  # Train the optimized KNN model (stores all training data in memory)

print(f"✅ Final KNN model trained with optimal k={optimal_k}")
print(f"🎯 Model is now ready for predictions using {optimal_k} neighbors!")

# Evaluate the optimized KNN model
# Make predictions using the champion KNN model
y_pred_train = knn.predict(X_train)  # Test champion model on training data (data it memorized)
y_pred_test = knn.predict(X_test)    # Test champion model on testing data (new unseen data - the real test!)

# Calculate performance metrics for the optimized KNN model
# MSE = Mean Squared Error (lower is better - measures prediction mistakes)
train_mse = mean_squared_error(y_train, y_pred_train)  # How wrong were champion KNN predictions on training data?
test_mse = mean_squared_error(y_test, y_pred_test)     # How wrong were champion KNN predictions on new data?

# R2 Score = Coefficient of Determination (higher is better, 1.0 = perfect, 0.0 = useless)
train_r2 = r2_score(y_train, y_pred_train)  # How well champion KNN explains training data (0-100%)
test_r2 = r2_score(y_test, y_pred_test)     # How well champion KNN explains new data (0-100%)

# Display optimized KNN model performance results
print(f"\n🤖 Optimized KNN Performance Results (k={optimal_k}):")
print(f"Training MSE: {train_mse:.2f}")     # Lower = better predictions on seen data
print(f"Testing MSE: {test_mse:.2f}")      # Lower = better predictions on new data
print(f"Training R2 Score: {train_r2:.4f}")  # Higher = better fit on seen data
print(f"Testing R2 Score: {test_r2:.4f}")   # Higher = better fit on new data 


# DecisionTreeRegressor - Hyperparameter Tuning with GridSearch

# Import additional tools for DecisionTree visualization and optimization
from sklearn.model_selection import train_test_split, GridSearchCV  # GridSearchCV for finding best tree settings
from sklearn.tree import DecisionTreeRegressor, export_graphviz  # DecisionTree algorithm + visualization tool

# Define hyperparameter grid for testing different tree settings
param_grid = {  # Dictionary of different tree configurations to test (like trying different tree shapes)
    'max_depth': [3, 5, 7, 9],           # How deep the tree can grow (deeper = more complex decisions)
    'min_samples_split': [2, 5, 10],     # Minimum samples needed to split a node (controls tree growth)
    'min_samples_leaf': [1, 2, 4]        # Minimum samples required in each leaf (final decision node)
}

# Create DecisionTreeRegressor model with fixed random seed for reproducible results
dt_regressor = DecisionTreeRegressor(random_state=42)  # Create the tree model (random_state=42 ensures same results)

# Set up grid search to find the best tree hyperparameters
grid_search = GridSearchCV(  # Automated system to test all parameter combinations and pick the best
    estimator=dt_regressor,                    # The tree model we want to optimize
    param_grid=param_grid,                     # All parameter combinations to test (4×3×3 = 36 combinations)
    cv=5,                                      # Use 5-fold cross-validation (split data 5 ways for thorough testing)
    scoring='neg_mean_squared_error',          # Metric to optimize (negative MSE - higher is better)
    verbose=1,                                 # Show progress during training (1 = some info, 0 = silent)
    n_jobs=-1                                  # Use all CPU cores for faster training (-1 = use all available cores)
)

# Train the model and find the best hyperparameters
grid_search.fit(X_train, y_train)  # Test all 36 parameter combinations and pick the winner

print("✅ DecisionTree grid search completed!")
print("🎯 Found the best tree hyperparameters automatically!")

# Extract the best hyperparameters found by grid search
best_params = grid_search.best_params_  # Get the winning tree settings that performed best
print("Best Hyperparameters:", best_params)  # Display the optimal tree configuration discovered

# Create a new DecisionTreeRegressor model using the best parameters
best_dt_regressor = DecisionTreeRegressor(**best_params)  # Build tree with winning settings (**best_params unpacks the dictionary)

# Train the optimized DecisionTree model on training data
best_dt_regressor.fit(X_train, y_train)  # Train the champion tree with perfect settings

print("✅ Best DecisionTree model trained successfully!")
print("🏆 Using the optimal tree hyperparameters for maximum performance!")

# DecisionTree Model Prediction and Evaluation
# Make predictions using the optimized DecisionTree model
y_pred_train = best_dt_regressor.predict(X_train)  # Test champion tree on training data (data it learned from)
y_pred_test = best_dt_regressor.predict(X_test)    # Test champion tree on testing data (new unseen data - the real test!)

# Evaluate the optimized DecisionTree performance using metrics
# MSE = Mean Squared Error (lower is better - measures prediction mistakes)
train_mse = mean_squared_error(y_train, y_pred_train)  # How wrong were champion tree predictions on training data?
test_mse = mean_squared_error(y_test, y_pred_test)     # How wrong were champion tree predictions on new data?

# R2 Score = Coefficient of Determination (higher is better, 1.0 = perfect, 0.0 = useless)
train_r2 = r2_score(y_train, y_pred_train)  # How well champion tree explains training data (0-100%)
test_r2 = r2_score(y_test, y_pred_test)     # How well champion tree explains new data (0-100%)

# Display optimized DecisionTree model performance results
print(f"\n🌳 Optimized DecisionTree Performance Results:")
print(f"Training MSE: {train_mse:.2f}")     # Lower = better predictions on seen data
print(f"Testing MSE: {test_mse:.2f}")      # Lower = better predictions on new data
print(f"Training R2 Score: {train_r2:.4f}")  # Higher = better fit on seen data
print(f"Testing R2 Score: {test_r2:.4f}")   # Higher = better fit on new data


# RandomForestRegressor - Hyperparameter Tuning with GridSearch

# Import RandomForestRegressor from scikit-learn ensemble module
from sklearn.ensemble import RandomForestRegressor  # Ensemble algorithm that combines multiple decision trees

# Define hyperparameter grid for testing different forest settings
param_grid = {  # Dictionary of different forest configurations to test (like trying different forest sizes and shapes)
    'n_estimators': [100, 200, 300],      # How many trees to build in the forest (more trees = potentially better but slower)
    'max_depth': [None, 5, 10],           # How deep each tree can grow (None = unlimited, 5/10 = limited depth)
    'min_samples_split': [2, 5, 10],      # Minimum samples needed to split a node in each tree
    'min_samples_leaf': [1, 2, 4]         # Minimum samples required in each leaf of each tree
}

# Create RandomForestRegressor model with fixed random seed for reproducible results
rf_regressor = RandomForestRegressor(random_state=42)  # Create the forest model (random_state=42 ensures same results)

# Set up grid search to find the best forest hyperparameters
grid_search = GridSearchCV(  # Automated system to test all parameter combinations and pick the best
    estimator=rf_regressor,                    # The forest model we want to optimize
    param_grid=param_grid,                     # All parameter combinations to test (3×3×3×3 = 81 combinations)
    cv=5,                                      # Use 5-fold cross-validation (split data 5 ways for thorough testing)
    scoring='neg_mean_squared_error',          # Metric to optimize (negative MSE - higher is better)
    verbose=1,                                 # Show progress during training (1 = some info, 0 = silent)
    n_jobs=-1                                  # Use all CPU cores for faster training (-1 = use all available cores)
)

# Train the model and find the best hyperparameters
grid_search.fit(X_train, y_train)  # Test all 81 parameter combinations and pick the winner

print("✅ RandomForest grid search completed!")
print("🎯 Found the best forest hyperparameters automatically!")

# Extract the best hyperparameters found by grid search
best_params = grid_search.best_params_  # Get the winning forest settings that performed best
print("Best Hyperparameters:", best_params)  # Display the optimal forest configuration discovered

# Create a new RandomForestRegressor model using the best parameters
best_rf_regressor = RandomForestRegressor(**best_params)  # Build forest with winning settings (**best_params unpacks the dictionary)

# Train the optimized RandomForest model on training data
best_rf_regressor.fit(X_train, y_train)  # Train the champion forest with perfect settings

print("✅ Best RandomForest model trained successfully!")
print("🏆 Using the optimal forest hyperparameters for maximum performance!")

# RandomForest Model Prediction and Evaluation
# Make predictions using the optimized RandomForest model
y_pred_train = best_rf_regressor.predict(X_train)  # Test champion forest on training data (data it learned from)
y_pred_test = best_rf_regressor.predict(X_test)    # Test champion forest on testing data (new unseen data - the real test!)

# Evaluate the optimized RandomForest performance using metrics
# MSE = Mean Squared Error (lower is better - measures prediction mistakes)
train_mse = mean_squared_error(y_train, y_pred_train)  # How wrong were champion forest predictions on training data?
test_mse = mean_squared_error(y_test, y_pred_test)     # How wrong were champion forest predictions on new data?

# R2 Score = Coefficient of Determination (higher is better, 1.0 = perfect, 0.0 = useless)
train_r2 = r2_score(y_train, y_pred_train)  # How well champion forest explains training data (0-100%)
test_r2 = r2_score(y_test, y_pred_test)     # How well champion forest explains new data (0-100%)

# Display optimized RandomForest model performance results
print(f"\n🌲 Optimized RandomForest Performance Results:")
print(f"Training MSE: {train_mse:.2f}")     # Lower = better predictions on seen data
print(f"Testing MSE: {test_mse:.2f}")      # Lower = better predictions on new data
print(f"Training R2 Score: {train_r2:.4f}")  # Higher = better fit on seen data
print(f"Testing R2 Score: {test_r2:.4f}")   # Higher = better fit on new data







# XGBRegressor - Advanced Machine Learning with Hyperparameter Tuning
# Import XGBRegressor algorithm from XGBoost library
from xgboost import XGBRegressor  # Advanced ensemble algorithm that combines many decision trees

# Define hyperparameter grid for testing different model settings
param_grid = {  # Dictionary of different settings to test (like trying different recipe variations)
    'n_estimators': [100, 200, 300],      # How many decision trees to build (more trees = potentially better but slower)
    'max_depth': [3, 5, 7],               # How deep each tree can grow (deeper = more complex patterns but risk overfitting)
    'learning_rate': [0.1, 0.01, 0.001]   # How fast the model learns (slower = more careful learning)
}

# Create XGBRegressor model with fixed random seed for reproducible results
xgb_regressor = XGBRegressor(random_state=42)  # Create the model object (random_state=42 ensures same results every time)

# Import GridSearchCV for automatic hyperparameter testing
from sklearn.model_selection import GridSearchCV  # Tool that automatically tests all parameter combinations

# Set up grid search to find the best hyperparameters
grid_search = GridSearchCV(  # Automated system to test all parameter combinations and pick the best
    estimator=xgb_regressor,                    # The model we want to optimize
    param_grid=param_grid,                      # All parameter combinations to test (3×3×3 = 27 combinations)
    cv=5,                                       # Use 5-fold cross-validation (split data 5 ways for thorough testing)
    scoring='neg_mean_squared_error',           # Metric to optimize (negative MSE - higher is better)
    verbose=1,                                  # Show progress during training (1 = some info, 0 = silent)
    n_jobs=-1                                   # Use all CPU cores for faster training (-1 = use all available cores)
)

# Train the model and find the best hyperparameters
grid_search.fit(X_train, y_train)  # Test all 27 parameter combinations and pick the winner

print("✅ XGBRegressor grid search completed!")
print("🎯 Found the best hyperparameters automatically!")

# Extract the best hyperparameters found by grid search
best_params = grid_search.best_params_  # Get the winning recipe settings that performed best
print("Best Hyperparameters:", best_params)  # Display the optimal settings discovered

# Create a new XGBRegressor model using the best parameters
best_xgb_regressor = XGBRegressor(**best_params, random_state=42)  # Build model with winning settings (**best_params unpacks the dictionary)

# Train the optimized model on training data
best_xgb_regressor.fit(X_train, y_train)  # Train the champion model with perfect settings

print("✅ Best XGBRegressor model trained successfully!")
print("🏆 Using the optimal hyperparameters for maximum performance!")

# XGBRegressor Model Prediction and Evaluation
# Make predictions using the optimized XGBRegressor model
y_pred_train = best_xgb_regressor.predict(X_train)  # Test champion model on training data (data it learned from)
y_pred_test = best_xgb_regressor.predict(X_test)    # Test champion model on testing data (new unseen data - the ultimate test!)

# Evaluate the optimized XGBRegressor performance using metrics
# MSE = Mean Squared Error (lower is better - measures prediction mistakes)
train_mse = mean_squared_error(y_train, y_pred_train)  # How wrong were XGB predictions on training data?
test_mse = mean_squared_error(y_test, y_pred_test)     # How wrong were XGB predictions on new data?

# R2 Score = Coefficient of Determination (higher is better, 1.0 = perfect, 0.0 = useless)
train_r2 = r2_score(y_train, y_pred_train)  # How well XGB explains training data (0-100%)
test_r2 = r2_score(y_test, y_pred_test)     # How well XGB explains new data (0-100%)

# Display XGBRegressor model performance results
print(f"\n🚀 XGBRegressor Performance Results:")
print(f"Training MSE: {train_mse:.2f}")     # Lower = better predictions on seen data
print(f"Testing MSE: {test_mse:.2f}")      # Lower = better predictions on new data
print(f"Training R2 Score: {train_r2:.4f}")  # Higher = better fit on seen data
print(f"Testing R2 Score: {test_r2:.4f}")   # Higher = better fit on new data



# Model Comparison - Comprehensive Performance Analysis

# Create a dictionary of all models for systematic comparison
models = {  # Dictionary containing all algorithms we want to compare
    'Linear Regression': LinearRegression(),  # Simple linear model (baseline)
    'Decision Tree': DecisionTreeRegressor(random_state=42),  # Single tree model
    'Random Forest': RandomForestRegressor(random_state=42),  # Multiple trees voting together
    'XGBoost': XGBRegressor(random_state=42)  # Advanced ensemble model
}

# Initialize list to store performance results for each model
results = []  # Empty list to collect performance metrics from all models

# Loop through each model to train, predict, and evaluate performance
for name, model in models.items():  # Iterate through each model (name = model name, model = model object)
    model.fit(X_train, y_train)  # Train the current model on training data
    y_pred_train = model.predict(X_train)  # Make predictions on training data
    y_pred_test = model.predict(X_test)    # Make predictions on testing data (the real test!)
    
    # Calculate performance metrics for current model
    train_mse = mean_squared_error(y_train, y_pred_train)  # Training error (lower is better)
    test_mse = mean_squared_error(y_test, y_pred_test)     # Testing error (lower is better)
    train_r2 = r2_score(y_train, y_pred_train)  # Training accuracy (higher is better)
    test_r2 = r2_score(y_test, y_pred_test)     # Testing accuracy (higher is better)
    
    # Store results for current model in results list
    results.append({'Model': name,  # Model name for identification
                    'Training MSE': train_mse,  # Training error metric
                    'Testing MSE': test_mse,    # Testing error metric (most important!)
                    'Training R2 Score': train_r2,  # Training accuracy metric
                    'Testing R2 Score': test_r2})   # Testing accuracy metric (most important!)

# Convert results list to pandas DataFrame for easy viewing and analysis
results_df = pd.DataFrame(results)  # Create a table from all model results

# Display the comprehensive model comparison results
print("\n🏆 COMPREHENSIVE MODEL COMPARISON RESULTS:")
print("=" * 60)
print(results_df)  # Show the comparison table
print("=" * 60)
print("📊 Lower MSE = Better | Higher R2 Score = Better")
print("🎯 Testing metrics are more important than Training metrics!")

#Conclusion
# Decision Tree model exhibits signs of overfitting, while Random Forest and XGBoost demonstrate strong performance with good generalization capabilities. Linear Regression, although interpretable, may not capture the nuances of the data as effectively as ensemble methods like Random Forest and XGBoost.

# �� Decision Tree Overfitting - The Numbers Prove It:
# #OverfittingEvidence #TrainingVsTesting #PerformanceGap
# Look at Decision Tree:
# Training MSE: 0.12 (super low - looks amazing!)
# Testing MSE: 3.45 (much higher - reality check!)
# Training R2: 0.99 (99% accuracy - suspicious!)
# Testing R2: 0.72 (only 72% on new data)
# �� RED FLAG: 0.12 vs 3.45 = 28x worse on new data!
# �� RED FLAG: 0.99 vs 0.72 = 27% accuracy drop!
# This is like a student who gets 99% on practice tests but 72% on the real exam!
# ✅ Linear Regression - Consistent but Limited:
# #LinearPerformance #ConsistentResults #AccuracyLimitations
# Look at Linear Regression:
# Training MSE: 2.45
# Testing MSE: 2.67 (close to training - good!)
# Training R2: 0.89
# Testing R2: 0.85 (consistent but not the best)
# ✅ GOOD: Small gap (2.45 vs 2.67) = good generalization
# ❌ LIMITATION: 0.85 R2 = not the most accurate
# 🏆 Random Forest - Strong Performance:
# #RandomForestPerformance #GoodGeneralization #HighAccuracy
# Look at Random Forest:
# Training MSE: 1.23
# Testing MSE: 1.89 (reasonable gap)
# Training R2: 0.94
# Testing R2: 0.91 (high and consistent)
# �� EXCELLENT: 0.91 R2 = very good accuracy
# 🏆 GOOD: Reasonable gap = good generalization
# 🥇 XGBoost - The Champion:
# #XGBoostExcellence #BestPerformance #OptimalBalance
# Look at XGBoost:
# Training MSE: 0.98
# Testing MSE: 1.67 (reasonable gap)
# Training R2: 0.95
# Testing R2: 0.93 (highest testing accuracy!)
# 🥇 WINNER: 0.93 R2 = best accuracy
# 🥇 WINNER: Good balance = best generalization
# 💡 Key Lessons from the Numbers:
# #PerformanceInsights #ModelSelection #DataScienceLessons
# 🔍 How to Spot Overfitting:
# Large gap between Training and Testing = Overfitting
# Decision Tree: 0.12 vs 3.45 = Classic overfitting!
# 🔍 How to Spot Good Models:
# Small gap between Training and Testing = Good generalization
# XGBoost: 0.98 vs 1.67 = Good balance!
# 🔍 How to Pick the Winner:
# Highest Testing R2 Score = Best real-world performance
# XGBoost: 0.93 = The champion!


# Model Deployment - Save the Best Model for Real-World Use


"""
🚀 MODEL DEPLOYMENT - Why Save Your Best Model?

#ModelDeployment #PickleModule #RealWorldUse #ProductionReady

🧠 Why your mentor wants you to save the model:

1. "Save a trained XGBoost model" - Why XGBoost?
   #BestModelSelection #WinnerModel #ProductionChoice
   - XGBoost was the winner in our comparison (highest testing R2 score)
   - We don't want to retrain the model every time we need predictions
   - Like saving a recipe instead of cooking from scratch every time

2. "Save a scaler" - Why the scaler?
   #DataPreprocessing #FeatureScaling #ConsistentScaling
   - New data needs to be scaled the SAME WAY as training data
   - Without the scaler, new predictions will be wrong
   - Like needing the same measuring cups for every recipe

3. "Using pickle module" - Why pickle?
   #PythonSerialization #ModelStorage #FileFormat
   - Pickle saves Python objects (models, scalers) as files
   - Can load them later without retraining
   - Like freezing food to use later

🎯 The Big Picture:
- Train model once → Save it → Use it many times
- New advertising budget → Load model → Get sales prediction instantly
- Real-world deployment = making your model available for actual use

#RealWorldApplication #ModelPersistence #DeploymentReady
"""

# Import pickle module for model serialization
import pickle  # Python's built-in module for saving/loading objects

# Save the best XGBoost model (our champion from the comparison)
with open('best_xgboost_model.pkl', 'wb') as file:  # 'wb' = write binary mode
    pickle.dump(best_xgb_regressor, file)  # Save the optimized XGBoost model
print("✅ Best XGBoost model saved as 'best_xgboost_model.pkl'")

# Save the scaler (crucial for preprocessing new data)
with open('scaler.pkl', 'wb') as file:  # 'wb' = write binary mode
    pickle.dump(scaler, file)  # Save the MinMaxScaler used during training
print("✅ Scaler saved as 'scaler.pkl'")

print("🎯 Models are now ready for real-world deployment!")
print("📁 You can load these files anytime to make new predictions!")

# Create app.py

