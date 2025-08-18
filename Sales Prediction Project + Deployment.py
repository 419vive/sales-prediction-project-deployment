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


# scatter and pair plots¶
