# Sales Prediction Project + Deployment

## Overview
This project implements a machine learning model to predict sales based on advertising expenditure across different media channels (TV, Radio, Newspaper). The project includes data analysis, model training, and deployment pipeline.

## Project Structure
```
sales-prediction-project-deployment/
├── Advertising.csv                           # Dataset with advertising spend and sales data
├── Sales Prediction Project + Deployment.py  # Main analysis and model training script
├── IMPLEMENTATION_PLAN.md                    # Project implementation roadmap
├── README.md                                 # Project documentation
└── .gitignore                               # Git ignore file
```

## Dataset
The dataset contains advertising budget allocation and corresponding sales:
- **TV**: Advertising spend on TV (in thousands)
- **Radio**: Advertising spend on Radio (in thousands)
- **Newspaper**: Advertising spend on Newspaper (in thousands)
- **Sales**: Product sales (target variable)

## Implementation Plan
1. Library Imports
2. Load Data
3. Handling missing and duplicated data
4. Statistical Summary
5. EDA & Data visualization
6. Encoding
7. Feature Scaling
8. Splitting data
9. Training and evaluation of model
10. Model comparison
11. Conclusion

## Technologies Used
- **Python 3.11**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical operations
- **Scikit-learn** - Machine learning models and evaluation
- **Matplotlib & Seaborn** - Data visualization

## Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Running the Analysis
```bash
python "Sales Prediction Project + Deployment.py"
```

## Models Implemented
- K-Nearest Neighbors (KNN) Regressor
- Lasso Regression (with cross-validation)
- Additional models for comparison (to be implemented)

## Evaluation Metrics
- Mean Squared Error (MSE)
- R-squared Score (R²)
- Feature importance analysis using mutual information

## Future Enhancements
- [ ] Add more regression models (Random Forest, XGBoost)
- [ ] Implement hyperparameter tuning
- [ ] Create deployment pipeline
- [ ] Add API endpoint for predictions
- [ ] Develop web interface for model interaction

## Contributing
Feel free to fork this repository and submit pull requests with improvements.

## License
This project is open source and available under the MIT License.

## Author
Jerry Lai

## Acknowledgments
- Dataset source: [To be added]
- Inspired by various sales prediction tutorials and best practices