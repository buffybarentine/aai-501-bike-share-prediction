# AAI-501 Group 3 Final Project

## Low-Impact Maintenance Windows: Triangulating Bike-Share Demand with Forecasting, Regression and Clustering


This project was completed for the AAI-501 course in the Applied Artificial Intelligence Program at the University of San Diego.

**Project Status:** Completed

## Project Objective

The goal of this project was to find the best time to schedule bike-share maintenance while affecting as few riders as possible.

We used time, weather, and calendar data to study rental patterns, predict hourly demand, group similar rider behavior, and identify the hours when bike demand is usually at its lowest.

## Contributors

- **Buffy Barentine** – Data cleaning and preparation, training and testing datasets, exploratory data analysis, visualizations, and Linear Regression.
- **Angelo Walsh** – Machine-learning processing, Gradient Boosting model development, data preparation for boosted modeling, and model evaluation.
- **James Arenas** – Decision Tree model development and tuning, supervised-model comparison, feature-importance analysis, and maintenance-window analysis.

All group members also contributed to discussing the results, interpreting the findings, and completing the final report and presentation.

## Dataset

The project uses the UCI Bike Sharing dataset. It contains 17,379 hourly observations from the Capital Bikeshare system in Washington, D.C., during 2011 and 2012.

The main target variable is `cnt`, which represents the total number of bike rentals during each hour.

The `casual` and `registered` columns were not included as model inputs because they add directly to `cnt`. Including them would cause data leakage.

## Research Questions

1. When is hourly bike-share demand usually at its lowest?
2. How well can different forecasting and machine-learning models predict bike demand?
3. Which time, weather, and calendar features have the biggest effect on rentals?
4. Can rider and demand patterns be grouped into useful segments?
5. Which three-hour periods would cause the least disruption when scheduling maintenance?

## Methods Used

- Data cleaning and preparation
- Exploratory data analysis
- Time-series forecasting
- Linear Regression
- Decision Tree Regression
- Gradient Boosting
- K-Means Clustering
- Time-series cross-validation
- Data visualization

## Main Results

We compared four supervised models using a time-based 80/20 training and testing split.
| Model | Testing MAE | Testing RMSE | Testing R² |
|---|---:|---:|---:|
| Tuned Decision Tree | 54.85 | 83.36 | 0.857 |
| Baseline Decision Tree | 58.31 | 94.71 | 0.815 |
| Gradient Boosting | 62.95 | 93.21 | 0.821 |
| Linear Regression | 98.77 | 133.99 | 0.631 |

The tuned Decision Tree had the lowest testing error. Hour of the day was the most important feature, followed by temperature, year, and working-day status.

![Testing MAE by supervised model](./supervised_model_mae_comparison.png)

![Decision tree feature importance](./decision_tree_feature_importance.png)

## Final Recommendation

The results pointed toward two early-morning maintenance windows:

- **Primary window:** Working days from 2:00 a.m. to 5:00 a.m.
- **Secondary window:** Weekends or holidays from 3:00 a.m. to 6:00 a.m.

The working-day window had the lowest demand, with about 19 expected rentals across the full three-hour period. Demand during this window was about 96.7% below the overall working-day average.

The weekend or holiday window had about 43 expected rentals across the full three-hour period. Demand was about 92.2% below the overall weekend or holiday average.

![Final maintenance-window comparison](./final_maintenance_window_comparison.png)

These are general recommendations. An actual maintenance plan should also consider staffing, station-level demand, weather, special events, and current operating information.

## Technologies

- Python
- Jupyter Notebook
- Pandas and NumPy
- Scikit-learn
- Statsmodels
- Matplotlib and Seaborn
- PyArrow
- Git and GitHub

## Viewing the Project

The notebooks, code, and graphs can be viewed directly in this GitHub repository.

To run a notebook, download it and open it in Jupyter Notebook or Google Colab. The `hour.csv` dataset may also need to be uploaded or its file path updated before running the code.

UCB Bike Sharing dataset: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

## Limitations

- The dataset only covers 2011 and 2012.
- The data comes from one bike-share system in Washington, D.C., so the results may not apply to every city.
- Station-level demand, maintenance records, bike availability, and special events were not included.
- Weather and rider behavior may have changed since the data was collected.
- The recommended maintenance windows are based on historical patterns and should be checked against current operating data.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Acknowledgments

Thank you to Professor Friesen and Professor Van Benschoten at the University of San Diego for their guidance, and to Hadi Fanaee-T and Joao Gama for providing the UCI Bike Sharing dataset.
