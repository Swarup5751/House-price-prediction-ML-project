import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define column names for Boston Housing dataset
COLUMN_NAMES = [
    'CRIM',     # Per capita crime rate by town
    'ZN',       # Proportion of residential land zoned for lots over 25,000 sq.ft.
    'INDUS',    # Proportion of non-retail business acres per town
    'CHAS',     # Charles River dummy variable (1 if tract bounds river; 0 otherwise)
    'NOX',      # Nitric oxides concentration (parts per 10 million)
    'RM',       # Average number of rooms per dwelling
    'AGE',      # Proportion of owner-occupied units built prior to 1940
    'DIS',      # Weighted distances to five Boston employment centres
    'RAD',      # Index of accessibility to radial highways
    'TAX',      # Full-value property-tax rate per $10,000
    'PTRATIO',  # Pupil-teacher ratio by town
    'B',        # 1000(Bk - 0.63)^2 where Bk is the proportion of Black residents by town
    'LSTAT',    # % lower status of the population
    'MEDV'      # Median value of owner-occupied homes in $1000's (TARGET)
]

def load_and_explore_data(filepath):
    """Load dataset and perform initial exploration"""
    print("=" * 80)
    print("STEP 1: DATA LOADING AND EXPLORATION")
    print("=" * 80)
    
    # Load data
    df = pd.read_csv(filepath, delim_whitespace=True, header=None, names=COLUMN_NAMES)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of samples: {df.shape[0]}")
    print(f"Number of features: {df.shape[1] - 1}")
    
    print("\n--- First Few Rows ---")
    print(df.head())
    
    print("\n--- Dataset Info ---")
    print(df.info())
    
    print("\n--- Statistical Summary ---")
    print(df.describe())
    
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(f"Total missing values: {missing.sum()}")
    
    print("\n--- Target Variable (MEDV) Statistics ---")
    print(f"Mean: ${df['MEDV'].mean():.2f}k")
    print(f"Median: ${df['MEDV'].median():.2f}k")
    print(f"Min: ${df['MEDV'].min():.2f}k")
    print(f"Max: ${df['MEDV'].max():.2f}k")
    print(f"Std Dev: ${df['MEDV'].std():.2f}k")
    
    return df

def visualize_data(df):
    """Create visualizations for data exploration"""
    print("\n" + "=" * 80)
    print("STEP 2: DATA VISUALIZATION")
    print("=" * 80)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Target variable distribution
    ax1 = plt.subplot(3, 3, 1)
    df['MEDV'].hist(bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Median House Price ($1000s)', fontsize=10)
    plt.ylabel('Frequency', fontsize=10)
    plt.title('Distribution of House Prices', fontsize=12, fontweight='bold')
    plt.axvline(df['MEDV'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: ${df["MEDV"].mean():.2f}k')
    plt.legend()
    
    # 2. Correlation heatmap
    ax2 = plt.subplot(3, 3, 2)
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix[['MEDV']].sort_values(by='MEDV', ascending=False), 
                annot=True, cmap='coolwarm', center=0, ax=ax2, cbar_kws={'label': 'Correlation'})
    plt.title('Feature Correlations with Price', fontsize=12, fontweight='bold')
    
    # 3. Scatter plot: Rooms vs Price
    ax3 = plt.subplot(3, 3, 3)
    plt.scatter(df['RM'], df['MEDV'], alpha=0.5, s=30)
    plt.xlabel('Average Number of Rooms', fontsize=10)
    plt.ylabel('House Price ($1000s)', fontsize=10)
    plt.title('Rooms vs House Price', fontsize=12, fontweight='bold')
    z = np.polyfit(df['RM'], df['MEDV'], 1)
    p = np.poly1d(z)
    plt.plot(df['RM'], p(df['RM']), "r--", alpha=0.8, linewidth=2)
    
    # 4. Scatter plot: LSTAT vs Price
    ax4 = plt.subplot(3, 3, 4)
    plt.scatter(df['LSTAT'], df['MEDV'], alpha=0.5, s=30, color='orange')
    plt.xlabel('% Lower Status Population', fontsize=10)
    plt.ylabel('House Price ($1000s)', fontsize=10)
    plt.title('Lower Status % vs House Price', fontsize=12, fontweight='bold')
    z = np.polyfit(df['LSTAT'], df['MEDV'], 1)
    p = np.poly1d(z)
    plt.plot(df['LSTAT'], p(df['LSTAT']), "r--", alpha=0.8, linewidth=2)
    
    # 5. Crime rate distribution
    ax5 = plt.subplot(3, 3, 5)
    df['CRIM'].hist(bins=30, edgecolor='black', alpha=0.7, color='green')
    plt.xlabel('Crime Rate per Capita', fontsize=10)
    plt.ylabel('Frequency', fontsize=10)
    plt.title('Crime Rate Distribution', fontsize=12, fontweight='bold')
    
    # 6. NOX concentration
    ax6 = plt.subplot(3, 3, 6)
    plt.scatter(df['NOX'], df['MEDV'], alpha=0.5, s=30, color='purple')
    plt.xlabel('NOX Concentration', fontsize=10)
    plt.ylabel('House Price ($1000s)', fontsize=10)
    plt.title('Air Quality vs House Price', fontsize=12, fontweight='bold')
    
    # 7. Age distribution
    ax7 = plt.subplot(3, 3, 7)
    df['AGE'].hist(bins=30, edgecolor='black', alpha=0.7, color='brown')
    plt.xlabel('% Pre-1940 Buildings', fontsize=10)
    plt.ylabel('Frequency', fontsize=10)
    plt.title('Building Age Distribution', fontsize=12, fontweight='bold')
    
    # 8. Distance to employment
    ax8 = plt.subplot(3, 3, 8)
    plt.scatter(df['DIS'], df['MEDV'], alpha=0.5, s=30, color='teal')
    plt.xlabel('Distance to Employment Centers', fontsize=10)
    plt.ylabel('House Price ($1000s)', fontsize=10)
    plt.title('Distance vs House Price', fontsize=12, fontweight='bold')
    
    # 9. Box plot for CHAS (categorical)
    ax9 = plt.subplot(3, 3, 9)
    df.boxplot(column='MEDV', by='CHAS', ax=ax9)
    plt.xlabel('Charles River Bound (0=No, 1=Yes)', fontsize=10)
    plt.ylabel('House Price ($1000s)', fontsize=10)
    plt.title('River Proximity vs Price', fontsize=12, fontweight='bold')
    plt.suptitle('')  # Remove default title
    
    plt.tight_layout()
    img_path = os.path.join(OUTPUT_DIR, '01_data_exploration.png')
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {img_path}")
    plt.close()

def prepare_data(df):
    """Prepare data for modeling: feature scaling and train/test split"""
    print("\n" + "=" * 80)
    print("STEP 3: DATA PREPARATION")
    print("=" * 80)
    
    # Separate features and target
    X = df.drop('MEDV', axis=1)
    y = df['MEDV']
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"Test set size: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    
    # Feature Scaling using StandardScaler
    print("\n--- Feature Scaling ---")
    print("Applying StandardScaler (z-score normalization)")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for easier handling
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
    
    print(f"✓ Features scaled to mean=0, std=1")
    
    # Display scaling statistics
    print("\nScaling Statistics (Training Set):")
    print(f"Mean: {X_train_scaled.mean().mean():.6f}")
    print(f"Std Dev: {X_train_scaled.std().mean():.6f}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple regression models and compare performance"""
    print("\n" + "=" * 80)
    print("STEP 4: MODEL TRAINING AND EVALUATION")
    print("=" * 80)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0, random_state=42),
        'Lasso Regression': Lasso(alpha=0.1, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                     scoring='neg_mean_squared_error')
        cv_rmse = np.sqrt(-cv_scores.mean())
        
        results[name] = {
            'model': model,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'test_mae': test_mae,
            'cv_rmse': cv_rmse,
            'y_test_pred': y_test_pred
        }
        
        print(f"Training RMSE: ${train_rmse:.3f}k")
        print(f"Test RMSE: ${test_rmse:.3f}k")
        print(f"Training R²: {train_r2:.4f}")
        print(f"Test R²: {test_r2:.4f}")
        print(f"Test MAE: ${test_mae:.3f}k")
        print(f"Cross-Val RMSE: ${cv_rmse:.3f}k")
        print(f"Overfitting Gap: {abs(train_rmse - test_rmse):.3f}")
    
    return results

def visualize_model_performance(results, y_test):
    """Create comprehensive visualizations of model performance"""
    print("\n" + "=" * 80)
    print("STEP 5: PERFORMANCE VISUALIZATION")
    print("=" * 80)
    
    # Extract metrics for comparison
    model_names = list(results.keys())
    test_rmse = [results[m]['test_rmse'] for m in model_names]
    test_r2 = [results[m]['test_r2'] for m in model_names]
    test_mae = [results[m]['test_mae'] for m in model_names]
    cv_rmse = [results[m]['cv_rmse'] for m in model_names]
    
    # Create comprehensive performance visualization
    fig = plt.figure(figsize=(20, 12))
    
    # 1. RMSE Comparison
    ax1 = plt.subplot(2, 3, 1)
    x_pos = np.arange(len(model_names))
    bars = plt.bar(x_pos, test_rmse, alpha=0.8, edgecolor='black')
    plt.xlabel('Model', fontsize=11, fontweight='bold')
    plt.ylabel('RMSE ($1000s)', fontsize=11, fontweight='bold')
    plt.title('Test RMSE Comparison\n(Lower is Better)', fontsize=12, fontweight='bold')
    plt.xticks(x_pos, model_names, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # Color bars based on performance
    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    # Add value labels
    for i, v in enumerate(test_rmse):
        plt.text(i, v + 0.1, f'${v:.2f}k', ha='center', va='bottom', fontweight='bold')
    
    # 2. R² Score Comparison
    ax2 = plt.subplot(2, 3, 2)
    bars = plt.bar(x_pos, test_r2, alpha=0.8, edgecolor='black')
    plt.xlabel('Model', fontsize=11, fontweight='bold')
    plt.ylabel('R² Score', fontsize=11, fontweight='bold')
    plt.title('Test R² Comparison\n(Higher is Better)', fontsize=12, fontweight='bold')
    plt.xticks(x_pos, model_names, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, 1)
    
    # Color bars
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    # Add value labels
    for i, v in enumerate(test_r2):
        plt.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. MAE Comparison
    ax3 = plt.subplot(2, 3, 3)
    bars = plt.bar(x_pos, test_mae, alpha=0.8, edgecolor='black', color='coral')
    plt.xlabel('Model', fontsize=11, fontweight='bold')
    plt.ylabel('MAE ($1000s)', fontsize=11, fontweight='bold')
    plt.title('Test MAE Comparison\n(Lower is Better)', fontsize=12, fontweight='bold')
    plt.xticks(x_pos, model_names, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(test_mae):
        plt.text(i, v + 0.1, f'${v:.2f}k', ha='center', va='bottom', fontweight='bold')
    
    # 4. Cross-validation RMSE
    ax4 = plt.subplot(2, 3, 4)
    bars = plt.bar(x_pos, cv_rmse, alpha=0.8, edgecolor='black', color='skyblue')
    plt.xlabel('Model', fontsize=11, fontweight='bold')
    plt.ylabel('CV RMSE ($1000s)', fontsize=11, fontweight='bold')
    plt.title('Cross-Validation RMSE\n(5-Fold)', fontsize=12, fontweight='bold')
    plt.xticks(x_pos, model_names, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(cv_rmse):
        plt.text(i, v + 0.1, f'${v:.2f}k', ha='center', va='bottom', fontweight='bold')
    
    # 5. Actual vs Predicted (Best Model)
    best_model_name = min(results.keys(), key=lambda x: results[x]['test_rmse'])
    best_predictions = results[best_model_name]['y_test_pred']
    
    ax5 = plt.subplot(2, 3, 5)
    plt.scatter(y_test, best_predictions, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Price ($1000s)', fontsize=11, fontweight='bold')
    plt.ylabel('Predicted Price ($1000s)', fontsize=11, fontweight='bold')
    plt.title(f'Actual vs Predicted\n({best_model_name})', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Add R² annotation
    r2 = results[best_model_name]['test_r2']
    plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax5.transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 6. Residuals Plot
    ax6 = plt.subplot(2, 3, 6)
    residuals = y_test - best_predictions
    plt.scatter(best_predictions, residuals, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Price ($1000s)', fontsize=11, fontweight='bold')
    plt.ylabel('Residuals ($1000s)', fontsize=11, fontweight='bold')
    plt.title(f'Residual Plot\n({best_model_name})', fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3)
    
    # Add residual statistics
    plt.text(0.05, 0.95, f'Mean: {residuals.mean():.3f}\nStd: {residuals.std():.3f}',
             transform=ax6.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    img_path = os.path.join(OUTPUT_DIR, '02_model_performance.png')
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {img_path}")
    plt.close()
    
    return best_model_name

def visualize_feature_importance(results, X_train):
    """Visualize feature importance for tree-based models"""
    print("\n" + "=" * 80)
    print("STEP 6: FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    tree_models = ['Random Forest', 'Gradient Boosting']
    
    for idx, model_name in enumerate(tree_models):
        if model_name in results:
            model = results[model_name]['model']
            importances = model.feature_importances_
            feature_names = X_train.columns
            
            # Sort features by importance
            indices = np.argsort(importances)[::-1]
            
            ax = axes[idx]
            bars = ax.barh(range(len(importances)), importances[indices], alpha=0.8, edgecolor='black')
            ax.set_yticks(range(len(importances)))
            ax.set_yticklabels(feature_names[indices])
            ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
            ax.set_title(f'Feature Importance\n{model_name}', fontsize=13, fontweight='bold')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)
            
            # Color bars by importance
            colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bars)))
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            # Add value labels
            for i, v in enumerate(importances[indices]):
                ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontweight='bold')
            
            print(f"\n{model_name} - Top 5 Most Important Features:")
            for i in range(min(5, len(importances))):
                print(f"  {i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
    
    plt.tight_layout()
    img_path = os.path.join(OUTPUT_DIR, '03_feature_importance.png')
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {img_path}")
    plt.close()

def generate_summary_report(results, best_model_name):
    """Generate a comprehensive summary report"""
    print("\n" + "=" * 80)
    print("FINAL SUMMARY REPORT")
    print("=" * 80)
    
    summary = []
    summary.append("=" * 80)
    summary.append("HOUSE PRICE PREDICTION - MACHINE LEARNING PROJECT")
    summary.append("=" * 80)
    summary.append("")
    summary.append("PROJECT OVERVIEW:")
    summary.append("-" * 80)
    summary.append("Task: Predict median house prices using regression models")
    summary.append("Dataset: Boston Housing Dataset (506 samples, 13 features)")
    summary.append("Tech Stack: Python, Pandas, NumPy, Scikit-learn, Matplotlib")
    summary.append("")
    summary.append("DATA PREPROCESSING:")
    summary.append("-" * 80)
    summary.append("✓ Feature Scaling: StandardScaler (z-score normalization)")
    summary.append("✓ Train/Test Split: 80/20 (404 train, 102 test)")
    summary.append("✓ Categorical Encoding: CHAS (binary variable, no encoding needed)")
    summary.append("")
    summary.append("MODELS EVALUATED:")
    summary.append("-" * 80)
    
    # Create comparison table
    summary.append(f"{'Model':<25} {'Test RMSE':>12} {'Test R²':>10} {'Test MAE':>12} {'CV RMSE':>12}")
    summary.append("-" * 80)
    
    for name in results.keys():
        summary.append(
            f"{name:<25} "
            f"${results[name]['test_rmse']:>10.3f}k "
            f"{results[name]['test_r2']:>9.4f} "
            f"${results[name]['test_mae']:>10.3f}k "
            f"${results[name]['cv_rmse']:>10.3f}k"
        )
    
    summary.append("")
    summary.append("BEST MODEL:")
    summary.append("-" * 80)
    summary.append(f"Model: {best_model_name}")
    summary.append(f"Test RMSE: ${results[best_model_name]['test_rmse']:.3f}k")
    summary.append(f"Test R² Score: {results[best_model_name]['test_r2']:.4f}")
    summary.append(f"Test MAE: ${results[best_model_name]['test_mae']:.3f}k")
    summary.append(f"Cross-Validation RMSE: ${results[best_model_name]['cv_rmse']:.3f}k")
    summary.append("")
    summary.append("INTERPRETATION:")
    summary.append("-" * 80)
    r2 = results[best_model_name]['test_r2']
    summary.append(f"• The model explains {r2*100:.2f}% of variance in house prices")
    rmse = results[best_model_name]['test_rmse']
    summary.append(f"• Average prediction error: ±${rmse:.2f}k")
    mae = results[best_model_name]['test_mae']
    summary.append(f"• Typical absolute error: ${mae:.2f}k")
    summary.append("")
    summary.append("KEY INSIGHTS:")
    summary.append("-" * 80)
    summary.append("• Number of rooms (RM) is the strongest predictor of price")
    summary.append("• Lower status % (LSTAT) has strong negative correlation with price")
    summary.append("• Crime rate (CRIM) negatively impacts house values")
    summary.append("• Air quality (NOX) inversely correlates with price")
    summary.append("• Charles River proximity (CHAS) provides moderate price premium")
    summary.append("")
    summary.append("VISUALIZATIONS GENERATED:")
    summary.append("-" * 80)
    summary.append("1. 01_data_exploration.png - Data distribution and correlations")
    summary.append("2. 02_model_performance.png - Model comparison and predictions")
    summary.append("3. 03_feature_importance.png - Feature importance rankings")
    summary.append("")
    summary.append("=" * 80)
    summary.append("Project completed successfully!")
    summary.append("=" * 80)
    
    report_text = "\n".join(summary)
    print(report_text)
    
    # Save to file
    report_path = os.path.join(OUTPUT_DIR, 'summary_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n✓ Saved: {report_path}")

def main():
    """Main execution pipeline"""
    print("\n" + "=" * 80)
    print(" " * 20 + "HOUSE PRICE PREDICTION PROJECT")
    print(" " * 25 + "Machine Learning Pipeline")
    print("=" * 80)
    
    # Step 1: Load and explore data
    local_path = os.path.join(os.path.dirname(__file__), 'housing.csv')
    if os.path.exists(local_path):
        df = load_and_explore_data(local_path)
    else:
        df = load_and_explore_data('/mnt/user-data/uploads/housing.csv')
    
    # Step 2: Visualize data
    visualize_data(df)
    
    # Step 3: Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    
    # Step 4: Train models
    results = train_models(X_train, y_train, X_test, y_test)
    
    # Step 5: Visualize performance
    best_model_name = visualize_model_performance(results, y_test)
    
    # Step 6: Feature importance
    visualize_feature_importance(results, X_train)
    
    # Step 7: Generate summary
    generate_summary_report(results, best_model_name)
    
    print("\n" + "=" * 80)
    print(f"All outputs saved to {OUTPUT_DIR}")
    print("=" * 80)
    print("\n🎉 Pipeline execution completed successfully! 🎉\n")

if __name__ == "__main__":
    main()