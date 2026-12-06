import joblib
from matplotlib import pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset (in Google Colab: mount Drive first and point to your CSV path)
df = pd.read_csv("student_performance_dataset.csv")

num_features = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores",
]
cat_features = [
    "Gender",
    "Parental_Education_Level",
    "Internet_Access_at_Home",
    "Extracurricular_Activities",
]
target = "Final_Exam_Score"

X = df[num_features + cat_features]
y = df[target]

# 2. Preprocessing pipeline (excludes Student_ID and target-derived Pass_Fail)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)

# 3. Standard 80/20 train-test split comparison
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=300, random_state=42
    ),
    "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
}

for name, reg in models.items():
  pipe = Pipeline(steps=[("prep", preprocessor), ("model", reg)])
  pipe.fit(X_train, y_train)
  preds = pipe.predict(X_test)
  cv_r2 = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()
  print(f"--- {name} ---")
  print(f"MAE:          {mean_absolute_error(y_test, preds):.2f}")
  print(f"RMSE:         {root_mean_squared_error(y_test, preds):.2f}")
  print(f"Test R2:      {r2_score(y_test, preds):.4f}")
  print(f"5-Fold CV R2: {cv_r2:.4f}\n")

# 4. Stricter split grouped by Student_ID (no shared Student_ID across train/test)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(X, y, groups=df["Student_ID"]))

rf_pipe = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=300, random_state=42)),
    ]
)
rf_pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
group_preds = rf_pipe.predict(X.iloc[te_idx])
print(
    "GroupShuffleSplit RF ->"
    f" MAE: {mean_absolute_error(y.iloc[te_idx], group_preds):.2f} |"
    f" R2: {r2_score(y.iloc[te_idx], group_preds):.4f}"
)

# Fit on full dataset & save pipeline
rf_pipe.fit(X, y)
joblib.dump(rf_pipe, "student_performance_best_model.joblib")

# 5. Predict on a sample new student
new_student = pd.DataFrame([{
    "Study_Hours_per_Week": 28,
    "Attendance_Rate": 88.5,
    "Past_Exam_Scores": 84,
    "Gender": "Female",
    "Parental_Education_Level": "Bachelors",
    "Internet_Access_at_Home": "Yes",
    "Extracurricular_Activities": "Yes",
}])
predicted_score = float(rf_pipe.predict(new_student)[0])
predicted_status = "Pass" if predicted_score >= 60 else "Fail"
print(
    f"Predicted Final_Exam_Score: {predicted_score:.2f} ({predicted_status})"
)