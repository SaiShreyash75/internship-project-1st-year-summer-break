import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

np.random.seed(42)
advertising = np.random.uniform(10, 100, 100)
sales = 3 + 1.5 * advertising + np.random.normal(0, 5, 100)
df = pd.DataFrame({"Advertising": advertising, "Sales": sales})

X = df[["Advertising"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print(f"Intercept: {lr.intercept_:.4f}")
print(f"Slope: {lr.coef_[0]:.4f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
