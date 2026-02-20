import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
data = {
    'StudyHours': [2, 4, 6, 8, 10, 12, 1, 3, 5, 7],
    'PreviousScore': [45, 50, 55, 65, 70, 75, 40, 48, 58, 68],
    'FinalScore': [50, 55, 60, 70, 78, 82, 45, 52, 62, 72]
}
df = pd.DataFrame(data)
X = df[['StudyHours', 'PreviousScore']]
y = df['FinalScore']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")
plt.title("Student Performance Prediction")
plt.show()