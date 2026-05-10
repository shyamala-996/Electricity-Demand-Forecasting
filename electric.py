'''
Electricity Demand Forecasting
Objective
Predict future electricity demand.
Requirements
    Historical power consumption dataset
    Temperature integration
    Festival season analysis
    Demand forecasting graph
    Hourly prediction system
    Energy usage comparison charts
    Department-wise consumption report
'''

# Historical Power Consumption Dataset
import pandas as pd
import numpy as np

np.random.seed(42)

hours = list(range(1, 25))

data = {
    "hour": hours,
    "temperature": np.random.randint(25, 40, 24),
    "festival_season": np.random.randint(0, 2, 24),
    "department_consumption": np.random.randint(100, 500, 24),
    "power_consumption": np.random.randint(1000, 5000, 24)
}

df = pd.DataFrame(data)

df.to_csv("electricity_dataset.csv", index=False)

print("Dataset Created Successfully")
print(df)

# Electricity Demand Forecasting Model
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

# -----------------------------------
# Features and Target
# -----------------------------------
X = data[[
    'hour',
    'temperature',
    'festival_season',
    'department_consumption'
]]

y = data['power_consumption']

# -----------------------------------
# Split Dataset
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Train Model
# -----------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------------
# Prediction
# -----------------------------------
y_pred = model.predict(X_test)

# -----------------------------------
# Accuracy Metrics
# -----------------------------------
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

print("------------ MODEL ACCURACY ------------")

print("MAE :", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("R2 Score:", round(r2, 2))

# Temperature Integration Analysis
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

# -----------------------------------
# Graph
# -----------------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    data['temperature'],
    data['power_consumption']
)

plt.xlabel("Temperature")

plt.ylabel("Power Consumption")

plt.title("Temperature vs Electricity Demand")

plt.grid(True)

plt.show()

# Festival Season Analysis
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

# -----------------------------------
# Festival Analysis
# -----------------------------------
festival_data = data.groupby(
    'festival_season'
)['power_consumption'].mean()

print(festival_data)

# -----------------------------------
# Graph
# -----------------------------------
festival_data.plot(kind='bar')

plt.xlabel("Festival Season")

plt.ylabel("Average Consumption")

plt.title("Festival Season Electricity Demand")

plt.show()

# Demand Forecasting Graph
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

# -----------------------------------
# Graph
# -----------------------------------
plt.figure(figsize=(10, 5))

plt.plot(
    data['hour'],
    data['power_consumption'],
    marker='o'
)

plt.xlabel("Hour")

plt.ylabel("Power Consumption")

plt.title("Hourly Electricity Demand Forecast")

plt.grid(True)

plt.show()

# Hourly Prediction System
import pandas as pd

from sklearn.linear_model import LinearRegression

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

X = data[[
    'hour',
    'temperature',
    'festival_season',
    'department_consumption'
]]

y = data['power_consumption']

# -----------------------------------
# Train Model
# -----------------------------------
model = LinearRegression()

model.fit(X, y)

# -----------------------------------
# User Input
# -----------------------------------
hour = int(input("Enter Hour (1-24): "))

temperature = float(input("Enter Temperature: "))

festival = int(input("Festival Season (0/1): "))

department = float(
    input("Enter Department Consumption: ")
)

# -----------------------------------
# Prediction
# -----------------------------------
input_data = pd.DataFrame([[
    hour,
    temperature,
    festival,
    department
]], columns=[
    'hour',
    'temperature',
    'festival_season',
    'department_consumption'
])

prediction = model.predict(input_data)[0]

print(
    "\nPredicted Electricity Demand:",
    round(prediction, 2)
)

# Energy Usage Comparison Charts
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

# -----------------------------------
# Comparison Chart
# -----------------------------------
plt.figure(figsize=(10, 5))

plt.bar(
    data['hour'],
    data['power_consumption']
)

plt.xlabel("Hour")

plt.ylabel("Power Consumption")

plt.title("Hourly Electricity Usage Comparison")

plt.show()

# Department-Wise Consumption Report
import pandas as pd

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("electricity_dataset.csv")

# -----------------------------------
# Department Report
# -----------------------------------
report = data.groupby(
    'hour'
)['department_consumption'].sum()

print("Department Wise Consumption Report")

print(report)

