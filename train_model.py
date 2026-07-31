# ----------------------------------------------------------
# STEP 1 : Import Libraries
# ----------------------------------------------------------

import joblib

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

# ----------------------------------------------------------
# STEP 2 : Load Dataset
# ----------------------------------------------------------

housing = fetch_california_housing(as_frame=True)

df = housing.frame

# ----------------------------------------------------------
# STEP 3 : Separate Features and Target
# ----------------------------------------------------------

X = df.drop("MedHouseVal", axis=1)

y = df["MedHouseVal"]

# ----------------------------------------------------------
# STEP 4 : Split Dataset
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42

)

# ----------------------------------------------------------
# STEP 5 : Create Model
# ----------------------------------------------------------

model = RandomForestRegressor(

    n_estimators=100,

    random_state=42

)

# ----------------------------------------------------------
# STEP 6 : Train Model
# ----------------------------------------------------------

model.fit(

    X_train,

    y_train

)

# ----------------------------------------------------------
# STEP 7 : Save Model
# ----------------------------------------------------------

joblib.dump(

    model,

    "house_price_model.pkl"

)

print("Model Trained Successfully")

print("house_price_model.pkl Created")