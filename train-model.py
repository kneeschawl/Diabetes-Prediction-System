import pandas as pd  # Importing pandas for handling data (reading, manipulating datasets)
import numpy as np  # Importing numpy for numerical operations (needed for data manipulation)
import pickle  # Importing pickle to save the trained model and scaler so we don't have to retrain every time
from sklearn.model_selection import train_test_split  # Importing train_test_split to divide the dataset into training and testing sets
from sklearn.preprocessing import StandardScaler, LabelEncoder  # Importing tools to scale data and encode categorical data
from sklearn.ensemble import RandomForestClassifier  # Importing RandomForestClassifier for machine learning model


# Step 1: Load the dataset
df = pd.read_csv(r'C:\Users\Dell\OneDrive\Desktop\diabetes_prediction_dataset.csv')  # Reading the dataset from a CSV file
df.dropna(inplace=True)  # Dropping rows with missing values to avoid errors during training


# Step 2: Encode categorical features into numeric values (important for ML models)
le_gender = LabelEncoder()  # LabelEncoder to convert 'gender' column values into numbers
le_smoking = LabelEncoder()  # LabelEncoder to convert 'smoking_history' column into numbers


df['gender'] = le_gender.fit_transform(df['gender'])  # Converting 'Male' to 0, 'Female' to 1
df['smoking_history'] = le_smoking.fit_transform(df['smoking_history'].astype(str))  # Encoding smoking history as numbers


# Step 3: Split data into features (X) and target (y)
X = df.drop(columns='diabetes')  # 'X' contains the input features (everything except the 'diabetes' column)
y = df['diabetes']  # 'y' is the target variable (whether or not someone has diabetes)


# Step 4: Split the data into training and testing sets (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # Randomly split the data


# Step 5: Normalize the feature values (this makes sure all features are on the same scale)
scaler = StandardScaler()  # Create an instance of StandardScaler for normalization
X_train = scaler.fit_transform(X_train)  # Fit the scaler to the training data and transform it
X_test = scaler.transform(X_test)  # Transform the test data using the already fitted scaler


# Step 6: Train the machine learning model (Random Forest Classifier)
model = RandomForestClassifier(n_estimators=100, random_state=42)  # Create the Random Forest model with 250 decision trees
model.fit(X_train, y_train)  # Train the model using the training data


# Step 7: Save the trained model and scaler using pickle (to use later without retraining)
with open("trained-diabetes-model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)  # Save the trained model to a file
    pickle.dump(scaler, model_file)  # Save the scaler to a file so we can scale inputs the same way


# Step 8: Print a message indicating that the training is complete and the model has been saved
print("Model training complete! Model saved as 'trained-diabetes-model.pkl'.")  # Confirmation message to indicate completion