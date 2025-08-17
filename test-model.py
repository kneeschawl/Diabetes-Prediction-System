import pickle
import numpy as np


# Load the trained model and scaler from the file
# The model is used to make predictions, and the scaler is used to scale user inputs the same way the model was trained.
with open("trained-diabetes-model.pkl", "rb") as model_file:
    model = pickle.load(model_file)  # This loads the pre-trained RandomForest model
    scaler = pickle.load(model_file)  # This loads the pre-trained StandardScaler used during model training


# Function to predict if a person has diabetes based on their input data
def predict_diabetes(user_input):
    # We scale the user's input just like we did when training the model (to make sure it's in the correct range)
    user_input_scaled = scaler.transform([user_input])
   
    # Now, we ask the model to make a prediction based on the scaled input data
    prediction = model.predict(user_input_scaled)
   
    # If the model predicts '1' (diabetes), we tell the user they might have diabetes
    if prediction[0] == 1:
        print("The person is predicted to have diabetes.")
        print("")
    else:
        print("The person is predicted not to have diabetes.")
   
# Function to collect the user's data as input
def get_user_input():
    print("Please enter the following information about yourself:")


    # Asking for gender and assigning 0 for 'Male' and 1 for 'Female'
    gender = input("Gender (Male/Female): ")
    gender = 0 if gender.lower() == 'male' else 1  # If 'Male', assign 0, otherwise assign 1 for 'Female'


    # Asking for age, and ensuring the value is a valid float
    age = float(input("Age (years): "))
   
    # Asking if the person has hypertension (0 = No, 1 = Yes)
    hypertension = int(input("Hypertension (0 = No, 1 = Yes): "))
   
    # Asking if the person has heart disease (0 = No, 1 = Yes)
    heart_disease = int(input("Heart Disease (0 = No, 1 = Yes): "))
   
    # Asking about smoking history, and converting the input to a numeric value (0, 1, 2, 3)
    smoking_history = input("Smoking History (never, No Info, current, former): ")
    smoking_dict = {'never': 0, 'No Info': 1, 'current': 2, 'former': 3}
    smoking_history = smoking_dict.get(smoking_history, 0)  # If input is invalid, default to 'never' (0)


    # Asking for BMI (Body Mass Index), and ensuring the input is a valid float
    bmi = float(input("BMI: "))
   
    # Asking for HbA1c level (a measure of blood sugar control) and ensuring the input is a valid float
    hba1c = float(input("HbA1c level: "))
   
    # Asking for blood glucose level, and ensuring the input is a valid float
    glucose_level = float(input("Blood Glucose Level: "))


    # Return all the user inputs as a list so that we can use them for making predictions
    return [gender, age, hypertension, heart_disease, smoking_history, bmi, hba1c, glucose_level]


# Get the user's input data
user_input = get_user_input()  # The user provides their data (like age, gender, smoking history, etc.)


# Now, we pass that data to the prediction function to see if they might have diabetes
predict_diabetes(user_input)  # This will make the prediction and show the result to the user


importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
print(feature_importance_df.sort_values(by='Importance', ascending=False))