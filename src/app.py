import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os # Import the os module for path manipulation

# --- Dynamic Path Helper Function ---
# Find project root by looking for Datasets folder
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR
while not os.path.exists(os.path.join(PROJECT_ROOT, 'Datasets')) and PROJECT_ROOT != os.path.dirname(PROJECT_ROOT):
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)

def get_path(relative_path):
    """Constructs an absolute path from a path relative to the project root."""
    return os.path.join(PROJECT_ROOT, relative_path)
# --------------------------------------

try:
    df = pd.read_csv(get_path("Datasets/Training.csv"))
    precautions = pd.read_csv(get_path("Datasets/symptom_precaution.csv"))
    medications = pd.read_csv(get_path("Datasets/medications.csv"))
except FileNotFoundError as e:
    st.error(f"Error loading data files. Please ensure your file paths are correct relative to the script's location. Missing file: {e}")
    st.stop() # Stop the app if crucial files are missing

# Title of the app
st.title('🩺 Medical Symptoms Prediction App')
st.warning("⚠️ **Medical Disclaimer:** This app is for educational purposes only. Always consult a healthcare professional for medical advice.")

# Load the SVC model
def load_model():
    """Loads the pickled model using a relative path."""
    model_path = get_path("src/models/svc.pkl")
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error(f"Error loading model. Please ensure the model file is at: {model_path}")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        st.stop()

svc = load_model()

# Symptom to index mapping (from your original code)
# ... (Keep the symptoms_dict as it is)
symptoms_dict = {'itching': 0, 'skin_rash': 1, 'nodal_skin_eruptions': 2, 'continuous_sneezing': 3, 'shivering': 4,
                 'chills': 5, 'joint_pain': 6, 'stomach_pain': 7, 'acidity': 8, 'ulcers_on_tongue': 9, 'muscle_wasting': 10,
                 'vomiting': 11, 'burning_micturition': 12, 'spotting_ urination': 13, 'fatigue': 14, 'weight_gain': 15,
                 'anxiety': 16, 'cold_hands_and_feets': 17, 'mood_swings': 18, 'weight_loss': 19, 'restlessness': 20,
                 'lethargy': 21, 'patches_in_throat': 22, 'irregular_sugar_level': 23, 'cough': 24, 'high_fever': 25,
                 'sunken_eyes': 26, 'breathlessness': 27, 'sweating': 28, 'dehydration': 29, 'indigestion': 30, 'headache': 31,
                 'yellowish_skin': 32, 'dark_urine': 33, 'nausea': 34, 'loss_of_appetite': 35, 'pain_behind_the_eyes': 36,
                 'back_pain': 37, 'constipation': 38, 'abdominal_pain': 39, 'diarrhoea': 40, 'mild_fever': 41, 'yellow_urine': 42,
                 'yellowing_of_eyes': 43, 'acute_liver_failure': 44, 'fluid_overload': 45, 'swelling_of_stomach': 46,
                 'swelled_lymph_nodes': 47, 'malaise': 48, 'blurred_and_distorted_vision': 49, 'phlegm': 50, 'throat_irritation': 51,
                 'redness_of_eyes': 52, 'sinus_pressure': 53, 'runny_nose': 54, 'congestion': 55, 'chest_pain': 56, 'weakness_in_limbs': 57,
                 'fast_heart_rate': 58, 'pain_during_bowel_movements': 59, 'pain_in_anal_region': 60, 'bloody_stool': 61,
                 'irritation_in_anus': 62, 'neck_pain': 63, 'dizziness': 64, 'cramps': 65, 'bruising': 66, 'obesity': 67,
                 'swollen_legs': 68, 'swollen_blood_vessels': 69, 'puffy_face_and_eyes': 70, 'enlarged_thyroid': 71, 'brittle_nails': 72,
                 'swollen_extremeties': 73, 'excessive_hunger': 74, 'extra_marital_contacts': 75, 'drying_and_tingling_lips': 76,
                 'slurred_speech': 77, 'knee_pain': 78, 'hip_joint_pain': 79, 'muscle_weakness': 80, 'stiff_neck': 81,
                 'swelling_joints': 82, 'movement_stiffness': 83, 'spinning_movements': 84, 'loss_of_balance': 85, 'unsteadiness': 86,
                 'weakness_of_one_body_side': 87, 'loss_of_smell': 88, 'bladder_discomfort': 89, 'foul_smell_of urine': 90,
                 'continuous_feel_of_urine': 91, 'passage_of_gases': 92, 'internal_itching': 93, 'toxic_look_(typhos)': 94,
                 'depression': 95, 'irritability': 96, 'muscle_pain': 97, 'altered_sensorium': 98, 'red_spots_over_body': 99,
                 'belly_pain': 100, 'abnormal_menstruation': 101, 'dischromic _patches': 102, 'watering_from_eyes': 103,
                 'increased_appetite': 104, 'polyuria': 105, 'family_history': 106, 'mucoid_sputum': 107, 'rusty_sputum': 108,
                 'lack_of_concentration': 109, 'visual_disturbances': 110, 'receiving_blood_transfusion': 111, 'receiving_unsterile_injections': 112,
                 'coma': 113, 'stomach_bleeding': 114, 'distention_of_abdomen': 115, 'history_of_alcohol_consumption': 116,
                 'fluid_overload.1': 117, 'blood_in_sputum': 118, 'prominent_veins_on_calf': 119, 'palpitations': 120, 'painful_walking': 121,
                 'pus_filled_pimples': 122, 'blackheads': 123, 'scurring': 124, 'skin_peeling': 125, 'silver_like_dusting': 126,
                 'small_dents_in_nails': 127, 'inflammatory_nails': 128, 'blister': 129, 'red_sore_around_nose': 130, 'yellow_crust_ooze': 131}

# Disease mapping
# ... (Keep the diseases_list as it is)
diseases_list = {15: 'Fungal infection', 4: 'Allergy', 16: 'GERD', 9: 'Chronic cholestasis', 14: 'Drug Reaction',
                 33: 'Peptic ulcer disease', 1: 'AIDS', 12: 'Diabetes', 17: 'Gastroenteritis', 6: 'Bronchial Asthma',
                 23: 'Hypertension', 30: 'Migraine', 7: 'Cervical spondylosis', 32: 'Paralysis (brain hemorrhage)',
                 28: 'Jaundice', 29: 'Malaria', 8: 'Chicken pox', 11: 'Dengue', 37: 'Typhoid', 40: 'Hepatitis A',
                 19: 'Hepatitis B', 20: 'Hepatitis C', 21: 'Hepatitis D', 22: 'Hepatitis E', 3: 'Alcoholic hepatitis',
                 36: 'Tuberculosis', 10: 'Common Cold', 34: 'Pneumonia', 13: 'Dimorphic hemorrhoids (piles)',
                 18: 'Heart attack', 39: 'Varicose veins', 26: 'Hypothyroidism', 24: 'Hyperthyroidism',
                 25: 'Hypoglycemia', 31: 'Osteoarthritis', 5: 'Arthritis', 0: '(vertigo) Paroymsal Positional Vertigo',
                 2: 'Acne', 38: 'Urinary tract infection', 35: 'Psoriasis', 27: 'Impetigo'}

# Prediction function
def get_pred(patient_symptoms):
    """Generates the input vector and predicts the disease."""
    input_vector = np.zeros(len(symptoms_dict))
    for item in patient_symptoms:
        if item in symptoms_dict:
            input_vector[symptoms_dict[item]] = 1
    # svc.predict returns an array of size 1, so [0] gets the disease index
    disease_index = svc.predict([input_vector])[0]
    return diseases_list.get(disease_index, "Unknown Disease")

# --- Streamlit UI and Logic ---

# For selecting multiple symptoms
st.subheader("Select symptoms for prediction")
symptoms = list(symptoms_dict.keys())
selected_symptoms = st.multiselect('Choose up to 5 symptoms (for better results)', symptoms, default=[], max_selections=5)

def helper(dis):
    """Fetches precautions and medications for the predicted disease."""
    # Fetch precautions
    pre = precautions[precautions['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
    pre = [col for col in pre.values.flatten() if pd.notna(col)]  # Remove NaN values

    # Fetch medications
    med = medications[medications['Disease'] == dis]['Medication']

    # Handle the medication list formatting, assuming medications might be space-separated in the file
    med_list = []
    for med_item in med.values:
        if pd.notna(med_item):
            # Split by comma or space to handle lists within a single cell, then strip/clean
            parts = [item.strip().strip("'") for item in med_item.replace(',', ' ').split() if item.strip()]
            med_list.extend(parts)
            
    # Remove duplicates and ensure list is clean
    med_list = sorted(list(set(med_list)))

    return pre, med_list

# After predicting the disease
if st.button('Predict Disease and Recommendations ➡️'):
    if selected_symptoms:
        # Get predicted disease
        predicted_disease = get_pred(selected_symptoms)
        
        st.success(f"### Predicted Condition: **{predicted_disease}**")

        # Get precautions and medications dynamically based on the disease
        pre, med = helper(predicted_disease)
        
        # Display results
        # ---
        st.subheader("⚠️ Precautions:")
        if pre:
            for i, precaution in enumerate(pre, 1):
                st.info(f"**{i}.** {precaution}")
        else:
            st.warning("No specific precautions found in the dataset.")

        # ---
        st.subheader("💊 Suggested Medications:")
        if med:
            st.markdown("**:red[NOTE:] This is a suggestion. Always consult a licensed medical professional before taking any medication.**")
            for i, medication in enumerate(med, 1):
                st.code(f"{i}. {medication}", language='') # Use st.code for a cleaner look
        else:
            st.warning("No suggested medications found in the dataset.")
        
    else:
        st.warning("Please select at least one symptom for prediction.")