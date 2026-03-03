
import numpy as np

def generate_health_data(num_patients=100):
    
    np.random.seed(42)

    patient_id = np.arange(1, num_patients + 1)

    blood_pressure = np.random.randint(90, 180, num_patients)
    sugar_level = np.random.randint(70, 200, num_patients)
    heart_rate = np.random.randint(60, 120, num_patients)

    data = np.column_stack((patient_id,blood_pressure,sugar_level, heart_rate))

    return data