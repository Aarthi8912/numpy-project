
import numpy as np
from data import generate_health_data
from utils import find_min, find_max, normalize, find_mean, find_std

def main():

    health_data = generate_health_data(100)
    print(health_data[:5])

    print("\nDataset Shape:", health_data.shape)

    ids = health_data[:, 0]
    values = health_data[:, 1:]

    print("\nColumn-wise Minimum:", find_min(values, axis=0))
    print("Column-wise Maximum:", find_max(values, axis=0))
    print("Column-wise Mean:", find_mean(values, axis=0))


    print("\nRow-wise Minimum (First 5):", find_min(values, axis=1)[:5])
    print("Row-wise Maximum (First 5):", find_max(values, axis=1)[:5])


    normalized_col = normalize(values, axis=0)
    print("\nColumn-wise Normalized Data (First 5 Rows):\n", normalized_col[:5])

    normalized_row = normalize(values, axis=1)
    print("\nRow-wise Normalized Data (First 5 Rows):\n", normalized_row[:5])


    print("\nOverall Mean:", np.mean(values))
    print("Standard Deviation:", find_std(values))


    total_scores = np.sum(values, axis=1)
    max_index = np.argmax(total_scores)

    print("\nPatient with Highest Total Score:")
    print("Patient ID:", ids[max_index])
    print("Total Score:", total_scores[max_index])


if __name__ == "__main__":
    main()