import numpy as np
import pickle

pickle_file_path = './vit_all_tokens_avg_cosine_sim_matrix_train.pkl'

# 1. Load the similarity matrix from the pickle file

with open(pickle_file_path, 'rb') as f:
    similarity_matrix = pickle.load(f)
print(f"Successfully loaded similarity matrix from: {pickle_file_path}")
print(f"Shape of loaded matrix: {similarity_matrix.shape}")


# Ensure it's a NumPy array (it should be, based on your generation script)
if not isinstance(similarity_matrix, np.ndarray):
    print("Warning: Loaded object is not a NumPy array. Attempting conversion.")
    similarity_matrix = np.array(similarity_matrix)


# sim_matrix: 25x25 numpy array
# Only use layers 1–24
sim_sub = similarity_matrix[1:, 1:]  # shape becomes 

'''
# Dictionary to store best pairs for each distance
best_pairs = {}

for d in range(1, 7):  # distances from 1 to 6
    pairs = []
    for i in range(12 - d):
        j = i + d
        sim = sim_sub[i, j]
        pairs.append(((i+1, j+1), sim))  # +1 to account for original layer indices

    # Sort by similarity
    pairs.sort(key=lambda x: x[1], reverse=True)
    best_pairs[d] = pairs[0]  # top-1 pair at this distance

# best_pairs now contains most similar layer pairs for each distance
# print("Best pairs for each distance:")
# for d, (pair, sim) in best_pairs.items():
#     print(f"Distance {d}: Layer-{pair[0]} and Layer-{pair[1]}, Similarity: {sim:.2f}")


# Dictionary to store all pairs for each distance
all_pairs_by_distance = {}

for d in range(1, 7):  # distances from 1 to 6
    pairs = []
    for i in range(12 - d):  # max i so that i+d < 12
        j = i + d
        sim = sim_sub[i, j]
        # Store with original layer indices (1-based)
        pairs.append(((i+1, j+1), sim))
    # Sort by similarity (optional)
    pairs.sort(key=lambda x: x[1], reverse=True)
    all_pairs_by_distance[d] = pairs


# print("\nAll pairs for each distance:")
# for d, pairs in all_pairs_by_distance.items():
#     print(f"Distance {d}:")
#     for (layer1, layer2), sim in pairs:
#         print(f"  Layer-{layer1} and Layer-{layer2}, Similarity: {sim:.2f}")
'''
# Dictionary to store max-similarity pairs for each distance
max_pairs_by_distance = {}

for d in range(1, 17):  # distances 1 to 8(19/17)
    pairs = []
    max_sim = -np.inf
    for i in range(24 - d):  # max i so i+d < 12
        j = i + d
        sim = sim_sub[i, j]
        if sim > max_sim:
            pairs = [((i+1, j+1), sim)]  # reset list
            max_sim = sim
        elif sim == max_sim:
            pairs.append(((i+1, j+1), sim))  # add another pair with same max
    max_pairs_by_distance[d] = pairs

# Print max-similarity pairs for each distance
print("\nMax-similarity pairs for each distance:")
for d, pairs in max_pairs_by_distance.items():
    print(f"Distance {d}:")
    for (layer1, layer2), sim in pairs:
        print(f"  Layer-{layer1} and Layer-{layer2}, Similarity: {sim:.2f}")  
