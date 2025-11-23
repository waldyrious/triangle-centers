import numpy as np
import sys

# --- 1. Data Definition ---

CENTERS = {
    1: "Incenter",
    2: "Centroid",
    3: "Circumcenter",
    4: "Orthocenter",
    5: "Nine-Point Center",
    6: "Symmedian Point",
    7: "Gergonne Point",
    8: "Nagel Point",
    9: "Mittenpunkt",
    10: "Spieker Center",
    11: "Feuerbach Point",
    12: "Feuerbach's Perspector",
    13: "Fermat Point",
    14: "2nd Fermat Point",
    15: "1st Isodynamic Point",
    16: "2nd Isodynamic Point",
    17: "1st Napoleon Point",
    18: "2nd Napoleon Point",
    19: "Clawson Point",
    20: "de Longchamps Point",
}

# Known collinearities
ALL_LINES = [
    {2, 3, 4, 5, 20},  # Euler Line
    {1, 2, 10},
    {1, 5, 11},
    {1, 7, 9},
    {2, 8, 10},
    {3, 6, 15, 16}, # Brocard Axis
    {3, 13, 14},
    {4, 8},
]

# --- 2. Adjacency Matrix Construction ---

def build_adjacency_matrix(centers, lines):
    """
    Builds a matrix where M[i, j] = 1 if center i and j are on the same line.
    """
    center_ids = sorted(list(centers.keys()))
    num_centers = len(center_ids)
    id_to_idx = {center_id: i for i, center_id in enumerate(center_ids)}
    
    adj_matrix = np.zeros((num_centers, num_centers))

    for line in lines:
        line_ids = list(line)
        for i in range(len(line_ids)):
            for j in range(i + 1, len(line_ids)):
                idx1 = id_to_idx.get(line_ids[i])
                idx2 = id_to_idx.get(line_ids[j])
                if idx1 is not None and idx2 is not None:
                    adj_matrix[idx1, idx2] = 1
                    adj_matrix[idx2, idx1] = 1
    return adj_matrix, id_to_idx

# --- 3. PageRank-like Calculation ---

def rank_centers(adj_matrix, damping_factor=0.85, max_iterations=100, tol=1.0e-6):
    """
    Ranks centers based on their collinearity using a PageRank-like algorithm.
    """
    num_centers = adj_matrix.shape[0]
    if num_centers == 0:
        return np.array([])
        
    ranks = np.ones(num_centers) / num_centers
    
    transition_matrix = (1 - damping_factor) / num_centers * np.ones((num_centers, num_centers))
    
    row_sums = adj_matrix.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        link_matrix = np.nan_to_num(adj_matrix / row_sums)
        
    transition_matrix += damping_factor * link_matrix

    for _ in range(max_iterations):
        prev_ranks = ranks.copy()
        ranks = transition_matrix.T @ ranks
        if np.linalg.norm(ranks - prev_ranks, ord=2) < tol:
            break
            
    return ranks

# --- 4. Main Execution ---

def run_ranking(max_center):
    """
    Runs the ranking for all centers up to max_center.
    """
    filtered_centers = {k: v for k, v in CENTERS.items() if k <= max_center}
    
    filtered_lines = []
    for line in ALL_LINES:
        if all(center in filtered_centers for center in line):
            filtered_lines.append(line)

    print(f"\n--- Ranking for Centers up to X({max_center}) ---")
    print(f"Including {len(filtered_centers)} centers and {len(filtered_lines)} lines.")
    
    adjacency_matrix, center_id_to_idx = build_adjacency_matrix(filtered_centers, filtered_lines)
    
    final_ranks = rank_centers(adjacency_matrix)
    
    idx_to_id = {i: center_id for center_id, i in center_id_to_idx.items()}
    
    results = []
    for i, rank in enumerate(final_ranks):
        center_id = idx_to_id[i]
        center_name = filtered_centers[center_id]
        results.append((f"X({center_id}) {center_name}", rank))
        
    results.sort(key=lambda x: x[1], reverse=True)
    
    print("\n--- Center Rankings ---")
    for i, (name, rank) in enumerate(results):
        print(f"{i+1}. {name:<25} | Rank: {rank:.4f}")
        
    return {name.split(' |')[0]: rank for name, rank in results}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            max_center_arg = int(sys.argv[1])
            run_ranking(max_center_arg)
        except ValueError:
            print("Please provide a valid integer for max_center.")
    else:
        # Default run
        run_ranking(20)
