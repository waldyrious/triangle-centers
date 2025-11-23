from etc_parser import parse_etc_file, get_in_triangle_centers
import numpy as np

# --- 1. Data Loading and Filtering ---

def get_in_triangle_data():
    """
    Loads all centers and lines, then filters for those known to be
    inside the triangle.
    """
    all_centers, all_lines = parse_etc_file('etc.txt')
    in_triangle_ids = get_in_triangle_centers()

    in_triangle_centers = {k: v for k, v in all_centers.items() if k in in_triangle_ids}

    in_triangle_lines = []
    for line in all_lines:
        if all(center_id in in_triangle_centers for center_id in line):
            in_triangle_lines.append(line)

    return in_triangle_centers, in_triangle_lines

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

def rank_centers(adj_matrix, max_iterations=1000, tol=1.0e-6):
    """
    Ranks centers based on their collinearity using a simple iterative method.
    """
    num_centers = adj_matrix.shape[0]
    if num_centers == 0:
        return np.array([])

    ranks = np.ones(num_centers) / num_centers

    for _ in range(max_iterations):
        prev_ranks = ranks.copy()
        ranks = adj_matrix @ prev_ranks
        # Normalize the ranks
        rank_sum = ranks.sum()
        if rank_sum == 0:
            return ranks # Avoid division by zero if all ranks are zero
        ranks /= rank_sum

        # Check for convergence
        if np.linalg.norm(ranks - prev_ranks, ord=2) < tol:
            break

    return ranks

# --- 4. Main Execution ---

if __name__ == "__main__":

    centers, lines = get_in_triangle_data()

    print(f"Analyzing {len(centers)} in-triangle centers with {len(lines)} lines.")

    adjacency_matrix, center_id_to_idx = build_adjacency_matrix(centers, lines)

    final_ranks = rank_centers(adjacency_matrix)

    idx_to_id = {i: center_id for center_id, i in center_id_to_idx.items()}

    results = []
    for i, rank in enumerate(final_ranks):
        center_id = idx_to_id[i]
        center_name = centers[center_id]
        results.append((f"X({center_id}) {center_name}", rank))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\n--- In-Triangle Center Rankings ---")
    for i, (name, rank) in enumerate(results):
        print(f"{i+1}. {name:<45} | Rank: {rank:.4f}")
