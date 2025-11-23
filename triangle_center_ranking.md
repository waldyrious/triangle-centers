# The Most Central Triangle Center?

A recent post by John D. Cook reminded me of an intriguing idea from Douglas Hofstadter's work: what if we could determine the "most central" of all triangle centers? The idea is to rank them recursively, much like Google's PageRank algorithm ranks web pages.

The concept is elegant. A triangle center gains importance by being connected to other important centers. In this context, "connections" are the lines that pass through multiple centers. A center that lies on many lines, especially lines that also contain other highly-ranked centers, would itself be highly ranked.

This suggests an iterative process. We can start by assigning each center an equal rank, and then, in each step, update the rank of every center based on the ranks of the centers it is collinear with. After several iterations, these ranks should converge, giving us a final, stable ranking.

## A Simplified Model

To explore this, I created a small proof-of-concept in Python. Instead of parsing the entire Encyclopedia of Triangle Centers (a surprisingly difficult task), I started with a handful of the most well-known centers and the lines that connect them.

The model includes the following centers:

*   X(1): Incenter
*   X(2): Centroid
*   X(3): Circumcenter
*   X(4): Orthocenter
*   X(5): Nine-Point Center
*   X(6): Symmedian Point
*   X(7): Gergonne Point
*   X(8): Nagel Point
*   X(9): Mittenpunkt
*   X(10): Spieker Center

And the following well-known collinearities (lines):

*   Euler Line: {X(2), X(3), X(4), X(5)}
*   A line connecting the Incenter, Centroid, and Spieker Center: {X(1), X(2), X(10)}
*   A line connecting the Circumcenter and Symmedian Point: {X(3), X(6)}
*   A line connecting the Incenter, Gergonne Point, and Mittenpunkt: {X(1), X(7), X(9)}

## The Code

The Python script models this system as a graph and uses an iterative algorithm similar to PageRank to find the final rankings.

```python
import numpy as np

# Based on Douglas Hofstadter's idea to rank triangle centers like PageRank.
# A center's importance is derived from the importance of other centers it is collinear with.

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
}

# Define lines as sets of collinear triangle center IDs.
LINES = [
    {2, 3, 4, 5},  # Euler Line
    {1, 2, 10},    # Incenter-Centroid-Spieker line
    {3, 6},        # Circumcenter-Symmedian point line
    {1, 7, 9},     # Gergonne-Mittenpunkt line
]

# --- 2. Adjacency Matrix Construction ---

def build_adjacency_matrix(centers, lines):
    """
    Builds a matrix where M[i, j] = 1 if center i and j are on the same line.
    """
    num_centers = len(centers)
    id_to_idx = {center_id: i for i, center_id in enumerate(centers.keys())}
    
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

if __name__ == "__main__":
    print("Building adjacency matrix for triangle centers...")
    adjacency_matrix, center_id_to_idx = build_adjacency_matrix(CENTERS, LINES)

    print("Calculating ranks...")
    final_ranks = rank_centers(adjacency_matrix)
    
    idx_to_id = {i: center_id for center_id, i in center_id_to_idx.items()}
    
    results = []
    for i, rank in enumerate(final_ranks):
        center_id = idx_to_id[i]
        center_name = CENTERS[center_id]
        results.append((f"X({center_id}) {center_name}", rank))
        
    results.sort(key=lambda x: x[1], reverse=True)
    
    print("\n--- Triangle Center Ranks ---")
    for i, (name, rank) in enumerate(results):
        print(f"{i+1}. {name:<25} | Rank: {rank:.4f}")
```

## The Results

After running the script, we get the following ranking:

1.  X(2) Centroid             | Rank: 0.0443
2.  X(1) Incenter             | Rank: 0.0382
3.  X(3) Circumcenter         | Rank: 0.0374
4.  X(4) Orthocenter          | Rank: 0.0274
5.  X(5) Nine-Point Center    | Rank: 0.0274
6.  X(7) Gergonne Point       | Rank: 0.0212
7.  X(9) Mittenpunkt          | Rank: 0.0212
8.  X(10) Spieker Center      | Rank: 0.0197
9.  X(6) Symmedian Point      | Rank: 0.0119
10. X(8) Nagel Point          | Rank: 0.0038

It's fascinating to see the Centroid (X(2)) emerge at the top. This is likely because, in our simple model, it lies on the Euler line—the most densely connected line in our dataset—and also on the line connecting it to the Incenter and Spieker center. The Incenter (X(1)) and Circumcenter (X(3)) also rank highly due to their connections.

This was a fun exploration. While this simple model is far from definitive, it's a nice illustration of how a PageRank-like algorithm can be applied to a different kind of network, yielding interesting and thought-provoking results. A more complete model, with all 50,000+ centers and their collinearities, would be a much more involved project, but it might just give us an answer to which center is the most "central" of all.
