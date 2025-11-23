import re

def parse_etc_file(filepath):
    """
    Parses the etc.txt file to extract center information and collinearities.
    """
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    centers = {}
    lines = set()

    # Split the content by the separator
    blocks = content.split('------------------------------------------------------------------------')

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Extract center ID and name
        center_match = re.search(r'^\s*X\((\d+)\)\s*=\s*([^\n]+)', block, re.MULTILINE)
        if not center_match:
            continue

        center_id = int(center_match.group(1))
        name = center_match.group(2).strip()
        centers[center_id] = name

        # Extract lines
        lines_match = re.search(r'X\(\d+\) lies on these lines:\s*(\{.+?\})', block, re.DOTALL)
        if lines_match:
            line_data = lines_match.group(1)
            # Find all pairs {p1, p2}
            raw_pairs = re.findall(r'\{(\d+),\s*(\d+)\}', line_data)
            for p1_str, p2_str in raw_pairs:
                p1 = int(p1_str)
                p2 = int(p2_str)
                line = frozenset((center_id, p1, p2))
                lines.add(line)

    return centers, [set(l) for l in lines]

def get_in_triangle_centers():
    """
    Returns a list of centers known to always be inside the triangle.
    This list is based on the user's suggestion and general knowledge.
    """
    # From user and general knowledge
    return [
        1, 2, 7, 8, 9, 10, 11, 12, 37, 38, 42, 43, 45, 55, 56, 57, 58, 65, 81, 85, 86
    ]

if __name__ == '__main__':
    # Example usage:
    all_centers, all_lines = parse_etc_file('etc.txt')
    in_triangle_ids = get_in_triangle_centers()

    in_triangle_centers = {k: v for k, v in all_centers.items() if k in in_triangle_ids}

    in_triangle_lines = []
    for line in all_lines:
        if all(center_id in in_triangle_centers for center_id in line):
            in_triangle_lines.append(line)

    print(f"Found {len(in_triangle_centers)} in-triangle centers (up to X(100)).")
    print(f"Found {len(in_triangle_lines)} lines connecting only these centers.")

    print("\nIn-triangle centers:")
    for i in sorted(in_triangle_centers.keys()):
        print(f"  X({i}): {in_triangle_centers[i]}")

    print("\nExample lines:")
    for line in in_triangle_lines[:5]:
        print(f"  {line}")
