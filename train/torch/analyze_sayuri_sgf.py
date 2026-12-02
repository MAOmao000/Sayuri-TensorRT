import argparse
import re
from collections import Counter, defaultdict

def norm_pos(coord, n=9):
    if not coord or len(coord) != 2: return "pass"
    x, y = ord(coord[0]) - 97, ord(coord[1]) - 97
    if not (0 <= x < n and 0 <= y < n): return coord
    syms = [(x, y), (n-1-x, y), (x, n-1-y), (n-1-x, n-1-y),
            (y, x), (n-1-y, x), (y, n-1-x), (n-1-y, n-1-x)]
    mx, my = min(syms)
    return f"{'ABCDEFGHJ'[mx]}{n-my}"

def analyze():
    # Initialize the argument parser
    parser = argparse.ArgumentParser(description="Sample script to process a specified file.")
    
    # Define the required positional argument for the filename
    parser.add_argument("filename", help="Path to the target file to process")
    
    # Parse the command-line arguments
    args = parser.parse_args()
    
    print(f"Processing file: {args.filename}")
    try:
        with open(args.filename, encoding="utf-8", errors="ignore") as f:
            games = re.findall(r"\(;GM\[1\].*?\)(?=\(|$)", f.read(), re.S)
        print(f"Total Games: {len(games)} games\n")
    except FileNotFoundError:
        print(f"Error: File '{args.filename}' not found.")
        return

    stats = defaultdict(lambda: Counter())
    openings = Counter()

    for g in games:
        sz = int(m.group(1)) if (m := re.search(r"SZ\[(\d+)\]", g)) else 9
        km = m.group(1) if (m := re.search(r"KM\[([^\]]+)\]", g)) else "?"
        ha = int(m.group(1)) if (m := re.search(r"HA\[(\d+)\]", g)) else 0
        re_str = m.group(1) if (m := re.search(r"RE\[([^\]]+)\]", g)) else ""
        key = f"{sz}x{sz} (KM:{km}, HA:{ha})"

        moves = re.findall(r";([BW])\[([a-i]{0,2})\](?:C\[([^\]]*)\])?", g)
        if not moves: continue

        s = stats[key]
        s["total"] += 1
        s["moves"] += len(moves)

        b_min_wr, w_min_wr = 1.0, 1.0
        for color, _, cmt in moves:
            parts = cmt.split(",")
            if len(parts) >= 3:
                try:
                    wr = float(parts[2])
                    if color == "B": b_min_wr = min(b_min_wr, wr)
                    else: w_min_wr = min(w_min_wr, wr)
                except ValueError: pass

        if re_str.startswith("B+"):
            s["b_win"] += 1
            if b_min_wr <= 0.20: s["b_rev"] += 1
        elif re_str.startswith("W+"):
            s["w_win"] += 1
            if w_min_wr <= 0.20: s["w_rev"] += 1
        else:
            s["draw"] += 1

        if sz == 9 and ha == 0 and len(moves) >= 2:
            m1 = norm_pos(moves[0][1], 9)
            m2 = norm_pos(moves[1][1], 9)
            openings[f"{m1} -> {m2}"] += 1

    for k, s in sorted(stats.items()):
        t = s["total"]
        print(f"=== {k} : {t} games ===")
        print(f"  Black Win Rate: {s['b_win']/t*100:.1f}% (Come-from-behind wins: {s['b_rev']} games)")
        print(f"  White Win Rate: {s['w_win']/t*100:.1f}% (Come-from-behind wins: {s['w_rev']} games)")
        print(f"  Jigo (Draw) Rate: {s['draw']/t*100:.1f}% / Average Game Length: {s['moves']/t:.1f} moves\n")

    print("=== 9x9 Even Game First -> Second Move Ranking (Symmetry-Normalized) ===")
    for pat, cnt in openings.most_common(10):
        print(f"  {pat:<12} : {cnt} games")

if __name__ == "__main__":
    analyze()

