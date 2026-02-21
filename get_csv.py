import csv

headers = [
    "wall_N",
    "wall_E",
    "wall_S",
    "wall_W",
    "food_N",
    "food_E",
    "food_S",
    "food_W",
    "ghost1_NW",
    "ghost1_N",
    "ghost1_NE",
    "ghost1_W",
    "ghost1_E",
    "ghost1_SW",
    "ghost1_S",
    "ghost1_SE",
    "ghost2_NW",
    "ghost2_N",
    "ghost2_NE",
    "ghost2_W",
    "ghost2_E",
    "ghost2_SW",
    "ghost2_S",
    "ghost2_SE",
    "ghost_in_front",
    "action",
]

with (
    open("good-moves.txt", "r") as infile,
    open("good-moves.csv", "w", newline="") as outfile,
):
    writer = csv.writer(outfile)
    writer.writerow(headers)
    for line in infile:
        digits = [int(c) for c in line if c in "0123456789"]
        if len(digits) == 26:
            writer.writerow(digits)
