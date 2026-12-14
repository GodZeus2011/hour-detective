def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)

def f1(actual, predicted):  # one list of [start, end] pairs per timelapse, same order
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0

actual = [[[10.0, 20.0]]]

predicted = [[[15.0, 25.0]]]

if __name__ == "__main__":
    print(f1(actual, predicted))
    print(f1([[], []], [[], []]))