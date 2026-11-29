# numpy124_argsort: MIT License, Copyright (c) 2026 msms-models contributors (full text in LICENSES/msms-models.txt).
# Source: https://github.com/harrylaucngd/msms-models/blob/5f41fe9a47e64fd7eef3d7e7a3d755602320a462/src/msms_models/models/retrieval/fingerprint.py
def numpy124_argsort(values):
    """``np.argsort(values)`` as NumPy 1.24's introsort computes it, on any NumPy version.

    Median-of-three partitioning, insertion sort below 16 elements, heapsort past the depth
    limit. NaN sorts last.
    """
    v = values

    def lt(a, b):
        return a < b or (b != b and a == a)

    def heapsort(order, start, n):
        a = [None, *order[start:start + n]]  # 1-based, as in NumPy
        for low in range(n >> 1, 0, -1):
            tmp, i, j = a[low], low, low << 1
            while j <= n:
                if j < n and lt(v[a[j]], v[a[j + 1]]):
                    j += 1
                if not lt(v[tmp], v[a[j]]):
                    break
                a[i], i, j = a[j], j, j + j
            a[i] = tmp
        while n > 1:
            tmp, a[n] = a[n], a[1]
            n -= 1
            i, j = 1, 2
            while j <= n:
                if j < n and lt(v[a[j]], v[a[j + 1]]):
                    j += 1
                if not lt(v[tmp], v[a[j]]):
                    break
                a[i], i, j = a[j], j, j + j
            a[i] = tmp
        order[start:start + len(a) - 1] = a[1:]

    order = list(range(len(v)))
    if len(order) < 2:
        return order
    left, right, stack = 0, len(order) - 1, []
    depth = 2 * (len(order).bit_length() - 1)
    while True:
        if depth < 0:
            heapsort(order, left, right - left + 1)
        else:
            while right - left > 15:
                mid = left + ((right - left) >> 1)
                if lt(v[order[mid]], v[order[left]]):
                    order[mid], order[left] = order[left], order[mid]
                if lt(v[order[right]], v[order[mid]]):
                    order[right], order[mid] = order[mid], order[right]
                if lt(v[order[mid]], v[order[left]]):
                    order[mid], order[left] = order[left], order[mid]
                pivot, i, j = v[order[mid]], left, right - 1
                order[mid], order[j] = order[j], order[mid]
                while True:
                    i += 1
                    while lt(v[order[i]], pivot):
                        i += 1
                    j -= 1
                    while lt(pivot, v[order[j]]):
                        j -= 1
                    if i >= j:
                        break
                    order[i], order[j] = order[j], order[i]
                order[i], order[right - 1] = order[right - 1], order[i]
                depth -= 1
                if i - left < right - i:  # continue with the smaller side
                    stack.append((i + 1, right, depth))
                    right = i - 1
                else:
                    stack.append((left, i - 1, depth))
                    left = i + 1
            for i in range(left + 1, right + 1):
                item, j = order[i], i
                while j > left and lt(v[item], v[order[j - 1]]):
                    order[j] = order[j - 1]
                    j -= 1
                order[j] = item
        if not stack:
            return order
        left, right, depth = stack.pop()

