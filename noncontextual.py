# Random noncontextual Pauli Hamiltonians (Kirby & Love, PRL 2019 / PRA 2020).
# A noncontextual set = products of commuting generators G, plus those products
# times one of N pairwise-anticommuting operators A_i (one A_i per clique).
import random
from itertools import combinations

# single-qubit products: (a, b) -> (power of i, result)
MUL = {}
for a in "IXYZ":
    MUL["I", a] = MUL[a, "I"] = (0, a)
    MUL[a, a] = (0, "I")
for a, b, c in ("XYZ", "YZX", "ZXY"):
    MUL[a, b], MUL[b, a] = (1, c), (3, c)


def multiply(p, q):
    """p * q = i**k * r, returns (k, r)."""
    k, r = 0, ""
    for a, b in zip(p, q):
        dk, c = MUL[a, b]
        k, r = k + dk, r + c
    return k % 4, r


def commutes(p, q):
    return sum(a != "I" and b != "I" and a != b for a, b in zip(p, q)) % 2 == 0


def is_noncontextual(paulis):
    """Kirby-Love test: drop terms commuting with all; commuting must be transitive on the rest."""
    t = [p for p in paulis if not all(commutes(p, q) for q in paulis)]
    return all(not (commutes(a, b) and commutes(b, c)) or commutes(a, c)
               for a in t for b in t for c in t if a != c)


def generate(n_qubits, n_cliques=3, n_generators=None, n_terms=None, seed=None):
    """Return a list of (coefficient, pauli_string) forming a noncontextual Hamiltonian."""
    rng = random.Random(seed)
    m = max(1, (n_cliques) // 2)  # qubits used by the anticommuting set
    assert 1 <= n_cliques <= 2 * m + 1 and m <= n_qubits, "too many cliques for n_qubits"
    if n_generators is None:
        n_generators = n_qubits - m
    assert n_generators <= n_qubits - m, "too many generators"
    pad = lambda s: s + "I" * (n_qubits - len(s))

    # Anticommuting set (Majorana-like): Z..ZX, Z..ZY on qubits 0..m-1, then Z..Z
    A = [pad("Z" * j + x) for j in range(m) for x in "XY"] + [pad("Z" * m)]
    A = A[:n_cliques]
    # Commuting generators: single Z on each remaining qubit
    G = [pad("I" * (m + j) + "Z") for j in range(n_generators)]

    # Hide the structure with a random Clifford circuit (keeps all commutation relations)
    ops = [list(p) for p in G + A]
    for _ in range(4 * n_qubits ** 2):
        gate = rng.choice("HS" + ("C" if n_qubits > 1 else ""))
        q, t = rng.sample(range(n_qubits), 2) if n_qubits > 1 else (0, 0)
        for p in ops:
            if gate == "H":    # X <-> Z
                p[q] = {"X": "Z", "Z": "X"}.get(p[q], p[q])
            elif gate == "S":  # X <-> Y (signs dropped)
                p[q] = {"X": "Y", "Y": "X"}.get(p[q], p[q])
            else:              # CNOT q -> t, in (x, z) bits
                xc, zc = p[q] in "XY", p[q] in "ZY"
                xt, zt = p[t] in "XY", p[t] in "ZY"
                xt, zc = xt ^ xc, zc ^ zt
                p[q], p[t] = "IXZY"[xc + 2 * zc], "IXZY"[xt + 2 * zt]
    ops = ["".join(p) for p in ops]
    G, A = ops[:n_generators], ops[n_generators:]

    # All possible terms: (generator subset, clique index or None), minus the identity
    choices = [(mask, i) for mask in range(2 ** len(G)) for i in [None] + list(range(len(A)))][1:]
    if n_terms is None:
        n_terms = min(len(choices), 10 * n_qubits)

    terms = []
    for mask, i in rng.sample(choices, n_terms):
        k, p = 0, "I" * n_qubits
        for f in [g for j, g in enumerate(G) if mask >> j & 1] + ([A[i]] if i is not None else []):
            dk, p = multiply(p, f)
            k += dk
        sign = 1 if k % 4 == 0 else -1  # commuting factors -> product is +-P
        terms.append((sign * rng.uniform(-1, 1), p))
    return terms


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    H = generate(n, seed=0)
    for c, p in H:
        print(f"{c:+.4f} {p}")
    print("noncontextual:", is_noncontextual([p for _, p in H]))
