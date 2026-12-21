#include "workloads.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace beladynet {
namespace {

using Params = std::vector<std::pair<std::string, double>>;
template <typename T>
using TA = TracedArray<T>;

constexpr uint32_t kNil = 0xFFFFFFFFu;

// ----------------------------------------------------------------------------------------
// Reusable kernels. Each takes the PC ids of its load/store sites as arguments so that the
// mixed workload can run the same loops with its own (distinct) PCs.
// ----------------------------------------------------------------------------------------

struct MatmulSites {
    uint32_t load_a, load_b, store_c;
};

MatmulSites matmul_sites(Tracer& tr, const std::string& prefix) {
    return {tr.site(prefix + "load A[i][k]"), tr.site(prefix + "load B[k][j]"),
            tr.site(prefix + "store C[i][j]")};
}

// C[MxN] = A[MxK] * B[KxN], textbook i-j-k order: B is walked column-wise for every row i.
void matmul_naive_kernel(Tracer& tr, const TA<double>& A, const TA<double>& B, TA<double>& C,
                         size_t M, size_t K, size_t N, const MatmulSites& s) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += A.load(s.load_a, i * K + k) * B.load(s.load_b, k * N + j);
                tr.alu(3);  // fma + loop increment + compare/branch
            }
            C.store(s.store_c, i * N + j, sum);
            tr.alu(2);
        }
    }
}

struct StreamSites {
    uint32_t load_b, load_c, store_a;
};

StreamSites stream_sites(Tracer& tr, const std::string& prefix) {
    return {tr.site(prefix + "load b[i]"), tr.site(prefix + "load c[i]"),
            tr.site(prefix + "store a[i]")};
}

// STREAM triad: a[i] = b[i] + s * c[i]. No temporal reuse within a pass.
void triad_kernel(Tracer& tr, TA<double>& a, const TA<double>& b, const TA<double>& c,
                  int passes, const StreamSites& s) {
    const double scalar = 3.0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = 0; i < a.size(); ++i) {
            a.store(s.store_a, i, b.load(s.load_b, i) + scalar * c.load(s.load_c, i));
            tr.alu(3);
        }
    }
}

// One node per 64-byte cache line.
struct ListNode {
    uint32_t next;
    uint32_t pad0;
    double value;
    uint8_t pad[48];
};
static_assert(sizeof(ListNode) == 64, "ListNode must be one cache line");

// Links the nodes into one cycle visiting the slots in random order (pointer chasing).
uint32_t build_list(TA<ListNode>& nodes, Rng& rng) {
    std::vector<uint32_t> order(nodes.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
    rng.shuffle(order);
    for (size_t i = 0; i < order.size(); ++i) {
        nodes.raw(order[i]).next = order[(i + 1) % order.size()];
        nodes.raw(order[i]).value = rng.uniform();
    }
    return order[0];
}

struct ListSites {
    uint32_t load_value, load_next;
};

double list_traverse_kernel(Tracer& tr, const TA<ListNode>& nodes, uint32_t head, size_t steps,
                            const ListSites& s) {
    double sum = 0.0;
    uint32_t cur = head;
    for (size_t step = 0; step < steps; ++step) {
        sum += nodes.load_field(s.load_value, cur, offsetof(ListNode, value)).value;
        cur = nodes.load_field(s.load_next, cur, offsetof(ListNode, next)).next;
        tr.alu(2);
    }
    return sum;
}

struct Slot {
    uint64_t key;  // 0 = empty
    uint64_t value;
};

struct HashTable {
    TA<Slot> slots;
    uint32_t log2_slots;
    std::vector<uint64_t> keys;  // inserted keys (setup only)
};

size_t hash_index(uint64_t key, uint32_t log2_slots) {
    return static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> (64 - log2_slots));
}

void hash_insert_all(HashTable& ht, size_t num_keys, Rng& rng) {
    const size_t mask = ht.slots.size() - 1;
    while (ht.keys.size() < num_keys) {
        const uint64_t key = rng.next() | 1ull;
        size_t h = hash_index(key, ht.log2_slots);
        while (ht.slots.raw(h).key != 0 && ht.slots.raw(h).key != key) h = (h + 1) & mask;
        if (ht.slots.raw(h).key == key) continue;
        ht.slots.raw(h) = {key, rng.next()};
        ht.keys.push_back(key);
    }
}

// Zipf-distributed key popularity (a few keys are hot), plus 10% lookups of absent keys.
void fill_zipf_queries(TA<uint64_t>& queries, const std::vector<uint64_t>& keys, double alpha,
                       Rng& rng) {
    std::vector<double> cdf(keys.size());
    double total = 0.0;
    for (size_t r = 0; r < keys.size(); ++r) {
        total += 1.0 / std::pow(static_cast<double>(r + 1), alpha);
        cdf[r] = total;
    }
    std::vector<uint64_t> by_rank = keys;  // popularity rank -> key, spread over the table
    rng.shuffle(by_rank);
    for (size_t q = 0; q < queries.size(); ++q) {
        if (rng.uniform() < 0.1) {
            queries.raw(q) = rng.next() | 1ull;  // almost surely absent
        } else {
            const double u = rng.uniform() * total;
            const size_t r = static_cast<size_t>(std::lower_bound(cdf.begin(), cdf.end(), u) -
                                                 cdf.begin());
            queries.raw(q) = by_rank[std::min(r, by_rank.size() - 1)];
        }
    }
}

struct HashSites {
    uint32_t load_query, load_key, load_value;
};

double hash_lookup_kernel(Tracer& tr, const HashTable& ht, const TA<uint64_t>& queries,
                          size_t begin, size_t end, const HashSites& s) {
    const size_t mask = ht.slots.size() - 1;
    double sum = 0.0;
    for (size_t q = begin; q < end; ++q) {
        const uint64_t key = queries.load(s.load_query, q);
        size_t h = hash_index(key, ht.log2_slots);
        tr.alu(4);
        while (true) {
            const Slot& slot = ht.slots.load_field(s.load_key, h, offsetof(Slot, key));
            tr.alu(2);
            if (slot.key == key) {
                sum += static_cast<double>(
                    ht.slots.load_field(s.load_value, h, offsetof(Slot, value)).value & 0xFF);
                break;
            }
            if (slot.key == 0) break;
            h = (h + 1) & mask;
        }
    }
    return sum;
}

// ----------------------------------------------------------------------------------------
// Workloads
// ----------------------------------------------------------------------------------------

void wl_matmul_naive(Tracer& tr, bool small, Params& p) {
    // Short-and-wide product: B (K x N doubles) is larger than the LLC and is re-walked
    // column by column for every row of A, so LRU sees a cyclic pattern.
    const size_t M = small ? 4 : 16, K = small ? 64 : 384, N = small ? 64 : 256;
    VirtualArena arena;
    Rng rng(101);
    TA<double> A(tr, arena, M * K), B(tr, arena, K * N), C(tr, arena, M * N);
    for (size_t i = 0; i < A.size(); ++i) A.raw(i) = rng.uniform();
    for (size_t i = 0; i < B.size(); ++i) B.raw(i) = rng.uniform();
    const MatmulSites s = matmul_sites(tr, "");
    matmul_naive_kernel(tr, A, B, C, M, K, N, s);
    p = {{"M", M}, {"K", K}, {"N", N}};
}

void wl_matmul_tiled(Tracer& tr, bool small, Params& p) {
    // Same product, blocked over (j, k) so each 32x32 tile of B is reused across all rows.
    const size_t M = small ? 4 : 16, K = small ? 64 : 384, N = small ? 64 : 256, T = 32;
    VirtualArena arena;
    Rng rng(102);
    TA<double> A(tr, arena, M * K), B(tr, arena, K * N), C(tr, arena, M * N);
    for (size_t i = 0; i < A.size(); ++i) A.raw(i) = rng.uniform();
    for (size_t i = 0; i < B.size(); ++i) B.raw(i) = rng.uniform();
    const uint32_t load_a = tr.site("load A[i][k]");
    const uint32_t load_b = tr.site("load B[k][j] (tile)");
    const uint32_t load_c = tr.site("load C[i][j] (partial sum)");
    const uint32_t store_c = tr.site("store C[i][j]");
    for (size_t jj = 0; jj < N; jj += T) {
        for (size_t kk = 0; kk < K; kk += T) {
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = jj; j < std::min(jj + T, N); ++j) {
                    double sum = (kk == 0) ? 0.0 : C.load(load_c, i * N + j);
                    for (size_t k = kk; k < std::min(kk + T, K); ++k) {
                        sum += A.load(load_a, i * K + k) * B.load(load_b, k * N + j);
                        tr.alu(3);
                    }
                    C.store(store_c, i * N + j, sum);
                    tr.alu(3);
                }
            }
        }
    }
    p = {{"M", M}, {"K", K}, {"N", N}, {"tile", T}};
}

void wl_stream(Tracer& tr, bool small, Params& p) {
    // Three arrays (3 x 384 KB) streamed repeatedly: reuse distance >> LLC capacity.
    const size_t N = small ? 2048 : 48 * 1024;
    const int passes = small ? 3 : 10;
    VirtualArena arena;
    Rng rng(103);
    TA<double> a(tr, arena, N), b(tr, arena, N), c(tr, arena, N);
    for (size_t i = 0; i < N; ++i) b.raw(i) = rng.uniform(), c.raw(i) = rng.uniform();
    triad_kernel(tr, a, b, c, passes, stream_sites(tr, ""));
    p = {{"N", N}, {"passes", passes}};
}

void wl_linked_list(Tracer& tr, bool small, Params& p) {
    // A large list (bigger than the LLC) and a small hot list, traversed by the *same* code,
    // so the PC alone cannot tell which lines are worth keeping.
    const size_t big_n = small ? 256 : 8192, small_n = small ? 32 : 1024;
    const int rounds = small ? 4 : 32, small_repeats = 4;
    VirtualArena arena;
    Rng rng(104);
    TA<ListNode> big(tr, arena, big_n), hot(tr, arena, small_n);
    const uint32_t big_head = build_list(big, rng);
    const uint32_t hot_head = build_list(hot, rng);
    const ListSites s{tr.site("load node->value"), tr.site("load node->next")};
    double sum = 0.0;
    for (int r = 0; r < rounds; ++r) {
        sum += list_traverse_kernel(tr, big, big_head, big_n, s);
        for (int k = 0; k < small_repeats; ++k)
            sum += list_traverse_kernel(tr, hot, hot_head, small_n, s);
    }
    (void)sum;
    p = {{"big_nodes", big_n}, {"small_nodes", small_n}, {"rounds", rounds}};
}

void wl_bfs(Tracer& tr, bool small, Params& p) {
    // Breadth-first search on a random graph stored in CSR form. Half of the edges are
    // "local" (neighbour ids within +-256) to mimic community structure.
    const size_t V = small ? 2048 : 48 * 1024;
    Rng rng(105);
    std::vector<uint32_t> off_v(V + 1, 0), edges_v;
    for (size_t v = 0; v < V; ++v) {
        const size_t degree = 4 + rng.below(9);  // 4..12, mean 8
        for (size_t e = 0; e < degree; ++e) {
            const uint64_t u = (rng.uniform() < 0.5) ? (v + V + rng.below(513) - 256) % V
                                                     : rng.below(V);
            edges_v.push_back(static_cast<uint32_t>(u));
        }
        off_v[v + 1] = static_cast<uint32_t>(edges_v.size());
    }
    VirtualArena arena;
    TA<uint32_t> offsets(tr, arena, V + 1), edges(tr, arena, edges_v.size());
    TA<int32_t> dist(tr, arena, V, -1);
    TA<uint32_t> queue(tr, arena, V);
    for (size_t i = 0; i <= V; ++i) offsets.raw(i) = off_v[i];
    for (size_t i = 0; i < edges_v.size(); ++i) edges.raw(i) = edges_v[i];

    const uint32_t s_reset = tr.site("store dist[v] = -1 (reset)");
    const uint32_t s_pop = tr.site("load queue[head]");
    const uint32_t s_off0 = tr.site("load offsets[v]");
    const uint32_t s_off1 = tr.site("load offsets[v+1]");
    const uint32_t s_distv = tr.site("load dist[v]");
    const uint32_t s_edge = tr.site("load edges[e]");
    const uint32_t s_distu = tr.site("load dist[u]");
    const uint32_t s_distw = tr.site("store dist[u]");
    const uint32_t s_push = tr.site("store queue[tail]");

    const uint32_t sources[2] = {0, static_cast<uint32_t>(V / 2)};
    for (uint32_t src : sources) {
        for (size_t v = 0; v < V; ++v) dist.store(s_reset, v, -1), tr.alu(2);
        size_t head = 0, tail = 0;
        queue.store(s_push, tail++, src);
        dist.store(s_distw, src, 0);
        while (head < tail) {
            const uint32_t v = queue.load(s_pop, head++);
            const uint32_t b = offsets.load(s_off0, v), e = offsets.load(s_off1, v + 1);
            const int32_t dv = dist.load(s_distv, v);
            tr.alu(3);
            for (uint32_t i = b; i < e; ++i) {
                const uint32_t u = edges.load(s_edge, i);
                tr.alu(3);
                if (dist.load(s_distu, u) < 0) {
                    dist.store(s_distw, u, dv + 1);
                    queue.store(s_push, tail++, u);
                    tr.alu(2);
                }
            }
        }
    }
    p = {{"vertices", V}, {"edges", static_cast<double>(edges_v.size())}, {"sources", 2}};
}

void wl_hash_lookup(Tracer& tr, bool small, Params& p) {
    // Open-addressing hash table (1 MB) probed with Zipf-distributed keys.
    const uint32_t log2_slots = small ? 10 : 16;
    const size_t num_keys = small ? 600 : 40000, num_queries = small ? 8000 : 500000;
    VirtualArena arena;
    Rng rng(106);
    HashTable ht{TA<Slot>(tr, arena, size_t{1} << log2_slots, Slot{0, 0}), log2_slots, {}};
    hash_insert_all(ht, num_keys, rng);
    TA<uint64_t> queries(tr, arena, num_queries);
    fill_zipf_queries(queries, ht.keys, 0.9, rng);
    const HashSites s{tr.site("load query[q]"), tr.site("load slot.key (probe)"),
                      tr.site("load slot.value")};
    hash_lookup_kernel(tr, ht, queries, 0, num_queries, s);
    p = {{"slots", static_cast<double>(size_t{1} << log2_slots)},
         {"keys", num_keys},
         {"queries", num_queries},
         {"zipf_alpha", 0.9}};
}

void wl_bst(Tracer& tr, bool small, Params& p) {
    // Pointer-based binary search tree; the top levels are hot, the leaves are cold.
    struct Node {
        uint64_t key;
        uint32_t left, right;
        uint64_t value;
        uint64_t pad;
    };
    static_assert(sizeof(Node) == 32, "Node must be 32 bytes");
    const size_t N = small ? 1024 : 40000, Q = small ? 1000 : 60000;
    VirtualArena arena;
    Rng rng(107);
    std::vector<uint64_t> perm(N);
    for (size_t i = 0; i < N; ++i) perm[i] = i;
    rng.shuffle(perm);
    TA<Node> nodes(tr, arena, N);
    for (size_t i = 0; i < N; ++i) {
        nodes.raw(i) = {2 * perm[i] + 1, kNil, kNil, rng.next(), 0};  // odd keys exist
        if (i == 0) continue;
        uint32_t cur = 0;
        while (true) {  // untraced insert (setup)
            Node& c = nodes.raw(cur);
            uint32_t& child = (nodes.raw(i).key < c.key) ? c.left : c.right;
            if (child == kNil) {
                child = static_cast<uint32_t>(i);
                break;
            }
            cur = child;
        }
    }
    TA<uint64_t> queries(tr, arena, Q);
    for (size_t q = 0; q < Q; ++q)  // 90% hits (odd keys), 10% misses (even keys)
        queries.raw(q) = (rng.uniform() < 0.9) ? 2 * rng.below(N) + 1 : 2 * rng.below(N);

    const uint32_t s_q = tr.site("load query[q]");
    const uint32_t s_key = tr.site("load node->key");
    const uint32_t s_left = tr.site("load node->left");
    const uint32_t s_right = tr.site("load node->right");
    const uint32_t s_val = tr.site("load node->value");
    uint64_t sum = 0;
    for (size_t q = 0; q < Q; ++q) {
        const uint64_t key = queries.load(s_q, q);
        uint32_t cur = 0;
        tr.alu(1);
        while (cur != kNil) {
            const Node& n = nodes.load_field(s_key, cur, offsetof(Node, key));
            tr.alu(2);
            if (key == n.key) {
                sum += nodes.load_field(s_val, cur, offsetof(Node, value)).value & 0xFF;
                break;
            }
            cur = (key < n.key) ? nodes.load_field(s_left, cur, offsetof(Node, left)).left
                                : nodes.load_field(s_right, cur, offsetof(Node, right)).right;
        }
    }
    (void)sum;
    p = {{"nodes", N}, {"queries", Q}};
}

void wl_stencil(Tracer& tr, bool small, Params& p) {
    // 2D 5-point Jacobi stencil, ping-ponging between two 512 KB grids.
    const size_t R = small ? 32 : 256, C = small ? 32 : 256;
    const int sweeps = small ? 2 : 4;
    VirtualArena arena;
    Rng rng(108);
    TA<double> g0(tr, arena, R * C), g1(tr, arena, R * C);
    for (size_t i = 0; i < R * C; ++i) g0.raw(i) = rng.uniform();
    const uint32_t s_c = tr.site("load in[i][j]");
    const uint32_t s_n = tr.site("load in[i-1][j]");
    const uint32_t s_s = tr.site("load in[i+1][j]");
    const uint32_t s_w = tr.site("load in[i][j-1]");
    const uint32_t s_e = tr.site("load in[i][j+1]");
    const uint32_t s_o = tr.site("store out[i][j]");
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        const TA<double>& in = (sweep % 2 == 0) ? g0 : g1;
        TA<double>& out = (sweep % 2 == 0) ? g1 : g0;
        for (size_t i = 1; i + 1 < R; ++i) {
            for (size_t j = 1; j + 1 < C; ++j) {
                const double v = in.load(s_c, i * C + j) + in.load(s_n, (i - 1) * C + j) +
                                 in.load(s_s, (i + 1) * C + j) + in.load(s_w, i * C + j - 1) +
                                 in.load(s_e, i * C + j + 1);
                out.store(s_o, i * C + j, 0.2 * v);
                tr.alu(7);
            }
        }
    }
    p = {{"rows", R}, {"cols", C}, {"sweeps", sweeps}};
}

void wl_spmv(Tracer& tr, bool small, Params& p) {
    // Sparse matrix-vector product (CSR), two iterations as in an iterative solver.
    // 70% of non-zeros lie in a band around the diagonal, 30% are scattered.
    const size_t n = small ? 1024 : 32 * 1024;
    const int iters = 2;
    Rng rng(109);
    std::vector<uint32_t> rp(n + 1, 0), cols_v;
    for (size_t r = 0; r < n; ++r) {
        const size_t nnz = 8 + rng.below(9);
        std::vector<uint32_t> row;
        for (size_t k = 0; k < nnz; ++k) {
            const uint64_t c = (rng.uniform() < 0.7) ? (r + n + rng.below(1025) - 512) % n
                                                     : rng.below(n);
            row.push_back(static_cast<uint32_t>(c));
        }
        std::sort(row.begin(), row.end());
        cols_v.insert(cols_v.end(), row.begin(), row.end());
        rp[r + 1] = static_cast<uint32_t>(cols_v.size());
    }
    VirtualArena arena;
    TA<uint32_t> row_ptr(tr, arena, n + 1), cols(tr, arena, cols_v.size());
    TA<double> vals(tr, arena, cols_v.size()), xa(tr, arena, n), xb(tr, arena, n);
    for (size_t i = 0; i <= n; ++i) row_ptr.raw(i) = rp[i];
    for (size_t i = 0; i < cols_v.size(); ++i) cols.raw(i) = cols_v[i], vals.raw(i) = rng.uniform();
    for (size_t i = 0; i < n; ++i) xa.raw(i) = rng.uniform();

    const uint32_t s_rb = tr.site("load row_ptr[r]");
    const uint32_t s_re = tr.site("load row_ptr[r+1]");
    const uint32_t s_col = tr.site("load col[idx]");
    const uint32_t s_val = tr.site("load val[idx]");
    const uint32_t s_x = tr.site("load x[col] (gather)");
    const uint32_t s_y = tr.site("store y[r]");
    for (int it = 0; it < iters; ++it) {
        const TA<double>& x = (it % 2 == 0) ? xa : xb;
        TA<double>& y = (it % 2 == 0) ? xb : xa;
        for (size_t r = 0; r < n; ++r) {
            const uint32_t b = row_ptr.load(s_rb, r), e = row_ptr.load(s_re, r + 1);
            double sum = 0.0;
            for (uint32_t idx = b; idx < e; ++idx) {
                const uint32_t c = cols.load(s_col, idx);
                sum += vals.load(s_val, idx) * x.load(s_x, c);
                tr.alu(3);
            }
            y.store(s_y, r, sum);
            tr.alu(3);
        }
    }
    p = {{"rows", n}, {"nnz", static_cast<double>(cols_v.size())}, {"iterations", iters}};
}

void wl_mixed_phases(Tracer& tr, bool small, Params& p) {
    // A "program" that cycles through four phases (stream, hash lookups, list traversal,
    // small matmul) three times. Data structures persist across cycles, so there is
    // cross-phase reuse. It uses its own PC ids (distinct code from the other workloads).
    const size_t stream_n = small ? 1024 : 24 * 1024;
    const uint32_t log2_slots = small ? 9 : 15;
    const size_t hkeys = small ? 300 : 20000, hq = small ? 2000 : 60000;
    const size_t list_n = small ? 128 : 4096;
    const int list_rounds = small ? 2 : 12;
    const size_t M = small ? 4 : 8, K = small ? 32 : 128, N = small ? 32 : 128;
    const int cycles = 3;

    VirtualArena arena;
    Rng rng(110);
    TA<double> a(tr, arena, stream_n), b(tr, arena, stream_n), c(tr, arena, stream_n);
    for (size_t i = 0; i < stream_n; ++i) b.raw(i) = rng.uniform(), c.raw(i) = rng.uniform();
    HashTable ht{TA<Slot>(tr, arena, size_t{1} << log2_slots, Slot{0, 0}), log2_slots, {}};
    hash_insert_all(ht, hkeys, rng);
    TA<uint64_t> queries(tr, arena, hq * cycles);
    fill_zipf_queries(queries, ht.keys, 1.0, rng);
    TA<ListNode> list(tr, arena, list_n);
    const uint32_t head = build_list(list, rng);
    TA<double> A(tr, arena, M * K), B(tr, arena, K * N), C(tr, arena, M * N);
    for (size_t i = 0; i < A.size(); ++i) A.raw(i) = rng.uniform();
    for (size_t i = 0; i < B.size(); ++i) B.raw(i) = rng.uniform();

    const StreamSites ss = stream_sites(tr, "phase1 ");
    const HashSites hs{tr.site("phase2 load query[q]"), tr.site("phase2 load slot.key"),
                       tr.site("phase2 load slot.value")};
    const ListSites ls{tr.site("phase3 load node->value"), tr.site("phase3 load node->next")};
    const MatmulSites ms = matmul_sites(tr, "phase4 ");
    for (int cyc = 0; cyc < cycles; ++cyc) {
        triad_kernel(tr, a, b, c, 2, ss);
        hash_lookup_kernel(tr, ht, queries, cyc * hq, (cyc + 1) * hq, hs);
        for (int r = 0; r < list_rounds; ++r) list_traverse_kernel(tr, list, head, list_n, ls);
        matmul_naive_kernel(tr, A, B, C, M, K, N, ms);
    }
    p = {{"cycles", cycles}, {"stream_n", stream_n}, {"hash_slots", double(size_t{1} << log2_slots)},
         {"list_nodes", list_n}, {"matmul_K", K}};
}

using WorkloadFn = void (*)(Tracer&, bool, Params&);

struct Entry {
    WorkloadSpec spec;
    WorkloadFn fn;
};

const std::vector<Entry>& registry() {
    static const std::vector<Entry> entries = {
        {{"matmul_naive", 1, "Naive i-j-k matrix multiply; B (768 KB) re-walked per row"},
         wl_matmul_naive},
        {{"matmul_tiled", 2, "32x32-tiled matrix multiply (same sizes as naive)"},
         wl_matmul_tiled},
        {{"stream", 3, "STREAM triad over three 384 KB arrays, 10 passes"}, wl_stream},
        {{"linked_list", 4, "Pointer chasing: 512 KB list + 64 KB hot list, same code"},
         wl_linked_list},
        {{"bfs", 5, "BFS on a 48K-vertex random graph (CSR), two sources"}, wl_bfs},
        {{"hash_lookup", 6, "Open-addressing hash table (1 MB), Zipf(0.9) lookups"},
         wl_hash_lookup},
        {{"bst", 7, "Binary-search-tree queries over 40K nodes (1.25 MB)"}, wl_bst},
        {{"stencil", 8, "2D 5-point Jacobi stencil on 256x256 grids"}, wl_stencil},
        {{"spmv", 9, "CSR sparse matrix-vector product, banded + random columns"}, wl_spmv},
        {{"mixed_phases", 10, "Phase-changing program: stream / hash / list / matmul"},
         wl_mixed_phases},
    };
    return entries;
}

}  // namespace

const std::vector<WorkloadSpec>& workload_specs() {
    static const std::vector<WorkloadSpec> specs = [] {
        std::vector<WorkloadSpec> v;
        for (const Entry& e : registry()) v.push_back(e.spec);
        return v;
    }();
    return specs;
}

GeneratedTrace generate_workload(const std::string& name, bool small) {
    for (const Entry& e : registry()) {
        if (e.spec.name == name) {
            GeneratedTrace out{Tracer(name, e.spec.id), {}};
            e.fn(out.tracer, small, out.params);
            return out;
        }
    }
    throw std::invalid_argument("unknown workload: " + name);
}

}  // namespace beladynet
