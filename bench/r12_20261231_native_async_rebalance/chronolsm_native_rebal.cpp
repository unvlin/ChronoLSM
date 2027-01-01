// ChronoLSM Round 12 Native C++17 GIL-Free Background Rebalancer & Dual-BIT Engine.
//
// Builds as a standalone shared library (`libchronolsm_native.so` on Linux,
// `libchronolsm_native.dylib` on macOS) loaded via Python `ctypes.CDLL` (which
// explicitly releases the CPython GIL on every C ABI call).
//
// Key properties:
//   1. Zero Python callbacks, zero CPython C-API calls, zero GIL during native
//      background compute: the worker is a native C++17 `std::thread` (optionally
//      pinned via `sched_setaffinity` on Linux).
//   2. Exact numerical, event, and index equivalence to Python `_DominanceStatIndex`
//      (Block-BIT with Fenwick tree nodes + Bentley-Saxe logarithmic `_neg` buffer +
//      `by_eid` map for `remove_eid` and `detach_eid_anonymously`).
//   3. Immutable versioned C++ snapshot capture from an incrementally maintained
//      flat C++ per-tenant mirror (zero pickle IPC, sub-millisecond snapshot lock).
//   4. Exact native memory (resident + transient peak) and thread CPU accounting.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <time.h>
#elif defined(__APPLE__)
#include <mach/mach_time.h>
#include <pthread.h>
#include <time.h>
#endif

namespace chronolsm {

static constexpr double kInf = std::numeric_limits<double>::infinity();
static constexpr double kNegInf = -std::numeric_limits<double>::infinity();

// Global atomic native memory accounting (bytes)
static std::atomic<int64_t> g_live_native_bytes{0};
static std::atomic<int64_t> g_peak_native_bytes{0};

static inline void account_alloc(int64_t delta_bytes) {
    if (delta_bytes == 0) return;
    int64_t cur = g_live_native_bytes.fetch_add(delta_bytes, std::memory_order_relaxed) + delta_bytes;
    int64_t prev_peak = g_peak_native_bytes.load(std::memory_order_relaxed);
    while (cur > prev_peak &&
           !g_peak_native_bytes.compare_exchange_weak(prev_peak, cur, std::memory_order_relaxed)) {
    }
}

static inline double thread_cpu_ms() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts {};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) / 1e6;
    }
#endif
    return 0.0;
}

struct Rect {
    double vf;
    double vt;
    double tf;
    double tt;
};

struct NegEvent {
    double tx;
    double v;
    int32_t delta;
};

struct BitNode {
    std::vector<double> v_coords;
    std::vector<int64_t> prefix;

    int64_t approx_bytes() const {
        return static_cast<int64_t>(v_coords.capacity() * sizeof(double) +
                                    prefix.capacity() * sizeof(int64_t) + sizeof(BitNode));
    }
};

static BitNode build_range_summary(const std::vector<double>& vs,
                                   const std::vector<int32_t>& deltas,
                                   size_t start, size_t end) {
    std::vector<std::pair<double, int64_t>> pairs;
    pairs.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        if (deltas[i] != 0) {
            pairs.emplace_back(vs[i], static_cast<int64_t>(deltas[i]));
        }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    BitNode node;
    node.v_coords.reserve(pairs.size());
    node.prefix.reserve(pairs.size());
    int64_t acc = 0;
    for (size_t i = 0; i < pairs.size();) {
        double vc = pairs[i].first;
        int64_t sum = pairs[i].second;
        size_t j = i + 1;
        while (j < pairs.size() && pairs[j].first == vc) {
            sum += pairs[j].second;
            ++j;
        }
        acc += sum;
        node.v_coords.push_back(vc);
        node.prefix.push_back(acc);
        i = j;
    }
    return node;
}

class Static2DLevel {
public:
    int32_t block_size;
    std::vector<double> txs;
    std::vector<double> vs;
    std::vector<int32_t> deltas;
    std::vector<double> block_min_tx;
    std::vector<double> block_max_tx;
    std::vector<BitNode> bit_nodes;  // 1-indexed (index 0 unused)
    size_t built_up_to = 0;
    int64_t accounted_bytes = 0;

    Static2DLevel(std::vector<NegEvent> events, int32_t bs) : block_size(bs) {
        std::sort(events.begin(), events.end(), [](const NegEvent& a, const NegEvent& b) {
            if (a.tx != b.tx) return a.tx < b.tx;
            return a.v < b.v;
        });
        size_t n = events.size();
        txs.resize(n);
        vs.resize(n);
        deltas.resize(n);
        for (size_t i = 0; i < n; ++i) {
            txs[i] = events[i].tx;
            vs[i] = events[i].v;
            deltas[i] = events[i].delta;
        }
        bit_nodes.emplace_back();  // dummy index 0
        size_t bsu = static_cast<size_t>(bs);
        for (size_t s = 0; s + bsu <= n; s += bsu) {
            size_t e = s + bsu;
            block_min_tx.push_back(txs[s]);
            block_max_tx.push_back(txs[e - 1]);
            size_t b_idx = block_min_tx.size();
            size_t span = b_idx & (~b_idx + 1);
            size_t blk_start = (b_idx - span) * bsu;
            bit_nodes.push_back(build_range_summary(vs, deltas, blk_start, e));
            built_up_to = e;
        }
        accounted_bytes = compute_bytes();
        account_alloc(accounted_bytes);
    }

    ~Static2DLevel() {
        account_alloc(-accounted_bytes);
    }

    int64_t compute_bytes() const {
        int64_t b = sizeof(Static2DLevel) +
                    static_cast<int64_t>(txs.capacity() * sizeof(double) +
                                         vs.capacity() * sizeof(double) +
                                         deltas.capacity() * sizeof(int32_t) +
                                         block_min_tx.capacity() * sizeof(double) +
                                         block_max_tx.capacity() * sizeof(double));
        for (const auto& nd : bit_nodes) {
            b += nd.approx_bytes();
        }
        return b;
    }

    int64_t query(double v_q, double t_q) const {
        size_t n = txs.size();
        if (n == 0) return 0;
        int64_t total = 0;
        size_t num_blocks = block_max_tx.size();
        size_t full = 0;
        if (num_blocks > 0) {
            full = static_cast<size_t>(
                std::upper_bound(block_max_tx.begin(), block_max_tx.end(), t_q) -
                block_max_tx.begin());
        }
        size_t i = full;
        while (i > 0) {
            const auto& nd = bit_nodes[i];
            if (!nd.v_coords.empty()) {
                auto it = std::upper_bound(nd.v_coords.begin(), nd.v_coords.end(), v_q);
                if (it != nd.v_coords.begin()) {
                    size_t pos = static_cast<size_t>(it - nd.v_coords.begin()) - 1;
                    total += nd.prefix[pos];
                }
            }
            i -= (i & (~i + 1));
        }
        size_t bsu = static_cast<size_t>(block_size);
        for (size_t b = full; b < num_blocks; ++b) {
            if (block_min_tx[b] > t_q) return total;
            size_t s = b * bsu;
            size_t e = s + bsu;
            for (size_t idx = s; idx < e; ++idx) {
                if (txs[idx] > t_q) return total;
                if (vs[idx] <= v_q) total += deltas[idx];
            }
        }
        for (size_t idx = built_up_to; idx < n; ++idx) {
            if (txs[idx] > t_q) break;
            if (vs[idx] <= v_q) total += deltas[idx];
        }
        return total;
    }
};

class LogarithmicNegBuffer {
public:
    int32_t block_size;
    std::vector<NegEvent> l0;
    std::vector<std::unique_ptr<Static2DLevel>> levels;
    int64_t total_events = 0;

    explicit LogarithmicNegBuffer(int32_t bs = 64) : block_size(bs) {}

    void add(double tx, double v, int32_t delta) {
        if (delta == 0) return;
        l0.push_back(NegEvent{tx, v, delta});
        total_events += 1;
        if (static_cast<int32_t>(l0.size()) >= block_size) {
            std::vector<NegEvent> carry;
            carry.swap(l0);
            size_t lvl = 0;
            while (true) {
                if (lvl >= levels.size()) {
                    levels.push_back(std::make_unique<Static2DLevel>(std::move(carry), block_size));
                    break;
                }
                if (!levels[lvl]) {
                    levels[lvl] = std::make_unique<Static2DLevel>(std::move(carry), block_size);
                    break;
                }
                auto& ex = *levels[lvl];
                carry.reserve(carry.size() + ex.txs.size());
                for (size_t i = 0; i < ex.txs.size(); ++i) {
                    carry.push_back(NegEvent{ex.txs[i], ex.vs[i], ex.deltas[i]});
                }
                levels[lvl].reset();
                lvl += 1;
            }
        }
    }

    int64_t query(double v_q, double t_q) const {
        int64_t total = 0;
        for (const auto& ev : l0) {
            if (ev.tx <= t_q && ev.v <= v_q) total += ev.delta;
        }
        for (const auto& lvl : levels) {
            if (lvl) total += lvl->query(v_q, t_q);
        }
        return total;
    }

    int64_t approx_bytes() const {
        int64_t b = sizeof(LogarithmicNegBuffer) +
                    static_cast<int64_t>(l0.capacity() * sizeof(NegEvent));
        for (const auto& lvl : levels) {
            if (lvl) b += lvl->accounted_bytes;
        }
        return b;
    }
};

class NativeDominanceIndex {
public:
    int32_t block_size;
    std::vector<double> txs;
    std::vector<double> vs;
    std::vector<int32_t> deltas;
    std::unordered_map<int64_t, std::vector<int32_t>> by_eid;

    std::vector<double> block_min_tx;
    std::vector<double> block_max_tx;
    std::vector<BitNode> bit_nodes;  // 1-indexed
    size_t built_up_to = 0;
    bool dirty_sort = false;
    double last_tx = kNegInf;
    int64_t live_count = 0;
    std::unique_ptr<LogarithmicNegBuffer> neg;
    int64_t accounted_bytes = 0;

    explicit NativeDominanceIndex(int32_t bs = 256) : block_size(bs) {
        bit_nodes.emplace_back();
        sync_accounting();
    }

    ~NativeDominanceIndex() {
        account_alloc(-accounted_bytes);
    }

    int64_t compute_self_bytes() const {
        int64_t b = sizeof(NativeDominanceIndex) +
                    static_cast<int64_t>(txs.capacity() * sizeof(double) +
                                         vs.capacity() * sizeof(double) +
                                         deltas.capacity() * sizeof(int32_t) +
                                         block_min_tx.capacity() * sizeof(double) +
                                         block_max_tx.capacity() * sizeof(double) +
                                         by_eid.size() * 48);
        for (const auto& kv : by_eid) {
            b += static_cast<int64_t>(kv.second.capacity() * sizeof(int32_t));
        }
        for (const auto& nd : bit_nodes) {
            b += nd.approx_bytes();
        }
        return b;
    }

    int64_t total_bytes() const {
        return compute_self_bytes() + (neg ? neg->approx_bytes() : 0);
    }

    void sync_accounting() {
        int64_t nb = compute_self_bytes();
        if (nb != accounted_bytes) {
            account_alloc(nb - accounted_bytes);
            accounted_bytes = nb;
        }
    }

    void append_block(size_t start, size_t end) {
        block_min_tx.push_back(txs[start]);
        block_max_tx.push_back(txs[end - 1]);
        size_t b_idx = block_min_tx.size();
        size_t span = b_idx & (~b_idx + 1);
        size_t blk_start = (b_idx - span) * static_cast<size_t>(block_size);
        bit_nodes.push_back(build_range_summary(vs, deltas, blk_start, end));
    }

    void add(double tx, double v, int32_t delta, int64_t eid) {
        if (delta == 0) return;
        size_t idx = txs.size();
        if (tx < last_tx) {
            dirty_sort = true;
        } else {
            last_tx = tx;
        }
        txs.push_back(tx);
        vs.push_back(v);
        deltas.push_back(delta);
        live_count += 1;
        if (eid > 0) {
            by_eid[eid].push_back(static_cast<int32_t>(idx));
        }
        if (!dirty_sort && (idx + 1 - built_up_to) >= static_cast<size_t>(block_size)) {
            append_block(built_up_to, idx + 1);
            built_up_to = idx + 1;
        }
    }

    void add_rect(double v_l, double v_r, double t_l, double t_r, int32_t weight, int64_t eid) {
        if (v_l >= v_r || t_l >= t_r || weight == 0) return;
        add(t_l, v_l, weight, eid);
        if (v_r < kInf) {
            add(t_l, v_r, -weight, eid);
        }
        if (t_r < kInf) {
            add(t_r, v_l, -weight, eid);
            if (v_r < kInf) {
                add(t_r, v_r, weight, eid);
            }
        }
    }

    void ensure_sorted_and_built() {
        if (!dirty_sort) return;
        size_t n = txs.size();
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (txs[a] != txs[b]) return txs[a] < txs[b];
            return vs[a] < vs[b];
        });
        std::vector<double> n_txs(n), n_vs(n);
        std::vector<int32_t> n_deltas(n);
        std::vector<int32_t> inv(n);
        for (size_t ni = 0; ni < n; ++ni) {
            size_t oi = order[ni];
            n_txs[ni] = txs[oi];
            n_vs[ni] = vs[oi];
            n_deltas[ni] = deltas[oi];
            inv[oi] = static_cast<int32_t>(ni);
        }
        txs.swap(n_txs);
        vs.swap(n_vs);
        deltas.swap(n_deltas);

        std::unordered_map<int64_t, std::vector<int32_t>> new_by_eid;
        new_by_eid.reserve(by_eid.size());
        for (const auto& kv : by_eid) {
            std::vector<int32_t> kept;
            kept.reserve(kv.second.size());
            for (int32_t old_i : kv.second) {
                int32_t ni = inv[static_cast<size_t>(old_i)];
                if (deltas[static_cast<size_t>(ni)] != 0) {
                    kept.push_back(ni);
                }
            }
            if (!kept.empty()) {
                new_by_eid.emplace(kv.first, std::move(kept));
            }
        }
        by_eid.swap(new_by_eid);

        block_min_tx.clear();
        block_max_tx.clear();
        bit_nodes.clear();
        bit_nodes.emplace_back();
        built_up_to = 0;
        dirty_sort = false;
        last_tx = (n > 0) ? txs.back() : kNegInf;

        size_t bsu = static_cast<size_t>(block_size);
        for (size_t s = 0; s + bsu <= n; s += bsu) {
            append_block(s, s + bsu);
            built_up_to = s + bsu;
        }
        sync_accounting();
    }

    int32_t remove_eid(int64_t eid) {
        auto it = by_eid.find(eid);
        if (it == by_eid.end()) return 0;
        std::vector<int32_t> idxs = std::move(it->second);
        by_eid.erase(it);
        int32_t removed = 0;
        for (int32_t i : idxs) {
            size_t ui = static_cast<size_t>(i);
            int32_t d = deltas[ui];
            if (d == 0) continue;
            removed += 1;
            live_count -= 1;
            if (dirty_sort || ui >= built_up_to) {
                deltas[ui] = 0;
            } else {
                if (!neg) {
                    neg = std::make_unique<LogarithmicNegBuffer>(block_size);
                }
                neg->add(txs[ui], vs[ui], -d);
            }
        }
        sync_accounting();
        return removed;
    }

    std::vector<NegEvent> detach_eid_anonymously(int64_t eid) {
        std::vector<NegEvent> out;
        auto it = by_eid.find(eid);
        if (it == by_eid.end()) return out;
        std::vector<int32_t> idxs = std::move(it->second);
        by_eid.erase(it);
        out.reserve(idxs.size());
        for (int32_t i : idxs) {
            size_t ui = static_cast<size_t>(i);
            int32_t d = deltas[ui];
            if (d != 0) {
                out.push_back(NegEvent{txs[ui], vs[ui], d});
            }
        }
        sync_accounting();
        return out;
    }

    int64_t query_self(double v_q, double t_q) {
        size_t n = txs.size();
        if (n == 0) return 0;
        if (dirty_sort) {
            ensure_sorted_and_built();
        }
        int64_t total = 0;
        size_t bsu = static_cast<size_t>(block_size);
        size_t num_blocks = block_max_tx.size();
        size_t full = 0;
        if (num_blocks > 0) {
            full = static_cast<size_t>(
                std::upper_bound(block_max_tx.begin(), block_max_tx.end(), t_q) -
                block_max_tx.begin());
        }
        size_t i = full;
        while (i > 0) {
            const auto& nd = bit_nodes[i];
            if (!nd.v_coords.empty()) {
                auto it = std::upper_bound(nd.v_coords.begin(), nd.v_coords.end(), v_q);
                if (it != nd.v_coords.begin()) {
                    size_t pos = static_cast<size_t>(it - nd.v_coords.begin()) - 1;
                    total += nd.prefix[pos];
                }
            }
            i -= (i & (~i + 1));
        }
        for (size_t b = full; b < num_blocks; ++b) {
            if (block_min_tx[b] > t_q) return total;
            size_t s = b * bsu;
            size_t e = s + bsu;
            for (size_t idx = s; idx < e; ++idx) {
                if (txs[idx] > t_q) return total;
                if (vs[idx] <= v_q) total += deltas[idx];
            }
        }
        for (size_t idx = built_up_to; idx < n; ++idx) {
            if (txs[idx] > t_q) break;
            if (vs[idx] <= v_q) total += deltas[idx];
        }
        return total;
    }

    int64_t query(double v_q, double t_q) {
        int64_t res = query_self(v_q, t_q);
        if (neg) res += neg->query(v_q, t_q);
        return res;
    }
};

// ---------------------------------------------------------------------------
// Per-tenant flat mirror & Immutable Snapshot Background Worker
// ---------------------------------------------------------------------------
struct TenantMirror {
    std::unordered_map<int64_t, std::vector<Rect>> eid_rects;
    std::unordered_map<int32_t, std::vector<int64_t>> term_eids;
    std::unordered_map<int32_t, int32_t> term_live_count;
};

struct CandTermSnap {
    int32_t term_id;
    int32_t order_rank;  // lexicographic tie-break rank matching Python term string
    int32_t m_post;
    double fq;
    double fu;
    uint8_t already_promoted;
    std::vector<int64_t> eids;
};

struct SnapshotJob {
    int64_t job_id;
    int32_t tenant_id;
    int64_t start_epoch;
    int32_t budget;
    int32_t block_size;
    int32_t retry_num;
    std::vector<CandTermSnap> cands;
    std::unordered_map<int64_t, std::vector<Rect>> eid_rects;
    int64_t snap_bytes = 0;

    ~SnapshotJob() {
        account_alloc(-snap_bytes);
    }
};

struct BuiltTermHandle {
    int32_t term_id;
    NativeDominanceIndex* idx;  // owned by CompletedJob until claimed or destroyed
};

struct CompletedJob {
    int64_t job_id;
    int32_t tenant_id;
    int64_t start_epoch;
    int32_t budget;
    int32_t retry_num;
    uint8_t cancelled = 0;
    double worker_wall_ms = 0.0;
    double worker_cpu_ms = 0.0;
    int64_t transient_events = 0;
    int64_t transient_bytes = 0;
    std::vector<int32_t> chosen_term_ids;
    std::vector<BuiltTermHandle> built_handles;

    ~CompletedJob() {
        for (auto& bh : built_handles) {
            delete bh.idx;
        }
    }
};

class NativeRebalEngine {
public:
    std::unordered_map<int32_t, TenantMirror> mirrors;

    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<std::unique_ptr<SnapshotJob>> pending_jobs;

    std::mutex c_mtx;
    std::condition_variable c_cv;
    std::deque<std::unique_ptr<CompletedJob>> completed_jobs;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> cancel_flag{false};
    std::vector<int> worker_cpus;
    std::thread worker;

    explicit NativeRebalEngine(const int* cpus, int n_cpus) {
        if (cpus && n_cpus > 0) {
            worker_cpus.assign(cpus, cpus + n_cpus);
        }
        worker = std::thread(&NativeRebalEngine::worker_loop, this);
    }

    ~NativeRebalEngine() {
        shutdown(false);
    }

    void shutdown(bool drain) {
        if (!drain) {
            cancel_flag.store(true, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            if (!drain) {
                pending_jobs.clear();
            }
            stop_flag.store(true, std::memory_order_release);
        }
        q_cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        c_cv.notify_all();
    }

    void set_cancel(bool v) {
        cancel_flag.store(v, std::memory_order_release);
        if (v) {
            std::lock_guard<std::mutex> lk(q_mtx);
            pending_jobs.clear();
        }
        q_cv.notify_all();
        c_cv.notify_all();
    }

    void worker_loop() {
#if defined(__linux__)
        if (!worker_cpus.empty()) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            for (int c : worker_cpus) {
                if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &cpuset);
            }
            sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
        }
#endif
        while (true) {
            std::unique_ptr<SnapshotJob> job;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&]() {
                    return !pending_jobs.empty() || stop_flag.load(std::memory_order_acquire);
                });
                if (pending_jobs.empty() && stop_flag.load(std::memory_order_acquire)) {
                    break;
                }
                job = std::move(pending_jobs.front());
                pending_jobs.pop_front();
            }
            if (!job) continue;

            auto comp = std::make_unique<CompletedJob>();
            comp->job_id = job->job_id;
            comp->tenant_id = job->tenant_id;
            comp->start_epoch = job->start_epoch;
            comp->budget = job->budget;
            comp->retry_num = job->retry_num;

            if (cancel_flag.load(std::memory_order_acquire)) {
                comp->cancelled = 1;
                push_completed(std::move(comp));
                continue;
            }

            auto t_w0 = std::chrono::steady_clock::now();
            double t_c0 = thread_cpu_ms();

            const int32_t bs = job->block_size;
            const int32_t budget = job->budget;
            const double log_b = std::log2(static_cast<double>(std::max(2, bs)));

            struct ScoredTerm {
                double ratio;
                int32_t cost_ev;
                int32_t order_rank;
                size_t cand_idx;
            };
            std::vector<ScoredTerm> scored;
            scored.reserve(job->cands.size());
            std::vector<std::vector<int64_t>> cand_uniq_eids(job->cands.size());

            for (size_t ci = 0; ci < job->cands.size(); ++ci) {
                const auto& c = job->cands[ci];
                std::unordered_set<int64_t> seen;
                seen.reserve(c.eids.size() * 2 + 1);
                auto& doc_eids = cand_uniq_eids[ci];
                doc_eids.reserve(c.eids.size());
                int64_t exact_events = 0;
                int64_t total_rects = 0;
                for (int64_t eid : c.eids) {
                    if (eid == 0 || !seen.insert(eid).second) continue;
                    auto rit = job->eid_rects.find(eid);
                    if (rit == job->eid_rects.end() || rit->second.empty()) continue;
                    doc_eids.push_back(eid);
                    total_rects += static_cast<int64_t>(rit->second.size());
                    for (const auto& r : rit->second) {
                        if (r.vf >= r.vt || r.tf >= r.tt) continue;
                        bool v_fin = (r.vt < kInf);
                        bool t_fin = (r.tt < kInf);
                        exact_events += (v_fin && t_fin) ? 4 : ((v_fin || t_fin) ? 2 : 1);
                    }
                }
                if (doc_eids.empty() || exact_events <= 0 || exact_events > budget) continue;
                double avg_frag = static_cast<double>(total_rects) /
                                  static_cast<double>(std::max<size_t>(1, doc_eids.size()));
                double c_scan = static_cast<double>(c.m_post) * avg_frag;
                double c_index =
                    std::log2(std::max(2.0, static_cast<double>(exact_events) / static_cast<double>(bs))) *
                        log_b +
                    std::min(static_cast<double>(bs), static_cast<double>(exact_events)) * 0.15;
                double c_maint = avg_frag * 2.0;
                double gain = c.fq * (c_scan - c_index) - 0.25 * c.fu * c_maint;
                if (gain > 0.0) {
                    scored.push_back(ScoredTerm{
                        gain / static_cast<double>(exact_events),
                        static_cast<int32_t>(exact_events),
                        c.order_rank,
                        ci,
                    });
                }
            }

            std::sort(scored.begin(), scored.end(), [](const ScoredTerm& a, const ScoredTerm& b) {
                if (a.ratio != b.ratio) return a.ratio > b.ratio;
                if (a.cost_ev != b.cost_ev) return a.cost_ev > b.cost_ev;
                return a.order_rank > b.order_rank;
            });

            int32_t used = 0;
            std::vector<size_t> chosen_cidxs;
            chosen_cidxs.reserve(scored.size());
            for (const auto& s : scored) {
                if (used + s.cost_ev <= budget) {
                    chosen_cidxs.push_back(s.cand_idx);
                    comp->chosen_term_ids.push_back(job->cands[s.cand_idx].term_id);
                    used += s.cost_ev;
                }
            }

            // Build native Dual-BIT indexes ONLY for newly chosen terms not already promoted
            int64_t t_events = 0;
            int64_t t_bytes = job->snap_bytes;
            for (size_t ci : chosen_cidxs) {
                if (cancel_flag.load(std::memory_order_acquire)) {
                    comp->cancelled = 1;
                    for (auto& bh : comp->built_handles) delete bh.idx;
                    comp->built_handles.clear();
                    break;
                }
                const auto& c = job->cands[ci];
                if (c.already_promoted) continue;
                auto* idx = new NativeDominanceIndex(bs);
                for (int64_t eid : cand_uniq_eids[ci]) {
                    const auto& rl = job->eid_rects.at(eid);
                    for (const auto& r : rl) {
                        idx->add_rect(r.vf, r.vt, r.tf, r.tt, 1, eid);
                    }
                }
                idx->ensure_sorted_and_built();
                idx->sync_accounting();
                t_events += idx->live_count;
                t_bytes += idx->total_bytes();
                comp->built_handles.push_back(BuiltTermHandle{c.term_id, idx});
            }

            auto t_w1 = std::chrono::steady_clock::now();
            double t_c1 = thread_cpu_ms();
            comp->worker_wall_ms =
                std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
            comp->worker_cpu_ms = std::max(0.0, t_c1 - t_c0);
            comp->transient_events = t_events;
            comp->transient_bytes = t_bytes;

            // Release immutable snapshot before pushing completed result
            job.reset();
            push_completed(std::move(comp));
        }
    }

    void push_completed(std::unique_ptr<CompletedJob> comp) {
        {
            std::lock_guard<std::mutex> lk(c_mtx);
            completed_jobs.push_back(std::move(comp));
        }
        c_cv.notify_all();
    }
};

}  // namespace chronolsm

using namespace chronolsm;

extern "C" {

// ---- Global memory accounting ----
int64_t clsm_native_live_bytes() { return g_live_native_bytes.load(std::memory_order_relaxed); }
int64_t clsm_native_peak_bytes() { return g_peak_native_bytes.load(std::memory_order_relaxed); }
void clsm_native_reset_peak_bytes() {
    g_peak_native_bytes.store(g_live_native_bytes.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
}

// ---- NativeDominanceIndex C ABI ----
void* clsm_idx_create(int32_t block_size) {
    return static_cast<void*>(new NativeDominanceIndex(block_size));
}

void clsm_idx_destroy(void* ptr) {
    delete static_cast<NativeDominanceIndex*>(ptr);
}

void clsm_idx_add(void* ptr, double tx, double v, int32_t delta, int64_t eid) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    idx->add(tx, v, delta, eid);
    idx->sync_accounting();
}

void clsm_idx_add_rect(void* ptr, double vl, double vr, double tl, double tr, int32_t weight, int64_t eid) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    idx->add_rect(vl, vr, tl, tr, weight, eid);
    idx->sync_accounting();
}

int32_t clsm_idx_remove_eid(void* ptr, int64_t eid) {
    return static_cast<NativeDominanceIndex*>(ptr)->remove_eid(eid);
}

int32_t clsm_idx_eid_event_count(void* ptr, int64_t eid) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    auto it = idx->by_eid.find(eid);
    if (it == idx->by_eid.end()) return 0;
    return static_cast<int32_t>(it->second.size());
}

int32_t clsm_idx_detach_eid(void* ptr, int64_t eid,
                            double* out_tx, double* out_v, int32_t* out_d, int32_t cap) {
    auto evs = static_cast<NativeDominanceIndex*>(ptr)->detach_eid_anonymously(eid);
    int32_t n = static_cast<int32_t>(evs.size());
    int32_t m = std::min(n, cap);
    for (int32_t i = 0; i < m; ++i) {
        out_tx[i] = evs[i].tx;
        out_v[i] = evs[i].v;
        out_d[i] = evs[i].delta;
    }
    return n;
}

int64_t clsm_idx_query(void* ptr, double v_q, double t_q) {
    return static_cast<NativeDominanceIndex*>(ptr)->query(v_q, t_q);
}

int64_t clsm_idx_live_event_count(void* ptr) {
    int64_t c = static_cast<NativeDominanceIndex*>(ptr)->live_count;
    return c > 0 ? c : 0;
}

int64_t clsm_idx_event_count(void* ptr) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    int64_t c = static_cast<int64_t>(idx->txs.size());
    if (idx->neg) c += idx->neg->total_events;
    return c;
}

int64_t clsm_idx_bytes(void* ptr) {
    return static_cast<NativeDominanceIndex*>(ptr)->total_bytes();
}

// ---- NativeRebalEngine C ABI ----
void* clsm_engine_create(const int32_t* cpus, int32_t n_cpus) {
    return static_cast<void*>(new NativeRebalEngine(cpus, n_cpus));
}

void clsm_engine_shutdown(void* eng_ptr, int32_t drain) {
    static_cast<NativeRebalEngine*>(eng_ptr)->shutdown(drain != 0);
}

void clsm_engine_destroy(void* eng_ptr) {
    delete static_cast<NativeRebalEngine*>(eng_ptr);
}

void clsm_engine_set_cancel(void* eng_ptr, int32_t cancel) {
    static_cast<NativeRebalEngine*>(eng_ptr)->set_cancel(cancel != 0);
}

// Mirror updates (called under foreground self._lock, fast flat C++ arrays)
void clsm_mirror_set_eid_rects(void* eng_ptr, int32_t tenant_id, int64_t eid,
                               const double* rects_flat, int32_t n_rects) {
    auto& tm = static_cast<NativeRebalEngine*>(eng_ptr)->mirrors[tenant_id];
    if (n_rects <= 0) {
        tm.eid_rects.erase(eid);
        return;
    }
    auto& vec = tm.eid_rects[eid];
    vec.resize(static_cast<size_t>(n_rects));
    for (int32_t i = 0; i < n_rects; ++i) {
        vec[i] = Rect{rects_flat[4 * i], rects_flat[4 * i + 1],
                      rects_flat[4 * i + 2], rects_flat[4 * i + 3]};
    }
}

void clsm_mirror_append_terms(void* eng_ptr, int32_t tenant_id, int64_t eid,
                              const int32_t* term_ids, int32_t n_terms) {
    auto& tm = static_cast<NativeRebalEngine*>(eng_ptr)->mirrors[tenant_id];
    for (int32_t i = 0; i < n_terms; ++i) {
        int32_t tid = term_ids[i];
        tm.term_eids[tid].push_back(eid);
        tm.term_live_count[tid] += 1;
    }
}

void clsm_mirror_erase_eid(void* eng_ptr, int32_t tenant_id, int64_t eid,
                           const int32_t* term_ids, int32_t n_terms) {
    auto& tm = static_cast<NativeRebalEngine*>(eng_ptr)->mirrors[tenant_id];
    tm.eid_rects.erase(eid);
    for (int32_t i = 0; i < n_terms; ++i) {
        auto it = tm.term_live_count.find(term_ids[i]);
        if (it != tm.term_live_count.end() && it->second > 0) {
            it->second -= 1;
        }
    }
}

// Immutable snapshot capture + async submit (called under minimal self._lock)
int64_t clsm_engine_submit_snapshot(
    void* eng_ptr,
    int64_t job_id,
    int32_t tenant_id,
    int64_t start_epoch,
    int32_t budget,
    int32_t block_size,
    int32_t retry_num,
    const int32_t* cand_term_ids,
    const int32_t* cand_order_ranks,
    const double* cand_fq,
    const double* cand_fu,
    const uint8_t* cand_already_promoted,
    int32_t n_cands) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    if (eng->cancel_flag.load(std::memory_order_acquire)) return 0;

    auto job = std::make_unique<SnapshotJob>();
    job->job_id = job_id;
    job->tenant_id = tenant_id;
    job->start_epoch = start_epoch;
    job->budget = budget;
    job->block_size = block_size;
    job->retry_num = retry_num;

    int64_t snap_bytes = sizeof(SnapshotJob);
    auto mit = eng->mirrors.find(tenant_id);
    if (mit != eng->mirrors.end()) {
        const auto& tm = mit->second;
        job->cands.reserve(static_cast<size_t>(n_cands));
        for (int32_t i = 0; i < n_cands; ++i) {
            int32_t tid = cand_term_ids[i];
            auto lcit = tm.term_live_count.find(tid);
            if (lcit == tm.term_live_count.end() || lcit->second <= 1) continue;
            auto teit = tm.term_eids.find(tid);
            if (teit == tm.term_eids.end()) continue;

            CandTermSnap cs;
            cs.term_id = tid;
            cs.order_rank = cand_order_ranks[i];
            cs.m_post = lcit->second;
            cs.fq = cand_fq[i];
            cs.fu = cand_fu[i];
            cs.already_promoted = cand_already_promoted[i];
            cs.eids = teit->second;
            snap_bytes += static_cast<int64_t>(sizeof(CandTermSnap) + cs.eids.size() * sizeof(int64_t));

            for (int64_t eid : cs.eids) {
                if (eid == 0) continue;
                if (job->eid_rects.find(eid) == job->eid_rects.end()) {
                    auto erit = tm.eid_rects.find(eid);
                    if (erit != tm.eid_rects.end() && !erit->second.empty()) {
                        job->eid_rects.emplace(eid, erit->second);
                        snap_bytes += static_cast<int64_t>(48 + erit->second.size() * sizeof(Rect));
                    }
                }
            }
            job->cands.push_back(std::move(cs));
        }
    }
    job->snap_bytes = snap_bytes;
    account_alloc(snap_bytes);

    {
        std::lock_guard<std::mutex> lk(eng->q_mtx);
        eng->pending_jobs.push_back(std::move(job));
    }
    eng->q_cv.notify_one();
    return snap_bytes;
}

// Wait for next completed job (releases GIL automatically via ctypes.CDLL!)
void* clsm_engine_wait_completed(void* eng_ptr, int32_t timeout_ms) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    std::unique_lock<std::mutex> lk(eng->c_mtx);
    if (eng->completed_jobs.empty()) {
        eng->c_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return !eng->completed_jobs.empty() || eng->stop_flag.load(std::memory_order_acquire);
        });
    }
    if (eng->completed_jobs.empty()) return nullptr;
    CompletedJob* raw = eng->completed_jobs.front().release();
    eng->completed_jobs.pop_front();
    return static_cast<void*>(raw);
}

// Accessors for CompletedJob
void clsm_comp_meta(void* comp_ptr,
                    int64_t* job_id, int32_t* tenant_id, int64_t* start_epoch,
                    int32_t* budget, int32_t* retry_num, uint8_t* cancelled,
                    double* wall_ms, double* cpu_ms,
                    int64_t* transient_events, int64_t* transient_bytes,
                    int32_t* n_chosen, int32_t* n_built) {
    auto* c = static_cast<CompletedJob*>(comp_ptr);
    *job_id = c->job_id;
    *tenant_id = c->tenant_id;
    *start_epoch = c->start_epoch;
    *budget = c->budget;
    *retry_num = c->retry_num;
    *cancelled = c->cancelled;
    *wall_ms = c->worker_wall_ms;
    *cpu_ms = c->worker_cpu_ms;
    *transient_events = c->transient_events;
    *transient_bytes = c->transient_bytes;
    *n_chosen = static_cast<int32_t>(c->chosen_term_ids.size());
    *n_built = static_cast<int32_t>(c->built_handles.size());
}

void clsm_comp_extract(void* comp_ptr,
                       int32_t* out_chosen_tids,
                       int32_t* out_built_tids,
                       void** out_built_ptrs) {
    auto* c = static_cast<CompletedJob*>(comp_ptr);
    for (size_t i = 0; i < c->chosen_term_ids.size(); ++i) {
        out_chosen_tids[i] = c->chosen_term_ids[i];
    }
    for (size_t i = 0; i < c->built_handles.size(); ++i) {
        out_built_tids[i] = c->built_handles[i].term_id;
        out_built_ptrs[i] = static_cast<void*>(c->built_handles[i].idx);
        c->built_handles[i].idx = nullptr;  // ownership transferred to caller!
    }
}

void clsm_comp_destroy(void* comp_ptr) {
    delete static_cast<CompletedJob*>(comp_ptr);
}

}  // extern "C"
