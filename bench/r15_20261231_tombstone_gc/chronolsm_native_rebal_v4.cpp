// ChronoLSM Round 15 Watermark-Fenced Tombstone GC & O(1) Posting Native C++17 Engine.
//
// Profile-driven & churn-scaling upgrades over R14 (`chronolsm_native_rebal_v3.cpp`, preserved untouched):
//   1. O(1) idempotent `term_eids[tid]` (`std::unordered_set<int64_t>`):
//        - Eliminates O(M) `std::remove` on erase AND eliminates unbounded `posted_eids` set!
//   2. Watermark-fenced tombstone & sequence-map compaction (`clsm4_mirror_gc_watermark`):
//        - Stores `erased_eids_seq[eid] = erase_seq` and `eid_last_seq[eid] = last_seq`.
//        - Once all in-flight mirror deliveries and background candidate jobs <= W_safe have retired,
//          `clsm4_mirror_gc_watermark(eng, tenant_id, W_safe)` advances `gc_watermark_seq = W_safe`
//          and compacts all `erased_eids_seq` and `eid_last_seq` entries with `seq <= W_safe`.
//        - Late-delta generation fence: any delayed batch with `batch_seq <= tm.gc_watermark_seq`
//          (when `tm.gc_watermark_seq > 0`) is rejected immediately (`late_batches_rejected++`),
//          preventing resurrection EVEN AFTER 100% tombstone compaction!
//   3. O(1) incremental `mirror_bytes` accounting (eliminates R14's O(|eid_rects|+|term_eids|) scan).
//   4. Preserves R14's deadlock-free lock hierarchy (`mirror_mtx` -> `q_mtx`, independent leaf `c_mtx`),
//      zero Python callbacks / zero GIL during C++ `std::thread` compute, and separate Stats/Mirror/Snap
//      memory accounting.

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
#include <pthread.h>
#include <time.h>
#endif

namespace chronolsm_v4 {

static constexpr double kInf = std::numeric_limits<double>::infinity();
static constexpr double kNegInf = -std::numeric_limits<double>::infinity();

struct MemCounter {
    std::atomic<int64_t> live{0};
    std::atomic<int64_t> peak{0};

    inline void add(int64_t delta) {
        if (delta == 0) return;
        int64_t cur = live.fetch_add(delta, std::memory_order_relaxed) + delta;
        int64_t prev = peak.load(std::memory_order_relaxed);
        while (cur > prev && !peak.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {
        }
    }
    inline void reset_peak() {
        peak.store(live.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
};

static MemCounter g_stats_mem;
static MemCounter g_mirror_mem;
static MemCounter g_snap_mem;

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
        if (deltas[i] != 0) pairs.emplace_back(vs[i], static_cast<int64_t>(deltas[i]));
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
    std::vector<BitNode> bit_nodes;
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
        bit_nodes.emplace_back();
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
        g_stats_mem.add(accounted_bytes);
    }

    ~Static2DLevel() { g_stats_mem.add(-accounted_bytes); }

    int64_t compute_bytes() const {
        int64_t b = sizeof(Static2DLevel) +
                    static_cast<int64_t>(txs.capacity() * sizeof(double) +
                                         vs.capacity() * sizeof(double) +
                                         deltas.capacity() * sizeof(int32_t) +
                                         block_min_tx.capacity() * sizeof(double) +
                                         block_max_tx.capacity() * sizeof(double));
        for (const auto& nd : bit_nodes) b += nd.approx_bytes();
        return b;
    }

    int64_t query(double v_q, double t_q) const {
        size_t n = txs.size();
        if (n == 0) return 0;
        int64_t total = 0;
        size_t num_blocks = block_max_tx.size();
        size_t full = num_blocks > 0
                          ? static_cast<size_t>(std::upper_bound(block_max_tx.begin(), block_max_tx.end(), t_q) -
                                                block_max_tx.begin())
                          : 0;
        size_t i = full;
        while (i > 0) {
            const auto& nd = bit_nodes[i];
            if (!nd.v_coords.empty()) {
                auto it = std::upper_bound(nd.v_coords.begin(), nd.v_coords.end(), v_q);
                if (it != nd.v_coords.begin()) {
                    total += nd.prefix[static_cast<size_t>(it - nd.v_coords.begin()) - 1];
                }
            }
            i -= (i & (~i + 1));
        }
        size_t bsu = static_cast<size_t>(block_size);
        for (size_t b = full; b < num_blocks; ++b) {
            if (block_min_tx[b] > t_q) return total;
            size_t s = b * bsu, e = s + bsu;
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
        int64_t b = sizeof(LogarithmicNegBuffer) + static_cast<int64_t>(l0.capacity() * sizeof(NegEvent));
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
    std::vector<BitNode> bit_nodes;
    size_t built_up_to = 0;
    bool dirty_sort = false;
    double last_tx = kNegInf;
    int64_t live_count = 0;
    std::unique_ptr<LogarithmicNegBuffer> neg;

    int64_t bit_nodes_bytes = 0;
    int64_t by_eid_vec_bytes = 0;
    int64_t accounted_bytes = 0;

    explicit NativeDominanceIndex(int32_t bs = 256) : block_size(bs) {
        bit_nodes.emplace_back();
        bit_nodes_bytes = bit_nodes[0].approx_bytes();
        sync_o1_accounting();
    }

    ~NativeDominanceIndex() { g_stats_mem.add(-accounted_bytes); }

    inline void sync_o1_accounting() {
        int64_t nb = sizeof(NativeDominanceIndex) +
                     static_cast<int64_t>(txs.capacity() * sizeof(double) +
                                          vs.capacity() * sizeof(double) +
                                          deltas.capacity() * sizeof(int32_t) +
                                          block_min_tx.capacity() * sizeof(double) +
                                          block_max_tx.capacity() * sizeof(double) +
                                          by_eid.size() * 48) +
                     by_eid_vec_bytes + bit_nodes_bytes;
        if (nb != accounted_bytes) {
            g_stats_mem.add(nb - accounted_bytes);
            accounted_bytes = nb;
        }
    }

    int64_t total_bytes() const { return accounted_bytes + (neg ? neg->approx_bytes() : 0); }

    void append_block(size_t start, size_t end) {
        block_min_tx.push_back(txs[start]);
        block_max_tx.push_back(txs[end - 1]);
        size_t b_idx = block_min_tx.size();
        size_t span = b_idx & (~b_idx + 1);
        size_t blk_start = (b_idx - span) * static_cast<size_t>(block_size);
        BitNode nd = build_range_summary(vs, deltas, blk_start, end);
        bit_nodes_bytes += nd.approx_bytes();
        bit_nodes.push_back(std::move(nd));
    }

    inline void add(double tx, double v, int32_t delta, int64_t eid) {
        if (delta == 0) return;
        size_t idx = txs.size();
        if (tx < last_tx) dirty_sort = true;
        else last_tx = tx;
        txs.push_back(tx);
        vs.push_back(v);
        deltas.push_back(delta);
        live_count += 1;
        if (eid > 0) {
            auto& vec = by_eid[eid];
            size_t old_cap = vec.capacity();
            vec.push_back(static_cast<int32_t>(idx));
            size_t new_cap = vec.capacity();
            if (new_cap != old_cap) {
                by_eid_vec_bytes += static_cast<int64_t>((new_cap - old_cap) * sizeof(int32_t));
            }
        }
        if (!dirty_sort && (idx + 1 - built_up_to) >= static_cast<size_t>(block_size)) {
            append_block(built_up_to, idx + 1);
            built_up_to = idx + 1;
        }
    }

    inline void add_rect(double v_l, double v_r, double t_l, double t_r, int32_t weight, int64_t eid) {
        if (v_l >= v_r || t_l >= t_r || weight == 0) return;
        add(t_l, v_l, weight, eid);
        if (v_r < kInf) add(t_l, v_r, -weight, eid);
        if (t_r < kInf) {
            add(t_r, v_l, -weight, eid);
            if (v_r < kInf) add(t_r, v_r, weight, eid);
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
        int64_t new_vec_bytes = 0;
        for (const auto& kv : by_eid) {
            std::vector<int32_t> kept;
            kept.reserve(kv.second.size());
            for (int32_t old_i : kv.second) {
                int32_t ni = inv[static_cast<size_t>(old_i)];
                if (deltas[static_cast<size_t>(ni)] != 0) kept.push_back(ni);
            }
            if (!kept.empty()) {
                new_vec_bytes += static_cast<int64_t>(kept.capacity() * sizeof(int32_t));
                new_by_eid.emplace(kv.first, std::move(kept));
            }
        }
        by_eid.swap(new_by_eid);
        by_eid_vec_bytes = new_vec_bytes;

        block_min_tx.clear();
        block_max_tx.clear();
        bit_nodes.clear();
        bit_nodes.emplace_back();
        bit_nodes_bytes = bit_nodes[0].approx_bytes();
        built_up_to = 0;
        dirty_sort = false;
        last_tx = (n > 0) ? txs.back() : kNegInf;

        size_t bsu = static_cast<size_t>(block_size);
        for (size_t s = 0; s + bsu <= n; s += bsu) {
            append_block(s, s + bsu);
            built_up_to = s + bsu;
        }
        sync_o1_accounting();
    }

    int32_t remove_eid(int64_t eid) {
        auto it = by_eid.find(eid);
        if (it == by_eid.end()) return 0;
        by_eid_vec_bytes -= static_cast<int64_t>(it->second.capacity() * sizeof(int32_t));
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
                if (!neg) neg = std::make_unique<LogarithmicNegBuffer>(block_size);
                neg->add(txs[ui], vs[ui], -d);
            }
        }
        sync_o1_accounting();
        return removed;
    }

    std::vector<NegEvent> detach_eid_anonymously(int64_t eid) {
        std::vector<NegEvent> out;
        auto it = by_eid.find(eid);
        if (it == by_eid.end()) return out;
        by_eid_vec_bytes -= static_cast<int64_t>(it->second.capacity() * sizeof(int32_t));
        std::vector<int32_t> idxs = std::move(it->second);
        by_eid.erase(it);
        out.reserve(idxs.size());
        for (int32_t i : idxs) {
            size_t ui = static_cast<size_t>(i);
            int32_t d = deltas[ui];
            if (d != 0) out.push_back(NegEvent{txs[ui], vs[ui], d});
        }
        sync_o1_accounting();
        return out;
    }

    int64_t query_self(double v_q, double t_q) {
        size_t n = txs.size();
        if (n == 0) return 0;
        if (dirty_sort) ensure_sorted_and_built();
        int64_t total = 0;
        size_t bsu = static_cast<size_t>(block_size);
        size_t num_blocks = block_max_tx.size();
        size_t full = num_blocks > 0
                          ? static_cast<size_t>(std::upper_bound(block_max_tx.begin(), block_max_tx.end(), t_q) -
                                                block_max_tx.begin())
                          : 0;
        size_t i = full;
        while (i > 0) {
            const auto& nd = bit_nodes[i];
            if (!nd.v_coords.empty()) {
                auto it = std::upper_bound(nd.v_coords.begin(), nd.v_coords.end(), v_q);
                if (it != nd.v_coords.begin()) {
                    total += nd.prefix[static_cast<size_t>(it - nd.v_coords.begin()) - 1];
                }
            }
            i -= (i & (~i + 1));
        }
        for (size_t b = full; b < num_blocks; ++b) {
            if (block_min_tx[b] > t_q) return total;
            size_t s = b * bsu, e = s + bsu;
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

// Synchronized per-tenant mirror with O(1) idempotent posting sets & watermark-fenced tombstone GC
struct TenantMirror {
    std::unordered_map<int64_t, std::vector<Rect>> eid_rects;
    std::unordered_map<int32_t, std::unordered_set<int64_t>> term_eids;  // O(1) insert/erase + idempotent!
    std::unordered_map<int64_t, int64_t> erased_eids_seq;                // eid -> erase_seq (compacted at gc_watermark_seq!)
    std::unordered_map<int64_t, int64_t> eid_last_seq;                   // eid -> last_seq (compacted at gc_watermark_seq!)

    int64_t max_tombstone_gen = 0;
    int64_t gc_watermark_seq = 0;
    int64_t late_batches_rejected = 0;

    // O(1) incremental byte tracking (eliminates O(|eid_rects|+|term_eids|) scan per batch!)
    int64_t total_rect_vec_bytes = 0;
    int64_t total_posting_elems = 0;
    int64_t accounted_bytes = 0;

    ~TenantMirror() { g_mirror_mem.add(-accounted_bytes); }

    inline void sync_o1_mirror_bytes() {
        int64_t nb = sizeof(TenantMirror) +
                     static_cast<int64_t>(eid_rects.size() * 48 + term_eids.size() * 48 +
                                          erased_eids_seq.size() * 24 + eid_last_seq.size() * 24) +
                     total_rect_vec_bytes + total_posting_elems * 24;
        if (nb != accounted_bytes) {
            g_mirror_mem.add(nb - accounted_bytes);
            accounted_bytes = nb;
        }
    }
};

struct CandTermSnap {
    int32_t term_id;
    int32_t order_rank;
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
    int64_t snap_seq;
    int32_t budget;
    int32_t block_size;
    int32_t retry_num;
    std::vector<CandTermSnap> cands;
    std::unordered_map<int64_t, std::vector<Rect>> eid_rects;
    int64_t snap_bytes = 0;

    ~SnapshotJob() { g_snap_mem.add(-snap_bytes); }
};

struct BuiltTermHandle {
    int32_t term_id;
    NativeDominanceIndex* idx;
};

struct CompletedJob {
    int64_t job_id;
    int32_t tenant_id;
    int64_t start_epoch;
    int64_t snap_seq;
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
        for (auto& bh : built_handles) delete bh.idx;
    }
};

class NativeRebalEngine {
public:
    std::mutex mirror_mtx;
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
        if (cpus && n_cpus > 0) worker_cpus.assign(cpus, cpus + n_cpus);
        worker = std::thread(&NativeRebalEngine::worker_loop, this);
    }

    ~NativeRebalEngine() { shutdown(false); }

    void shutdown(bool drain) {
        if (!drain) cancel_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            if (!drain) pending_jobs.clear();
            stop_flag.store(true, std::memory_order_release);
        }
        q_cv.notify_all();
        if (worker.joinable()) worker.join();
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

    int32_t apply_mirror_batch_locked(
        int32_t tenant_id,
        const int64_t* dirty_eids,
        const int32_t* dirty_rect_offsets,
        const double* dirty_rects_flat,
        int32_t n_dirty,
        const int64_t* new_eids,
        const int32_t* new_term_offsets,
        const int32_t* new_term_ids,
        int32_t n_new,
        const int64_t* erased_eids,
        const int32_t* erased_term_offsets,
        const int32_t* erased_term_ids,
        int32_t n_erased,
        int64_t batch_seq) {
        auto& tm = mirrors[tenant_id];

        // Generation fence: reject late batches captured at or before an acknowledged GC watermark!
        if (tm.gc_watermark_seq > 0 && batch_seq <= tm.gc_watermark_seq) {
            tm.late_batches_rejected += 1;
            return -1;
        }
        if (batch_seq > tm.max_tombstone_gen) {
            tm.max_tombstone_gen = batch_seq;
        }

        // 1. Apply erasures FIRST: record tombstone at `batch_seq` and O(1) scrub from eid_rects & term_eids
        int32_t scrubbed_postings = 0;
        for (int32_t i = 0; i < n_erased; ++i) {
            int64_t eeid = erased_eids[i];
            tm.erased_eids_seq[eeid] = batch_seq;
            tm.eid_last_seq.erase(eeid);
            auto rit = tm.eid_rects.find(eeid);
            if (rit != tm.eid_rects.end()) {
                tm.total_rect_vec_bytes -= static_cast<int64_t>(rit->second.capacity() * sizeof(Rect));
                tm.eid_rects.erase(rit);
            }
            int32_t t0 = erased_term_offsets[i];
            int32_t t1 = erased_term_offsets[i + 1];
            for (int32_t j = t0; j < t1; ++j) {
                int32_t tid = erased_term_ids[j];
                auto teit = tm.term_eids.find(tid);
                if (teit != tm.term_eids.end()) {
                    size_t removed = teit->second.erase(eeid);
                    if (removed > 0) {
                        scrubbed_postings += 1;
                        tm.total_posting_elems -= 1;
                    }
                    if (teit->second.empty()) {
                        tm.term_eids.erase(teit);
                    }
                }
            }
        }

        // 2. Dirty eid rect updates (never resurrect tombstoned eids; reject stale older seq)
        for (int32_t i = 0; i < n_dirty; ++i) {
            int64_t eid = dirty_eids[i];
            if (tm.erased_eids_seq.find(eid) != tm.erased_eids_seq.end()) continue;
            auto sit = tm.eid_last_seq.find(eid);
            if (sit != tm.eid_last_seq.end() && batch_seq < sit->second) continue;
            tm.eid_last_seq[eid] = batch_seq;

            int32_t r0 = dirty_rect_offsets[i];
            int32_t r1 = dirty_rect_offsets[i + 1];
            if (r1 <= r0) {
                auto rit = tm.eid_rects.find(eid);
                if (rit != tm.eid_rects.end()) {
                    tm.total_rect_vec_bytes -= static_cast<int64_t>(rit->second.capacity() * sizeof(Rect));
                    tm.eid_rects.erase(rit);
                }
            } else {
                auto& vec = tm.eid_rects[eid];
                size_t old_cap = vec.capacity();
                vec.resize(static_cast<size_t>(r1 - r0));
                for (int32_t j = r0; j < r1; ++j) {
                    vec[static_cast<size_t>(j - r0)] = Rect{
                        dirty_rects_flat[4 * j], dirty_rects_flat[4 * j + 1],
                        dirty_rects_flat[4 * j + 2], dirty_rects_flat[4 * j + 3],
                    };
                }
                size_t new_cap = vec.capacity();
                if (new_cap != old_cap) {
                    tm.total_rect_vec_bytes +=
                        static_cast<int64_t>((new_cap - old_cap) * sizeof(Rect));
                }
            }
        }

        // 3. New (eid -> term_ids): drop tombstoned eids; O(1) idempotent set insert
        for (int32_t i = 0; i < n_new; ++i) {
            int64_t eid = new_eids[i];
            if (tm.erased_eids_seq.find(eid) != tm.erased_eids_seq.end()) continue;
            int32_t t0 = new_term_offsets[i];
            int32_t t1 = new_term_offsets[i + 1];
            for (int32_t j = t0; j < t1; ++j) {
                int32_t tid = new_term_ids[j];
                if (tm.term_eids[tid].insert(eid).second) {
                    tm.total_posting_elems += 1;
                }
            }
        }
        tm.sync_o1_mirror_bytes();
        return scrubbed_postings;
    }

    // Safe watermark-fenced tombstone & seq-map compaction (must hold mirror_mtx)
    int32_t gc_watermark_locked(int32_t tenant_id, int64_t safe_seq) {
        auto mit = mirrors.find(tenant_id);
        if (mit == mirrors.end()) return 0;
        auto& tm = mit->second;
        if (safe_seq <= tm.gc_watermark_seq) return 0;
        tm.gc_watermark_seq = safe_seq;

        int32_t compacted = 0;
        for (auto it = tm.erased_eids_seq.begin(); it != tm.erased_eids_seq.end();) {
            if (it->second <= safe_seq) {
                it = tm.erased_eids_seq.erase(it);
                compacted += 1;
            } else {
                ++it;
            }
        }
        for (auto it = tm.eid_last_seq.begin(); it != tm.eid_last_seq.end();) {
            if (it->second <= safe_seq) {
                it = tm.eid_last_seq.erase(it);
            } else {
                ++it;
            }
        }
        tm.sync_o1_mirror_bytes();
        return compacted;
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
                if (pending_jobs.empty() && stop_flag.load(std::memory_order_acquire)) break;
                job = std::move(pending_jobs.front());
                pending_jobs.pop_front();
            }
            if (!job) continue;

            auto comp = std::make_unique<CompletedJob>();
            comp->job_id = job->job_id;
            comp->tenant_id = job->tenant_id;
            comp->start_epoch = job->start_epoch;
            comp->snap_seq = job->snap_seq;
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
                auto& doc_eids = cand_uniq_eids[ci];
                doc_eids.reserve(c.eids.size());
                int64_t exact_events = 0;
                int64_t total_rects = 0;
                for (int64_t eid : c.eids) {
                    if (eid == 0) continue;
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
                idx->sync_o1_accounting();
                t_events += idx->live_count;
                t_bytes += idx->total_bytes();
                comp->built_handles.push_back(BuiltTermHandle{c.term_id, idx});
            }

            auto t_w1 = std::chrono::steady_clock::now();
            double t_c1 = thread_cpu_ms();
            comp->worker_wall_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
            comp->worker_cpu_ms = std::max(0.0, t_c1 - t_c0);
            comp->transient_events = t_events;
            comp->transient_bytes = t_bytes;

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

}  // namespace chronolsm_v4

using namespace chronolsm_v4;

extern "C" {

int64_t clsm4_stats_live_bytes() { return g_stats_mem.live.load(std::memory_order_relaxed); }
int64_t clsm4_stats_peak_bytes() { return g_stats_mem.peak.load(std::memory_order_relaxed); }
int64_t clsm4_mirror_live_bytes() { return g_mirror_mem.live.load(std::memory_order_relaxed); }
int64_t clsm4_mirror_peak_bytes() { return g_mirror_mem.peak.load(std::memory_order_relaxed); }
int64_t clsm4_snap_live_bytes() { return g_snap_mem.live.load(std::memory_order_relaxed); }
int64_t clsm4_snap_peak_bytes() { return g_snap_mem.peak.load(std::memory_order_relaxed); }
void clsm4_reset_peak_bytes() {
    g_stats_mem.reset_peak();
    g_mirror_mem.reset_peak();
    g_snap_mem.reset_peak();
}

void* clsm4_idx_create(int32_t block_size) { return static_cast<void*>(new NativeDominanceIndex(block_size)); }
void clsm4_idx_destroy(void* ptr) { delete static_cast<NativeDominanceIndex*>(ptr); }
void clsm4_idx_add(void* ptr, double tx, double v, int32_t delta, int64_t eid) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    idx->add(tx, v, delta, eid);
    idx->sync_o1_accounting();
}
void clsm4_idx_add_rect(void* ptr, double vl, double vr, double tl, double tr, int32_t weight, int64_t eid) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    idx->add_rect(vl, vr, tl, tr, weight, eid);
    idx->sync_o1_accounting();
}
int32_t clsm4_idx_remove_eid(void* ptr, int64_t eid) {
    return static_cast<NativeDominanceIndex*>(ptr)->remove_eid(eid);
}
int32_t clsm4_idx_eid_event_count(void* ptr, int64_t eid) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    auto it = idx->by_eid.find(eid);
    return (it == idx->by_eid.end()) ? 0 : static_cast<int32_t>(it->second.size());
}
int32_t clsm4_idx_detach_eid(void* ptr, int64_t eid,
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
int64_t clsm4_idx_query(void* ptr, double v_q, double t_q) {
    return static_cast<NativeDominanceIndex*>(ptr)->query(v_q, t_q);
}
int64_t clsm4_idx_live_event_count(void* ptr) {
    int64_t c = static_cast<NativeDominanceIndex*>(ptr)->live_count;
    return c > 0 ? c : 0;
}
int64_t clsm4_idx_event_count(void* ptr) {
    auto* idx = static_cast<NativeDominanceIndex*>(ptr);
    int64_t c = static_cast<int64_t>(idx->txs.size());
    if (idx->neg) c += idx->neg->total_events;
    return c;
}
int64_t clsm4_idx_bytes(void* ptr) { return static_cast<NativeDominanceIndex*>(ptr)->total_bytes(); }

void* clsm4_engine_create(const int32_t* cpus, int32_t n_cpus) {
    return static_cast<void*>(new NativeRebalEngine(cpus, n_cpus));
}
void clsm4_engine_shutdown(void* eng_ptr, int32_t drain) {
    static_cast<NativeRebalEngine*>(eng_ptr)->shutdown(drain != 0);
}
void clsm4_engine_destroy(void* eng_ptr) { delete static_cast<NativeRebalEngine*>(eng_ptr); }
void clsm4_engine_set_cancel(void* eng_ptr, int32_t cancel) {
    static_cast<NativeRebalEngine*>(eng_ptr)->set_cancel(cancel != 0);
}

int32_t clsm4_mirror_sync_only(
    void* eng_ptr, int32_t tenant_id, int64_t batch_seq,
    const int64_t* dirty_eids, const int32_t* dirty_rect_offsets, const double* dirty_rects_flat, int32_t n_dirty,
    const int64_t* new_eids, const int32_t* new_term_offsets, const int32_t* new_term_ids, int32_t n_new,
    const int64_t* erased_eids, const int32_t* erased_term_offsets, const int32_t* erased_term_ids, int32_t n_erased) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    std::lock_guard<std::mutex> mlk(eng->mirror_mtx);
    return eng->apply_mirror_batch_locked(
        tenant_id, dirty_eids, dirty_rect_offsets, dirty_rects_flat, n_dirty,
        new_eids, new_term_offsets, new_term_ids, n_new,
        erased_eids, erased_term_offsets, erased_term_ids, n_erased, batch_seq);
}

int32_t clsm4_mirror_gc_watermark(void* eng_ptr, int32_t tenant_id, int64_t safe_seq) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    std::lock_guard<std::mutex> mlk(eng->mirror_mtx);
    return eng->gc_watermark_locked(tenant_id, safe_seq);
}

int64_t clsm4_mirror_sync_batch_and_submit(
    void* eng_ptr, int64_t job_id, int32_t tenant_id, int64_t start_epoch, int64_t batch_seq,
    int32_t budget, int32_t block_size, int32_t retry_num,
    const int64_t* dirty_eids, const int32_t* dirty_rect_offsets, const double* dirty_rects_flat, int32_t n_dirty,
    const int64_t* new_eids, const int32_t* new_term_offsets, const int32_t* new_term_ids, int32_t n_new,
    const int64_t* erased_eids, const int32_t* erased_term_offsets, const int32_t* erased_term_ids, int32_t n_erased,
    const int32_t* cand_term_ids, const int32_t* cand_order_ranks, const double* cand_fq,
    const double* cand_fu, const uint8_t* cand_already_promoted, int32_t n_cands) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    std::unique_ptr<SnapshotJob> job;
    int64_t snap_bytes = 0;

    {
        std::lock_guard<std::mutex> mlk(eng->mirror_mtx);
        int32_t rc = eng->apply_mirror_batch_locked(
            tenant_id, dirty_eids, dirty_rect_offsets, dirty_rects_flat, n_dirty,
            new_eids, new_term_offsets, new_term_ids, n_new,
            erased_eids, erased_term_offsets, erased_term_ids, n_erased, batch_seq);
        if (rc < 0 || eng->cancel_flag.load(std::memory_order_acquire)) return 0;

        const auto& tm = eng->mirrors[tenant_id];
        job = std::make_unique<SnapshotJob>();
        job->job_id = job_id;
        job->tenant_id = tenant_id;
        job->start_epoch = start_epoch;
        job->snap_seq = batch_seq;
        job->budget = budget;
        job->block_size = block_size;
        job->retry_num = retry_num;

        snap_bytes = sizeof(SnapshotJob);
        job->cands.reserve(static_cast<size_t>(n_cands));
        for (int32_t i = 0; i < n_cands; ++i) {
            int32_t tid = cand_term_ids[i];
            auto teit = tm.term_eids.find(tid);
            if (teit == tm.term_eids.end() || teit->second.size() <= 1) continue;

            CandTermSnap cs;
            cs.term_id = tid;
            cs.order_rank = cand_order_ranks[i];
            cs.m_post = static_cast<int32_t>(teit->second.size());
            cs.fq = cand_fq[i];
            cs.fu = cand_fu[i];
            cs.already_promoted = cand_already_promoted[i];
            cs.eids.assign(teit->second.begin(), teit->second.end());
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
        job->snap_bytes = snap_bytes;
        g_snap_mem.add(snap_bytes);

        {
            std::lock_guard<std::mutex> qlk(eng->q_mtx);
            eng->pending_jobs.push_back(std::move(job));
        }
    }
    eng->q_cv.notify_one();
    return snap_bytes;
}

int32_t clsm4_mirror_contains_eid(void* eng_ptr, int32_t tenant_id, int64_t eid) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    std::lock_guard<std::mutex> mlk(eng->mirror_mtx);
    auto mit = eng->mirrors.find(tenant_id);
    if (mit == eng->mirrors.end()) return 0;
    const auto& tm = mit->second;
    if (tm.eid_rects.find(eid) != tm.eid_rects.end()) return 1;
    for (const auto& kv : tm.term_eids) {
        if (kv.second.find(eid) != kv.second.end()) return 2;
    }
    return 0;
}

void clsm4_mirror_stats(void* eng_ptr, int32_t tenant_id,
                        int64_t* out_eid_rects, int64_t* out_term_keys,
                        int64_t* out_posting_elems, int64_t* out_tombstones,
                        int64_t* out_eid_seqs, int64_t* out_gc_wm,
                        int64_t* out_late_rejected) {
    auto* eng = static_cast<NativeRebalEngine*>(eng_ptr);
    std::lock_guard<std::mutex> mlk(eng->mirror_mtx);
    auto mit = eng->mirrors.find(tenant_id);
    if (mit == eng->mirrors.end()) {
        *out_eid_rects = *out_term_keys = *out_posting_elems = 0;
        *out_tombstones = *out_eid_seqs = *out_gc_wm = *out_late_rejected = 0;
        return;
    }
    const auto& tm = mit->second;
    *out_eid_rects = static_cast<int64_t>(tm.eid_rects.size());
    *out_term_keys = static_cast<int64_t>(tm.term_eids.size());
    *out_posting_elems = tm.total_posting_elems;
    *out_tombstones = static_cast<int64_t>(tm.erased_eids_seq.size());
    *out_eid_seqs = static_cast<int64_t>(tm.eid_last_seq.size());
    *out_gc_wm = tm.gc_watermark_seq;
    *out_late_rejected = tm.late_batches_rejected;
}

void* clsm4_engine_wait_completed(void* eng_ptr, int32_t timeout_ms) {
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

void clsm4_comp_meta(void* comp_ptr,
                     int64_t* job_id, int32_t* tenant_id, int64_t* start_epoch,
                     int64_t* snap_seq, int32_t* budget, int32_t* retry_num,
                     uint8_t* cancelled, double* wall_ms, double* cpu_ms,
                     int64_t* transient_events, int64_t* transient_bytes,
                     int32_t* n_chosen, int32_t* n_built) {
    auto* c = static_cast<CompletedJob*>(comp_ptr);
    *job_id = c->job_id;
    *tenant_id = c->tenant_id;
    *start_epoch = c->start_epoch;
    *snap_seq = c->snap_seq;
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

void clsm4_comp_extract(void* comp_ptr,
                        int32_t* out_chosen_tids,
                        int32_t* out_built_tids,
                        void** out_built_ptrs) {
    auto* c = static_cast<CompletedJob*>(comp_ptr);
    for (size_t i = 0; i < c->chosen_term_ids.size(); ++i) out_chosen_tids[i] = c->chosen_term_ids[i];
    for (size_t i = 0; i < c->built_handles.size(); ++i) {
        out_built_tids[i] = c->built_handles[i].term_id;
        out_built_ptrs[i] = static_cast<void*>(c->built_handles[i].idx);
        c->built_handles[i].idx = nullptr;
    }
}

void clsm4_comp_destroy(void* comp_ptr) { delete static_cast<CompletedJob*>(comp_ptr); }

}  // extern "C"
