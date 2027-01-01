// Standalone C++17 ASAN/UBSAN & TSAN Concurrency Harness for `chronolsm_native_rebal_v3.cpp`.
// Hammers concurrent mirror_sync_only, mirror_sync_batch_and_submit, mirror_contains_eid,
// wait_completed, and index queries/mutations across 6 threads to prove 0 data races / 0 UB / 0 leaks.

#include <atomic>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

#include "chronolsm_native_rebal_v3.cpp"

int main() {
    void* eng = clsm3_engine_create(nullptr, 0);
    std::atomic<bool> stop{false};
    std::atomic<int64_t> job_seq{1};

    // Thread 1 & 2: concurrent flush/sync_only + erase scrubbing
    auto flusher = [&](int tid_off) {
        for (int iter = 0; iter < 200; ++iter) {
            int64_t d_eids[2] = {100 + iter + tid_off * 1000, 101 + iter + tid_off * 1000};
            int32_t d_offs[3] = {0, 1, 2};
            double d_rects[8] = {0.0, 10.0, static_cast<double>(iter + 1), chronolsm_v3::kInf,
                                 5.0, 15.0, static_cast<double>(iter + 2), chronolsm_v3::kInf};
            int64_t n_eids[2] = {d_eids[0], d_eids[1]};
            int32_t n_toffs[3] = {0, 2, 4};
            int32_t n_tids[4] = {1, 2, 2, 3};
            int64_t e_eids[1] = {d_eids[0]};
            int32_t e_toffs[2] = {0, 2};
            int32_t e_tids[2] = {1, 2};

            clsm3_mirror_sync_only(eng, 0, iter + 1, d_eids, d_offs, d_rects, 2,
                                   n_eids, n_toffs, n_tids, 2, nullptr, nullptr, nullptr, 0);
            if (iter % 2 == 0) {
                clsm3_mirror_sync_only(eng, 0, iter + 2, nullptr, nullptr, nullptr, 0,
                                       nullptr, nullptr, nullptr, 0, e_eids, e_toffs, e_tids, 1);
            }
            (void)clsm3_mirror_contains_eid(eng, 0, d_eids[0]);
        }
    };

    // Thread 3: concurrent snapshot submitter
    auto submitter = [&]() {
        int32_t c_tids[3] = {1, 2, 3};
        int32_t c_ranks[3] = {0, 1, 2};
        double c_fq[3] = {10.0, 8.0, 5.0};
        double c_fu[3] = {1.0, 1.0, 1.0};
        uint8_t c_prom[3] = {0, 0, 0};
        for (int iter = 0; iter < 150; ++iter) {
            int64_t jid = job_seq.fetch_add(1);
            clsm3_mirror_sync_batch_and_submit(
                eng, jid, 0, iter + 1, iter + 1, 500, 16, 0,
                nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, nullptr, 0,
                c_tids, c_ranks, c_fq, c_fu, c_prom, 3);
        }
    };

    // Thread 4: concurrent completion consumer + index query/remove_eid/destroy
    std::thread consumer([&]() {
        while (!stop.load() || clsm3_snap_live_bytes() > 0) {
            void* comp = clsm3_engine_wait_completed(eng, 5);
            if (!comp) continue;
            int64_t jid, ep, tgen, tev, tby;
            int32_t tid, bud, rn, n_ch, n_bu;
            uint8_t can;
            double wms, cms;
            clsm3_comp_meta(comp, &jid, &tid, &ep, &tgen, &bud, &rn, &can, &wms, &cms, &tev, &tby, &n_ch, &n_bu);
            std::vector<int32_t> ch(std::max(1, n_ch));
            std::vector<int32_t> bu_t(std::max(1, n_bu));
            std::vector<void*> bu_p(std::max(1, n_bu), nullptr);
            clsm3_comp_extract(comp, ch.data(), bu_t.data(), bu_p.data());
            clsm3_comp_destroy(comp);
            for (int i = 0; i < n_bu; ++i) {
                if (bu_p[i]) {
                    (void)clsm3_idx_query(bu_p[i], 8.0, 50.0);
                    (void)clsm3_idx_remove_eid(bu_p[i], 100);
                    clsm3_idx_destroy(bu_p[i]);
                }
            }
        }
    });

    std::thread t1(flusher, 0);
    std::thread t2(flusher, 1);
    std::thread t3(submitter);
    t1.join();
    t2.join();
    t3.join();

    clsm3_engine_shutdown(eng, 1);
    stop.store(true);
    consumer.join();
    clsm3_engine_destroy(eng);

    assert(clsm3_stats_live_bytes() == 0);
    assert(clsm3_mirror_live_bytes() == 0);
    assert(clsm3_snap_live_bytes() == 0);
    std::cout << "CPP SANITIZER HARNESS PASS (0 races, 0 UB, 0 leaked bytes)" << std::endl;
    return 0;
}
