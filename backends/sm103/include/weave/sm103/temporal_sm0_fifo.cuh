#pragma once

#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/scheduler_formula.cuh>

namespace weave {
namespace sm103 {

// Head phase: V_head tiles are pulled cooperatively before the main GEMM sweep.
// The boundary is closed, so the first non-head task is always head_tasks.
SM103_HD int v_head_tasks(int v_head, int total_tasks) {
    if (v_head <= 0 || total_tasks <= 0) return 0;
    return v_head < total_tasks ? v_head : total_tasks;
}

SM103_HD bool v_head_done(int completed, int v_head, int total_tasks) {
    return completed >= v_head_tasks(v_head, total_tasks);
}

SM103_HD int v_head_exit_task(int v_head, int total_tasks) {
    return v_head_tasks(v_head, total_tasks);
}

// Fine-grained readiness: GEMM1 may start after ready_group rows, without the
// whole expert being resident. The returned row count is always a group
// multiple until the expert is fully pulled.
SM103_HD int ready_groups(int m, int group) {
    if (m <= 0 || group <= 0) return 0;
    return (m + group - 1) / group;
}

SM103_HD int gemm1_ready_rows(int m, int rows_ready, int group) {
    if (m <= 0 || rows_ready <= 0 || group <= 0) return 0;
    if (rows_ready >= m) return m;
    if (rows_ready < group) return 0;
    return (rows_ready / group) * group;
}

// SM0 dynamic global FIFO: the comm warps push ready tile ids and worker CTAs
// pop them. The id set is exactly the FormulaScheduler task set.
struct Sm0FifoScheduler {
    int* slots;
    int* head;
    int* tail;
    int capacity;

    SM103_HD int load(const int* ptr) const {
#if defined(__CUDACC__)
        return atomicAdd(const_cast<int*>(ptr), 0);
#else
        return *const_cast<volatile const int*>(ptr);
#endif
    }

    SM103_HD bool push(int task) const {
        for (int spin = 0; spin < 64; ++spin) {
            int h = load(head);
            int t = load(tail);
            if (h - t >= capacity) return false;
            slots[h % capacity] = task;
            sm103_fence();
            if (sm103_cas(head, h, h + 1)) return true;
        }
        return false;
    }

    SM103_HD bool pop(int* task) const {
        for (int spin = 0; spin < 64; ++spin) {
            int t = load(tail);
            int h = load(head);
            if (t == h) return false;
            *task = slots[t % capacity];
            sm103_fence();
            if (sm103_cas(tail, t, t + 1)) return true;
        }
        return false;
    }
};

// Publish tasks [start, total) into the FIFO. The head prefix is executed by the
// static head phase and must not be enqueued twice.
SM103_HD int sm0_fill_from_formula(const int* m_e, int n_experts, int start, int* slots,
                                   int* head, int* tail, int capacity) {
    *head = 0;
    *tail = 0;
    Sm0FifoScheduler fifo{slots, head, tail, capacity};
    int total = formula_task_count(m_e, n_experts);
    int pushed = 0;
    for (int task = start; task < total; ++task) {
        if (!fifo.push(task)) break;
        ++pushed;
    }
    return pushed;
}

SM103_HD int sm0_drain(Sm0FifoScheduler& fifo, int* out, int max) {
    int count = 0;
    int task = 0;
    while (count < max && fifo.pop(&task)) {
        out[count++] = task;
    }
    return count;
}

SM103_HD int sm0_task_rows(const int* m_e, int n_experts, int task) {
    int expert = 0;
    int tile = 0;
    if (!formula_task_at(m_e, n_experts, task, &expert, &tile)) return 0;
    int m = m_e[expert];
    int block_m = gemm1_profile_for_m(m).block_m;
    int rows = m - tile * block_m;
    return rows > block_m ? block_m : rows;
}

// FIFO workers take the next ready tile, which is round-robin over equally fast
// workers. Contiguous static ownership is the baseline it must beat.
SM103_HD long long sm0_makespan_dynamic(const int* m_e, int n_experts, int workers) {
    if (workers <= 0 || workers > 64) return -1;
    long long load[64] = {0};
    int total = formula_task_count(m_e, n_experts);
    for (int task = 0; task < total; ++task) {
        load[task % workers] += sm0_task_rows(m_e, n_experts, task);
    }
    long long worst = 0;
    for (int w = 0; w < workers; ++w) {
        if (load[w] > worst) worst = load[w];
    }
    return worst;
}

// Static baseline: experts are split into contiguous worker groups, the usual
// per-expert static assignment. A hot expert lands entirely on one worker.
SM103_HD long long sm0_makespan_static(const int* m_e, int n_experts, int workers) {
    if (workers <= 0 || workers > 64) return -1;
    int base = n_experts / workers;
    int extra = n_experts % workers;
    int expert = 0;
    long long worst = 0;
    for (int w = 0; w < workers; ++w) {
        int count = base + (w < extra ? 1 : 0);
        long long load = 0;
        for (int i = 0; i < count && expert < n_experts; ++i) {
            load += m_e[expert++];
        }
        if (load > worst) worst = load;
    }
    return worst;
}

}  // namespace sm103
}  // namespace weave