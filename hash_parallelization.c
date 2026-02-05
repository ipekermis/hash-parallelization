#include "hash_parallelization_v3.h"

/*
 * CMPE322 Project-2: Hash Parallelization
 *
 * IMPORTANT: Do NOT edit the provided header file.
 *
 * This file implements ONLY the required functions:
 *   - array_allocation()
 *   - array_deallocation()
 *   - sequential_h_1()
 *   - parallel_h_1()
 *   - parallel_h_2()
 *   - speedup_comparison_h_1()
 *
 * Notes:
 * - entry_list[i].value must be set by the caller after array_allocation().
 * - Timestamps are written with clock() at the moment an entry is placed.
 * - Helper functions are static (not exported).
 */

typedef struct {
    int start_idx; // inclusive
    int end_idx;   // exclusive
} thread_args_t;

static inline int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}


static inline int idx_h1(int value, int c) {
    int idx = (value + c) % n;
    if (idx < 0) idx += n;
    return idx;
}

static inline int idx_h2_par(int value, int c, int rand_val, int cnt) {
    // ((value + c) mod k) + ((rand_val + cnt) mod (n/k)) * (n/k)
    int base = (value + c) % k;
    if (base < 0) base += k;

    int step = n / k;                 // step == n/k
    int off  = (rand_val + cnt) % step;
    if (off < 0) off += step;

    return base + off * k;
}

static void clear_hash_array(void) {
    for (int i = 0; i < n; i++) hash_array[i] = NULL;
}

static int acquire_locks_try(const int *indices, int count) {
    for (int i = 0; i < count; i++) {
        int idx = indices[i];
        if (pthread_mutex_trylock(&lock_list[idx]) != 0) {
            for (int j = 0; j < i; j++) {
                pthread_mutex_unlock(&lock_list[indices[j]]);
            }
            return -1;
        }
    }
    return 0;
}

static void release_locks(const int *indices, int count) {
    for (int i = 0; i < count; i++) {
        pthread_mutex_unlock(&lock_list[indices[i]]);
    }
}

/* ============================
 * Memory management
 * ============================ */

int array_allocation() {
    // Hash array
    hash_array = (struct entry_struct **)malloc((size_t)n * sizeof(struct entry_struct *));
    if (!hash_array) return -1;
    for (int i = 0; i < n; i++) hash_array[i] = NULL;

    // Entries
    entry_list = (struct entry_struct *)malloc((size_t)m * sizeof(struct entry_struct));
    if (!entry_list) {
        free(hash_array);
        hash_array = NULL;
        return -1;
    }
    for (int i = 0; i < m; i++) {
        entry_list[i].value = 0;
        entry_list[i].timestamp = 0;
    }

    // Locks
    lock_list = (pthread_mutex_t *)malloc((size_t)n * sizeof(pthread_mutex_t));
    if (!lock_list) {
        free(entry_list);
        free(hash_array);
        entry_list = NULL;
        hash_array = NULL;
        return -1;
    }

    for (int i = 0; i < n; i++) {
        if (pthread_mutex_init(&lock_list[i], NULL) != 0) {
            for (int j = 0; j < i; j++) pthread_mutex_destroy(&lock_list[j]);
            free(lock_list);
            free(entry_list);
            free(hash_array);
            lock_list = NULL;
            entry_list = NULL;
            hash_array = NULL;
            return -1;
        }
    }

    return 0;
}

int array_deallocation() {
    if (lock_list) {
        for (int i = 0; i < n; i++) pthread_mutex_destroy(&lock_list[i]);
        free(lock_list);
        lock_list = NULL;
    }
    if (hash_array) {
        free(hash_array);
        hash_array = NULL;
    }
    if (entry_list) {
        free(entry_list);
        entry_list = NULL;
    }
    return 0;
}

/* ============================
 * Sequential h1
 * ============================ */

int sequential_h_1() {
    for (int e = 0; e < m; e++) {
        int value = entry_list[e].value;
        int c = 0;

        while (1) {
            int idx = idx_h1(value, c);
            if (hash_array[idx] == NULL) {
                hash_array[idx] = &entry_list[e];
                entry_list[e].timestamp = now_ns();
                break;
            }
            c++;
        }
    }
    return 0;
}

/* ============================
 * Parallel h1
 * ============================ */

static void *worker_h1(void *arg) {
    thread_args_t *a = (thread_args_t *)arg;

    for (int e = a->start_idx; e < a->end_idx; e++) {
        int value = entry_list[e].value;
        int c = 0;

        while (1) {
            int idx = idx_h1(value, c);

            // optimistic check + trylock
            if (hash_array[idx] == NULL) {
                if (pthread_mutex_trylock(&lock_list[idx]) != 0) {
                    c++;
                    continue;
                }

                // double-check under the lock
                if (hash_array[idx] == NULL) {
                    hash_array[idx] = &entry_list[e];
                    entry_list[e].timestamp = now_ns();
                    pthread_mutex_unlock(&lock_list[idx]);
                    break;
                }

                pthread_mutex_unlock(&lock_list[idx]);
            }

            c++;
        }
    }

    return NULL;
}

int parallel_h_1() {
    pthread_t *threads = (pthread_t *)malloc((size_t)t * sizeof(pthread_t));
    thread_args_t *args = (thread_args_t *)malloc((size_t)t * sizeof(thread_args_t));
    if (!threads || !args) {
        free(threads);
        free(args);
        return -1;
    }

    // project assumption: m is divisible by t
    int chunk = m / t;

    for (int i = 0; i < t; i++) {
        args[i].start_idx = i * chunk;
        args[i].end_idx   = (i + 1) * chunk;

        if (pthread_create(&threads[i], NULL, worker_h1, &args[i]) != 0) {
            for (int j = 0; j < i; j++) pthread_join(threads[j], NULL);
            free(threads);
            free(args);
            return -1;
        }
    }

    for (int i = 0; i < t; i++) pthread_join(threads[i], NULL);

    free(threads);
    free(args);
    return 0;
}

/* ============================
 * Parallel h2
 * ============================ */

static void *worker_h2(void *arg) {
    thread_args_t *a = (thread_args_t *)arg;

    int step = n / k;      // number of windows = n/k
    int lock_count = step; // acquire one lock per window

    int *indices = (int *)malloc((size_t)lock_count * sizeof(int));
    if (!indices) return NULL;

    for (int e = a->start_idx; e < a->end_idx; e++) {
        int value = entry_list[e].value;
        int c = 0;

        while (1) {
            int rand_val = get_random_val();

            // Build lock order for this attempt
            for (int cnt = 0; cnt < lock_count; cnt++) {
                indices[cnt] = idx_h2_par(value, c, rand_val, cnt);
            }

            // Phase-1: Try acquire all locks, otherwise release and restart (no c++)
            if (acquire_locks_try(indices, lock_count) != 0) {
                continue;
            }

            // Phase-2: Look for an empty slot under the locks
            int placed = 0;
            for (int cnt = 0; cnt < lock_count; cnt++) {
                int idx = indices[cnt];
                if (hash_array[idx] == NULL) {
                    hash_array[idx] = &entry_list[e];
                    entry_list[e].timestamp = now_ns();
                    placed = 1;
                    break;
                }
            }

            // Release all locks
            release_locks(indices, lock_count);

            if (placed) break;

            // No slot -> increase c and retry
            c++;
        }
    }

    free(indices);
    return NULL;
}

int parallel_h_2() {
    if (k <= 0 || n <= 0) return -1;
    if (n % k != 0) return -1;

    pthread_t *threads = (pthread_t *)malloc((size_t)t * sizeof(pthread_t));
    thread_args_t *args = (thread_args_t *)malloc((size_t)t * sizeof(thread_args_t));
    if (!threads || !args) {
        free(threads);
        free(args);
        return -1;
    }

    int chunk = m / t;

    for (int i = 0; i < t; i++) {
        args[i].start_idx = i * chunk;
        args[i].end_idx   = (i + 1) * chunk;

        if (pthread_create(&threads[i], NULL, worker_h2, &args[i]) != 0) {
            for (int j = 0; j < i; j++) pthread_join(threads[j], NULL);
            free(threads);
            free(args);
            return -1;
        }
    }

    for (int i = 0; i < t; i++) pthread_join(threads[i], NULL);

    free(threads);
    free(args);
    return 0;
}

/* ============================
 * Speedup comparison for h1
 * ============================ */

int speedup_comparison_h_1() {
    struct timespec start_seq, end_seq;
    struct timespec start_par, end_par;

    /* Sequential measurement */
    clear_hash_array();
    clock_gettime(CLOCK_MONOTONIC, &start_seq);
    sequential_h_1();
    clock_gettime(CLOCK_MONOTONIC, &end_seq);

    /* Parallel measurement */
    clear_hash_array();
    clock_gettime(CLOCK_MONOTONIC, &start_par);
    parallel_h_1();
    clock_gettime(CLOCK_MONOTONIC, &end_par);

    /* Convert to nanoseconds */
    double seq_time =
        (end_seq.tv_sec - start_seq.tv_sec) * 1e9 +
        (end_seq.tv_nsec - start_seq.tv_nsec);

    double par_time =
        (end_par.tv_sec - start_par.tv_sec) * 1e9 +
        (end_par.tv_nsec - start_par.tv_nsec);

    if (par_time <= 0.0)
        h_1_speedup = 0.0;
    else
        h_1_speedup = seq_time / par_time;

    return 0;
}


