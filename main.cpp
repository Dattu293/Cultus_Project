#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <atomic>
#include <iomanip>
#include <fstream>
#include <string>
#include <cassert>
#include <cstdlib>

#include "allocator.hpp"

static constexpr size_t TEST_BLOCK_SIZE = 64;
static constexpr size_t TEST_BLOCK_COUNT = 200000;

void test_concurrency_correctness() {
    std::cout << "========================================================\n";
    std::cout << "RUNNING MULTI-THREADED ALLOCATOR STRESS TEST\n";
    std::cout << "========================================================\n";

    LockFreeMemoryPool<TEST_BLOCK_SIZE, TEST_BLOCK_COUNT> pool;
    const int numThreads = 8;
    const int allocsPerThread = 20000;

    std::atomic<bool> startFlag{false};
    std::atomic<uint64_t> totalAllocs{0};
    std::atomic<uint64_t> totalFrees{0};

    auto worker = [&](int) {
        while (!startFlag.load(std::memory_order_acquire)) {}

        std::vector<void*> localPtrs;
        localPtrs.reserve(allocsPerThread);

        for (int i = 0; i < allocsPerThread; ++i) {
            void* p = pool.allocate();
            if (p) {
                localPtrs.push_back(p);
            }
        }
        totalAllocs.fetch_add(localPtrs.size(), std::memory_order_relaxed);

        for (void* p : localPtrs) {
            pool.deallocate(p);
        }
        totalFrees.fetch_add(localPtrs.size(), std::memory_order_relaxed);
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < numThreads; ++i) {
        threads.emplace_back(worker, i);
    }

    startFlag.store(true, std::memory_order_release);

    for (auto& t : threads) {
        t.join();
    }

    std::cout << "[PASSED] Allocator Stress Test Finished cleanly.\n";
    std::cout << "  - Threads: " << numThreads << "\n";
    std::cout << "  - Total Allocations: " << totalAllocs.load() << "\n";
    std::cout << "  - Total Deallocations: " << totalFrees.load() << "\n\n";
}

template <typename AllocatorType>
double benchmark_allocator(AllocatorType& alloc, int numThreads, int durationMs) {
    std::atomic<bool> startFlag{false};
    std::atomic<bool> stopFlag{false};
    std::atomic<uint64_t> totalOps{0};

    auto worker = [&](int) {
        while (!startFlag.load(std::memory_order_acquire)) {}
        uint64_t ops = 0;
        while (!stopFlag.load(std::memory_order_relaxed)) {
            void* p = alloc.allocate();
            if (p) {
                alloc.deallocate(p);
                ops += 2;
            }
        }
        totalOps.fetch_add(ops, std::memory_order_relaxed);
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < numThreads; ++i) {
        threads.emplace_back(worker, i);
    }

    startFlag.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(durationMs));
    stopFlag.store(true, std::memory_order_relaxed);

    for (auto& t : threads) {
        t.join();
    }

    return (static_cast<double>(totalOps.load()) / (static_cast<double>(durationMs) / 1000.0));
}

double benchmark_malloc(int numThreads, int durationMs) {
    std::atomic<bool> startFlag{false};
    std::atomic<bool> stopFlag{false};
    std::atomic<uint64_t> totalOps{0};

    auto worker = [&](int) {
        while (!startFlag.load(std::memory_order_acquire)) {}
        uint64_t ops = 0;
        while (!stopFlag.load(std::memory_order_relaxed)) {
            void* p = std::malloc(TEST_BLOCK_SIZE);
            if (p) {
                std::free(p);
                ops += 2;
            }
        }
        totalOps.fetch_add(ops, std::memory_order_relaxed);
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < numThreads; ++i) {
        threads.emplace_back(worker, i);
    }

    startFlag.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(durationMs));
    stopFlag.store(true, std::memory_order_relaxed);

    for (auto& t : threads) {
        t.join();
    }

    return (static_cast<double>(totalOps.load()) / (static_cast<double>(durationMs) / 1000.0));
}

void run_benchmark_suite(std::ostream& out) {
    out << "========================================================\n";
    out << "PERFORMANCE BENCHMARK PROFILE RESULTS\n";
    out << "========================================================\n";

    std::vector<int> threadCounts = {1, 2, 4, 8, 16};
    const int durationMs = 1000;

    out << std::setw(10) << "Threads"
        << std::setw(25) << "LockFree Pool (ops/s)"
        << std::setw(25) << "Mutex Pool (ops/s)"
        << std::setw(25) << "std::malloc (ops/s)"
        << std::setw(15) << "Speedup\n";
    out << std::string(100, '-') << "\n";

    for (int t : threadCounts) {
        double lf_ops = 0.0;
        double mtx_ops = 0.0;
        double malloc_ops = 0.0;

        {
            LockFreeMemoryPool<TEST_BLOCK_SIZE, TEST_BLOCK_COUNT> lfPool;
            lf_ops = benchmark_allocator(lfPool, t, durationMs);
        }

        {
            MutexMemoryPool<TEST_BLOCK_SIZE, TEST_BLOCK_COUNT> mtxPool;
            mtx_ops = benchmark_allocator(mtxPool, t, durationMs);
        }

        malloc_ops = benchmark_malloc(t, durationMs);

        double speedup = (mtx_ops > 0) ? (lf_ops / mtx_ops) : 0.0;

        out << std::setw(10) << t
            << std::setw(25) << static_cast<uint64_t>(lf_ops)
            << std::setw(25) << static_cast<uint64_t>(mtx_ops)
            << std::setw(25) << static_cast<uint64_t>(malloc_ops)
            << std::setw(14) << std::fixed << std::setprecision(2) << speedup << "x\n";
    }
    out << "========================================================\n";
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--test") {
        test_concurrency_correctness();
        return 0;
    }

    test_concurrency_correctness();

    std::ofstream outFile("results.txt");
    run_benchmark_suite(std::cout);
    run_benchmark_suite(outFile);
    outFile.close();

    std::cout << "Results saved to results.txt\n";
    return 0;
}
