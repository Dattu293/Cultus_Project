#ifndef ALLOCATOR_HPP
#define ALLOCATOR_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

template <size_t BlockSize, size_t BlockCount>
class LockFreeMemoryPool {
public:
    struct alignas(64) Node {
        std::atomic<Node*> next;
        alignas(64) std::byte storage[BlockSize < sizeof(void*) ? sizeof(void*) : BlockSize];
    };

private:
    Node* arena;
    alignas(64) std::atomic<Node*> head;

public:
    LockFreeMemoryPool() {
        arena = new Node[BlockCount];
        for (size_t i = 0; i < BlockCount - 1; ++i) {
            arena[i].next.store(&arena[i + 1], std::memory_order_relaxed);
        }
        arena[BlockCount - 1].next.store(nullptr, std::memory_order_relaxed);
        head.store(&arena[0], std::memory_order_relaxed);
    }

    ~LockFreeMemoryPool() {
        delete[] arena;
    }

    LockFreeMemoryPool(const LockFreeMemoryPool&) = delete;
    LockFreeMemoryPool& operator=(const LockFreeMemoryPool&) = delete;

    void* allocate() noexcept {
        Node* oldHead = head.load(std::memory_order_acquire);
        while (oldHead != nullptr) {
            Node* nextNode = oldHead->next.load(std::memory_order_relaxed);
            if (head.compare_exchange_weak(oldHead, nextNode,
                                           std::memory_order_release,
                                           std::memory_order_acquire)) {
                return static_cast<void*>(oldHead->storage);
            }
        }
        return nullptr;
    }

    void deallocate(void* ptr) noexcept {
        if (!ptr) return;
        Node* node = reinterpret_cast<Node*>(static_cast<std::byte*>(ptr) - offsetof(Node, storage));
        Node* oldHead = head.load(std::memory_order_relaxed);
        do {
            node->next.store(oldHead, std::memory_order_relaxed);
        } while (!head.compare_exchange_weak(oldHead, node,
                                             std::memory_order_release,
                                             std::memory_order_relaxed));
    }

    constexpr size_t block_size() const noexcept { return BlockSize; }
    constexpr size_t capacity() const noexcept { return BlockCount; }
};

template <size_t BlockSize, size_t BlockCount>
class MutexMemoryPool {
public:
    struct alignas(64) Node {
        Node* next;
        alignas(64) std::byte storage[BlockSize < sizeof(void*) ? sizeof(void*) : BlockSize];
    };

private:
    Node* arena;
    Node* freeList;
    alignas(64) mutable std::mutex mtx;

public:
    MutexMemoryPool() {
        arena = new Node[BlockCount];
        for (size_t i = 0; i < BlockCount - 1; ++i) {
            arena[i].next = &arena[i + 1];
        }
        arena[BlockCount - 1].next = nullptr;
        freeList = &arena[0];
    }

    ~MutexMemoryPool() {
        delete[] arena;
    }

    MutexMemoryPool(const MutexMemoryPool&) = delete;
    MutexMemoryPool& operator=(const MutexMemoryPool&) = delete;

    void* allocate() noexcept {
        std::lock_guard<std::mutex> lock(mtx);
        if (!freeList) return nullptr;
        Node* node = freeList;
        freeList = freeList->next;
        return static_cast<void*>(node->storage);
    }

    void deallocate(void* ptr) noexcept {
        if (!ptr) return;
        Node* node = reinterpret_cast<Node*>(static_cast<std::byte*>(ptr) - offsetof(Node, storage));
        std::lock_guard<std::mutex> lock(mtx);
        node->next = freeList;
        freeList = node;
    }
};

#endif
