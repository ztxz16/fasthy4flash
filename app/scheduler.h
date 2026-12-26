#pragma once
#include "fasthy4flash.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace hy {
// A client owns a slot until it finishes streaming. Only the elected thread
// enters the engine. Slow sockets and samplers stay outside the critical path.
class Scheduler {
    struct Ticket {
        int slot, token;
        float *logits;
        bool done = false;
        int result = -1;
        std::exception_ptr error{};
    };
    Engine &engine;
    int limit;
    Stats initial;
    std::mutex mutex;
    std::condition_variable cv;
    bool occupied[8]{};
    int active = 0, waiting = 0;
    std::atomic<int> entering{0};
    Ticket *pending[8]{};

    void flush() {
        int slots[8], tokens[8], out[8];
        float *logits[8];
        for (int i = 0; i < waiting; ++i) {
            slots[i] = pending[i]->slot;
            tokens[i] = pending[i]->token;
            logits[i] = pending[i]->logits;
        }
        try {
            engine.decode(slots, tokens, waiting, out, logits);
            for (int i = 0; i < waiting; ++i)
                pending[i]->result = out[i];
        } catch (...) {
            for (int i = 0; i < waiting; ++i)
                pending[i]->error = std::current_exception();
        }
        for (int i = 0; i < waiting; ++i)
            pending[i]->done = true;
        waiting = 0;
        cv.notify_all();
    }

  public:
    Scheduler(Engine &e, int n) : engine(e), limit(n), initial(e.stats()) {}
    template <class Sample> void snapshot(Sample &sample, const Options &o) {
        sample.capacity = o.context * limit;
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock)
            return;
        Stats t = engine.stats();
        sample.active = sample.retained = 0;
        for (int i = 0; i < limit; ++i) {
            engine.select(i);
            if (occupied[i])
                sample.active += engine.size();
            else if (o.history)
                sample.retained += engine.size();
        }
        engine.select(0);
        sample.proposed = t.draft - initial.draft;
        sample.accepted = t.accepted - initial.accepted;
        if (o.graph && limit > 1)
            sample.batchReplays = t.batches - initial.batches;
        if (t.lastBatch && (t.batches != initial.batches || t.draft != initial.draft))
            sample.lastBatch = t.lastBatch;
        if (o.exchange || o.ssdCache > 0) {
            sample.expertHits = t.hits - initial.hits;
            sample.expertLookups = t.lookups - initial.lookups;
        }
    }
    struct Lease {
        Scheduler &owner;
        int id;
        explicit Lease(Scheduler &s) : owner(s) {
            // Signal admission before locking. Otherwise a running request
            // can repeatedly reacquire the lock and starve new prefills.
            ++owner.entering;
            std::lock_guard lock(owner.mutex);
            --owner.entering;
            for (id = 0; id < owner.limit; ++id)
                if (!owner.occupied[id]) {
                    owner.occupied[id] = true;
                    ++owner.active;
                    return;
                }
            throw std::runtime_error("No free sequence slot");
        }
        Lease(const Lease &) = delete;
        ~Lease() {
            std::lock_guard lock(owner.mutex);
            owner.occupied[id] = false;
            --owner.active;
            owner.cv.notify_all();
        }
        template <class Fn> auto exclusive(Fn fn) {
            std::lock_guard lock(owner.mutex);
            owner.engine.select(id);
            return fn(owner.engine);
        }
        int decode(int token, float *logits) {
            std::unique_lock lock(owner.mutex);
            if (owner.limit == 1)
                return owner.engine.append(&token, 1, logits);
            Ticket ticket{id, token, logits};
            owner.pending[owner.waiting++] = &ticket;
            if (owner.waiting == 1) {
                owner.cv.wait_for(lock, std::chrono::milliseconds(1),
                                  [&] { return !owner.entering && owner.waiting == owner.active; });
                owner.flush();
            } else {
                owner.cv.notify_all();
                owner.cv.wait(lock, [&] { return ticket.done; });
            }
            if (ticket.error)
                std::rethrow_exception(ticket.error);
            return ticket.result;
        }
    };
};
} // namespace hy
