#pragma once
#include <fastllm_runtime/adaptive_draft.h>
#include <algorithm>
#include <array>

namespace hy {
// Per-sequence DFly controller. Proposals are computed in one pass, then
// the verifier runs only on the useful prefix. No additional graph capture
// or heap storage is needed when the width changes.
class DraftWindow {
    flrt::draft::AdaptiveDraftWindow<7, 1> window;
    std::array<float, 7> peaks{};
    int rejected = 0, skip = 0;

  public:
    static constexpr int Short = 3;

    int graph(int depth, int limit) {
        if (limit <= 1)
            return 0;
        if (skip) {
            --skip;
            return 0;
        }
        return limit <= Short + 1 || rejected >= 2 ? std::min(Short, depth) : depth;
    }

    int prefix(int depth, int attempted, const float *confidence, bool hybrid) {
        if (!attempted)
            return 0;
        flrt::draft::WindowPolicy calibration;
        calibration.initialSlope = hybrid ? 0.36 : 0.08;
        calibration.residualLimit = 0.10;
        // Reset preserves the fit while the execution shape stays the same.
        window.Reset(depth, 1, calibration);
        int certain = 0, available = 0;
        for (; available < attempted && confidence[available] >= .65f; ++available) {
            peaks[available] = confidence[available];
            if (available == certain && peaks[available] >= .92f)
                ++certain;
        }
        int width = window.BlockWidth(1, available, [&](int, int i) { return peaks[i]; });
        return std::max(width, certain);
    }

    void observe(int attempted, int proposed, int accepted, double elapsedMs) {
        if (!attempted)
            return;
        if (proposed) {
            window.ObservePrefix(peaks, proposed, accepted);
            window.ObserveTime(proposed, elapsedMs);
        }
        // Repeated failure to advance: try the short graph first, then
        // ordinary decoding. Retry after two steps, restoring the full
        // width once a proposal has been accepted.
        if (accepted)
            rejected = 0;
        else if (rejected < 3)
            ++rejected;
        else
            skip = 2;
    }
};
} // namespace hy
