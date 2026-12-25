#pragma once
#include "weights.h"

namespace hy {
struct Work {
    int length, steps, runs;
    const char *dump;
    const int *ids;
};
using Iterate = int (*)(const char *, Store *, const Options *, const Work *);
} // namespace hy
