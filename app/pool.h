#pragma once
#include <cstddef>
namespace hy::pool {
void seal(int megabytes);
size_t committed();
size_t peak();
bool owns(const void *p);
} // namespace hy::pool
