#pragma once
#include <array>
#include <stddef.h>
#include <atomic>
#include <vector>
// A session is scoped to one immutable volume. OMP assigns each chunk its
// own slot so workers may be scheduled in any order between scalar probes.
namespace probes {
struct Entry {
  std::vector<double> wavelet;
  std::array<uint8_t,17> condition{};
  double max_abs=0;
};
extern std::vector<Entry> entries;
extern thread_local size_t index;
extern std::atomic<size_t> hits;
}
