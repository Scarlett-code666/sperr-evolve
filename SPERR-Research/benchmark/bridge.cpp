#include <cstdlib>
extern "C" void rd_free(void* p) { std::free(p); }
