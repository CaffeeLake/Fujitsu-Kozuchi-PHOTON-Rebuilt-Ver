#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <sys/mman.h>

/* Keep very large CPU weight mappings demand-paged at worker startup. */
void *mmap(void *address, size_t length, int protection, int flags, int fd, off_t offset) {
    void *(*original)(void *, size_t, int, int, int, off_t) = dlsym(RTLD_NEXT, "mmap");
    if (fd >= 0 && length >= UINT64_C(8589934592)) {
        flags &= ~MAP_POPULATE;
    }
    return original(address, length, protection, flags, fd, offset);
}
