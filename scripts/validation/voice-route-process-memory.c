#include <errno.h>
#include <inttypes.h>
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

int main(int argc, char **argv) {
    for (int index = 1; index < argc; ++index) {
        int pid = (int)strtol(argv[index], NULL, 10);
        struct rusage_info_v4 usage = {0};
        if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&usage) != 0) {
            fprintf(stderr, "Cannot read process %d: %s\n", pid, strerror(errno));
            return EXIT_FAILURE;
        }
        printf("{\"pid\":%d,\"resident_bytes\":%" PRIu64 ",\"physical_footprint_bytes\":%" PRIu64
               ",\"lifetime_peak_physical_footprint_bytes\":%" PRIu64 "}\n",
               pid, usage.ri_resident_size, usage.ri_phys_footprint, usage.ri_lifetime_max_phys_footprint);
    }
    return EXIT_SUCCESS;
}
