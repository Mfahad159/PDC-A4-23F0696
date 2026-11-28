/* Program 1C: All-to-all exchange using only MPI_Send / MPI_Recv
 * local_data[i] = rank*10 + i ; process j must end with recv_buf[i] = i*10 + j
 *
 * DEADLOCK-FREE STRATEGY: process partners one at a time in increasing order.
 * For each pair (rank, j), the LOWER rank sends first and the HIGHER rank
 * receives first. So the two sides of a pair never both wait on a Recv
 * or both block on a Send at the same time.
 * Run: mpirun --oversubscribe -np 3 ./prog1c
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_rank = -1;

#define CHECK(call)                                                        \
    do {                                                                   \
        int _e = (call);                                                   \
        if (_e != MPI_SUCCESS) {                                           \
            char _m[MPI_MAX_ERROR_STRING]; int _l;                         \
            MPI_Error_string(_e, _m, &_l);                                 \
            fprintf(stderr, "Rank %d: %s failed: %s\n", g_rank, #call, _m);\
            MPI_Abort(MPI_COMM_WORLD, _e);                                 \
        }                                                                  \
    } while (0)

int main(int argc, char **argv) {
    int rank, size;
    MPI_Status status;

    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    int *local_data = malloc(size * sizeof(int));
    int *recv_buf   = malloc(size * sizeof(int));
    if (!local_data || !recv_buf) {
        fprintf(stderr, "Rank %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Initialise local_data[i] = rank*10 + i */
    for (int i = 0; i < size; i++) local_data[i] = rank * 10 + i;

    /* Item for myself needs no communication */
    recv_buf[rank] = local_data[rank];

    for (int j = 0; j < size; j++) {
        if (j == rank) continue;

        if (rank < j) {
            /* Lower rank: send local_data[j] to j first, then receive from j */
            CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, 0, MPI_COMM_WORLD));
            CHECK(MPI_Recv(&recv_buf[j],   1, MPI_INT, j, 0, MPI_COMM_WORLD, &status));
        } else {
            /* Higher rank: receive from j first, then send local_data[j] */
            CHECK(MPI_Recv(&recv_buf[j],   1, MPI_INT, j, 0, MPI_COMM_WORLD, &status));
            CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, 0, MPI_COMM_WORLD));
        }
    }

    /* Build one line so output from different ranks does not interleave */
    char line[512];
    int off = snprintf(line, sizeof(line), "Process %d: recv_buf = [", rank);
    int ok = 1;
    for (int i = 0; i < size; i++) {
        off += snprintf(line + off, sizeof(line) - off, "%d%s", recv_buf[i], i < size - 1 ? ", " : "");
        if (recv_buf[i] != i * 10 + rank) ok = 0;   /* verify recv_buf[i] == i*10 + rank */
    }
    snprintf(line + off, sizeof(line) - off, "]  verify: %s", ok ? "PASS" : "FAIL");
    printf("%s\n", line);

    free(local_data);
    free(recv_buf);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
