/* Program 1B - Version 2: Ring with non-blocking MPI_Isend / MPI_Irecv
 * Both operations are posted first, then MPI_Waitall completes them,
 * so no ordering trick is needed and deadlock is impossible.
 * Run: mpirun --oversubscribe -np 4 ./prog1b_nonblocking
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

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
    int rank, size, sendval, recvval;
    MPI_Request reqs[2];
    MPI_Status  stats[2];

    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    sendval = rank;

    /* Post the receive (non-blocking) from the previous process */
    CHECK(MPI_Irecv(&recvval, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &reqs[0]));
    /* Post the send (non-blocking) to the next process */
    CHECK(MPI_Isend(&sendval, 1, MPI_INT, next, 0, MPI_COMM_WORLD, &reqs[1]));
    /* Wait until BOTH operations are complete; buffers are safe after this */
    CHECK(MPI_Waitall(2, reqs, stats));

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sendval, next, recvval, prev);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
