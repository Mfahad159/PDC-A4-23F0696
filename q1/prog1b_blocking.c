/* Program 1B - Version 1: Ring with blocking MPI_Send / MPI_Recv
 * Deadlock avoided by ordering: even ranks SEND first, odd ranks RECV first.
 * Run: mpirun --oversubscribe -np 4 ./prog1b_blocking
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
    MPI_Status status;

    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    /* Rank and size of the communicator */
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size < 2) {
        if (rank == 0) fprintf(stderr, "Error: need at least 2 processes\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int next = (rank + 1) % size;          /* neighbour we send to      */
    int prev = (rank - 1 + size) % size;   /* neighbour we receive from */
    sendval = rank;                        /* each process sends its rank */

    if (rank % 2 == 0) {
        /* EVEN: send first, then receive */
        CHECK(MPI_Send(&sendval, 1, MPI_INT, next, 0, MPI_COMM_WORLD));
        CHECK(MPI_Recv(&recvval, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &status));
    } else {
        /* ODD: receive first, then send */
        CHECK(MPI_Recv(&recvval, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &status));
        CHECK(MPI_Send(&sendval, 1, MPI_INT, next, 0, MPI_COMM_WORLD));
    }

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sendval, next, recvval, prev);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
