/* Program 1A: Point-to-Point Message Chain
 * Chain: P0 (42) -> P1 (x2 = 84) -> P2 (+10 = 94) -> P3 prints
 * Run: mpirun --oversubscribe -np 4 ./prog1a
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int g_rank = -1;

/* Error-check wrapper: aborts all ranks with a readable message */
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
    int rank, size, x;
    MPI_Status status;

    /* Start the MPI runtime */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }

    /* Return error codes instead of aborting so CHECK() can report them */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    /* Get this process's rank and the total number of processes */
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* Program needs exactly 4 processes */
    if (size != 4) {
        if (rank == 0)
            fprintf(stderr, "Error: this program needs exactly 4 processes (got %d)\n", size);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        x = 42;
        /* Send x to P1 with tag 0 */
        CHECK(MPI_Send(&x, 1, MPI_INT, 1, 0, MPI_COMM_WORLD));
        printf("P0: initialized x = %d, sent %d to P1\n", x, x);
    }
    else if (rank == 1) {
        /* Receive x from P0 (tag 0) */
        CHECK(MPI_Recv(&x, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, &status));
        int recvd = x;
        x = x * 2;
        /* Send doubled value to P2 with tag 1 */
        CHECK(MPI_Send(&x, 1, MPI_INT, 2, 1, MPI_COMM_WORLD));
        printf("P1: received %d from P0, multiplied by 2, sent %d to P2\n", recvd, x);
    }
    else if (rank == 2) {
        /* Receive from P1 (tag 1) */
        CHECK(MPI_Recv(&x, 1, MPI_INT, 1, 1, MPI_COMM_WORLD, &status));
        int recvd = x;
        x = x + 10;
        /* Send result to P3 with tag 2 */
        CHECK(MPI_Send(&x, 1, MPI_INT, 3, 2, MPI_COMM_WORLD));
        printf("P2: received %d from P1, added 10, sent %d to P3\n", recvd, x);
    }
    else { /* rank == 3 */
        /* Receive from P2 (tag 2) */
        CHECK(MPI_Recv(&x, 1, MPI_INT, 2, 2, MPI_COMM_WORLD, &status));
        printf("P3: received %d from P2. Final value = %d\n", x, x);
    }

    /* Shut down MPI */
    MPI_Finalize();
    return EXIT_SUCCESS;
}
