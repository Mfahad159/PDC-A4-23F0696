/* Program 2C: Parallel matrix-vector multiply y = A*x
 * M = 8, A[i][j] = i + j, x[i] = i + 1.
 * MPI_Bcast sends x to everyone, MPI_Scatter hands out M/p rows of A to each
 * rank, each rank computes its rows of y, MPI_Gather assembles y at root.
 * Root also computes y serially and compares.
 * Run: mpirun --oversubscribe -np 4 ./prog2c   (p must divide M)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define M 8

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
    int A[M * M];        /* full matrix, row-major (only filled on root) */
    int x[M];            /* vector, needed on every rank                 */
    int y[M];            /* final result (valid on root)                 */
    int y_serial[M];     /* serial reference (root)                      */

    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* Equal row split needs M % p == 0 */
    if (M % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: M=%d is not divisible by p=%d\n", M, size);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int rows = M / size;   /* rows of A per process */

    /* Root initialises A and x */
    if (rank == 0) {
        for (int i = 0; i < M; i++) {
            x[i] = i + 1;
            for (int j = 0; j < M; j++) A[i * M + j] = i + j;
        }
    }

    /* Send the whole vector x from root to all ranks */
    CHECK(MPI_Bcast(x, M, MPI_INT, 0, MPI_COMM_WORLD));

    /* Each rank gets 'rows' consecutive rows (rows*M ints) of A */
    int local_A[rows * M];
    CHECK(MPI_Scatter(A, rows * M, MPI_INT, local_A, rows * M, MPI_INT, 0, MPI_COMM_WORLD));

    /* Local multiply: rows of A times x */
    int local_y[rows];
    for (int i = 0; i < rows; i++) {
        local_y[i] = 0;
        for (int j = 0; j < M; j++)
            local_y[i] += local_A[i * M + j] * x[j];
    }

    /* Collect local results into y at root, in rank order */
    CHECK(MPI_Gather(local_y, rows, MPI_INT, y, rows, MPI_INT, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        /* Serial reference */
        for (int i = 0; i < M; i++) {
            y_serial[i] = 0;
            for (int j = 0; j < M; j++)
                y_serial[i] += A[i * M + j] * x[j];
        }

        printf("p = %d, M = %d (%d rows per process)\n", size, M, rows);
        printf("Parallel y = [");
        for (int i = 0; i < M; i++) printf("%d%s", y[i], i < M - 1 ? ", " : "");
        printf("]\n");
        printf("Serial   y = [");
        for (int i = 0; i < M; i++) printf("%d%s", y_serial[i], i < M - 1 ? ", " : "");
        printf("]\n");

        int ok = 1;
        for (int i = 0; i < M; i++) if (y[i] != y_serial[i]) ok = 0;
        printf("Comparison: %s\n", ok ? "MATCH" : "MISMATCH");
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}
