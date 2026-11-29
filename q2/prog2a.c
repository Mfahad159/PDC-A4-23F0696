/* Program 2A: Parallel array sum with MPI_Scatter + MPI_Reduce
 * Root builds arr[i] = i+1 (N = 1,000,000), scatters equal chunks,
 * every rank sums its chunk, MPI_Reduce(MPI_SUM) gives the total at root.
 * Root checks against N*(N+1)/2 and prints PASS/FAIL plus elapsed time.
 * Run: mpirun --oversubscribe -np 4 ./prog2a
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000000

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
    int *arr = NULL;

    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* MPI_Scatter needs equal chunks, so N must divide evenly */
    if (N % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: N=%d not divisible by p=%d\n", N, size);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int chunk = N / size;

    /* Only root allocates and fills the full array: arr[i] = i + 1 */
    if (rank == 0) {
        arr = malloc((size_t)N * sizeof(int));
        if (!arr) {
            fprintf(stderr, "malloc failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int i = 0; i < N; i++) arr[i] = i + 1;
    }

    int *local = malloc((size_t)chunk * sizeof(int));
    if (!local) {
        fprintf(stderr, "Rank %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Sync all ranks so the timer starts together */
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    double t0 = MPI_Wtime();

    /* Give each rank an equal chunk of the array (send args ignored on non-root) */
    CHECK(MPI_Scatter(arr, chunk, MPI_INT, local, chunk, MPI_INT, 0, MPI_COMM_WORLD));

    /* Local partial sum; long long because the total (~5e11) overflows int */
    long long local_sum = 0;
    for (int i = 0; i < chunk; i++) local_sum += local[i];

    /* Add all partial sums together at root */
    long long global_sum = 0;
    CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD));

    double t1 = MPI_Wtime();

    if (rank == 0) {
        long long expected = (long long)N * ((long long)N + 1) / 2;
        printf("p = %d, N = %d\n", size, N);
        printf("Global sum = %lld, expected = %lld -> %s\n",
               global_sum, expected, global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed time: %.6f seconds\n", t1 - t0);
    }

    free(local);
    free(arr);   /* free(NULL) is safe on non-root ranks */
    MPI_Finalize();
    return EXIT_SUCCESS;
}
