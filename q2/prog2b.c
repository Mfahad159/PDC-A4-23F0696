/* Program 2B: Distributed prime counter with MPI_Bcast + MPI_Gather
 * Root reads a, b from argv and broadcasts them in ONE MPI_Bcast (2-element array).
 * Rank r checks [a + r*chunk, a + (r+1)*chunk - 1]; the last rank also takes
 * any leftover numbers up to b. MPI_Gather collects the local counts at root.
 * Run: mpirun --oversubscribe -np 4 ./prog2b 2 100000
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

/* Trial division up to sqrt(n) */
static int is_prime(long n) {
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0) return 0;
    for (long i = 3; i * i <= n; i += 2)
        if (n % i == 0) return 0;
    return 1;
}

int main(int argc, char **argv) {
    int rank, size;
    long range[2] = {0, -1};   /* range[0] = a, range[1] = b; a > b means "invalid" */

    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    g_rank = rank;
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* Root reads a and b from command-line arguments */
    if (rank == 0) {
        if (argc == 3) {
            range[0] = atol(argv[1]);
            range[1] = atol(argv[2]);
        }
        if (argc != 3 || range[0] > range[1] || range[0] < 0) {
            fprintf(stderr, "Usage: mpirun -np <p> %s <a> <b>   (0 <= a <= b)\n", argv[0]);
            range[0] = 0; range[1] = -1;   /* tell the other ranks to quit */
        }
    }

    /* ONE broadcast: both values packed in a 2-element array */
    CHECK(MPI_Bcast(range, 2, MPI_LONG, 0, MPI_COMM_WORLD));

    if (range[0] > range[1]) {   /* invalid input, everybody exits cleanly */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    long a = range[0], b = range[1];

    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    double t0 = MPI_Wtime();

    /* Sub-range for this rank; last rank absorbs the remainder */
    long total_nums = b - a + 1;
    long chunk = total_nums / size;
    long lo = a + (long)rank * chunk;
    long hi = (rank == size - 1) ? b : lo + chunk - 1;

    /* Local prime count */
    int local_count = 0;
    for (long n = lo; n <= hi; n++)
        if (is_prime(n)) local_count++;

    /* Collect every rank's count into counts[] at root */
    int *counts = NULL;
    if (rank == 0) {
        counts = malloc(size * sizeof(int));
        if (!counts) {
            fprintf(stderr, "malloc failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD));

    double t1 = MPI_Wtime();

    if (rank == 0) {
        long total = 0;
        long clo, chi;
        for (int r = 0; r < size; r++) {
            clo = a + (long)r * chunk;
            chi = (r == size - 1) ? b : clo + chunk - 1;
            printf("Process %d: range [%ld, %ld] -> %d primes\n", r, clo, chi, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %ld and %ld: %ld\n", a, b, total);
        printf("Elapsed time: %.6f seconds\n", t1 - t0);
        free(counts);
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}
