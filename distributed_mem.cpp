#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kDefaultTol = 1e-6;
constexpr int kDefaultIterations = 10'000;
constexpr int kDefaultGridSize = 512;

inline double rhs(double x, double y) {
	const double pi = std::acos(-1.0);
	return -8.0 * pi * pi * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y);
}

inline double exact_solution(double x, double y) {
	const double pi = std::acos(-1.0);
	return std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y);
}

void print_usage(int rank, const std::string &program) {
	if (rank == 0) {
		std::cerr << "Usage: " << program
				  << " [grid_dim (>=3)] [tolerance] [max_iterations]\n";
	}
}

}  // namespace

int main(int argc, char **argv) {
	MPI_Init(&argc, &argv);

	int rank = 0;
	int size = 1;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);

	int grid_dim = kDefaultGridSize;
	double tolerance = kDefaultTol;
	int max_iterations = kDefaultIterations;

	if (argc > 1) {
		grid_dim = std::atoi(argv[1]);
	}
	if (argc > 2) {
		tolerance = std::atof(argv[2]);
	}
	if (argc > 3) {
		max_iterations = std::atoi(argv[3]);
	}

	if (grid_dim < 3 || tolerance <= 0.0 || max_iterations <= 0) {
		print_usage(rank, argc > 0 ? argv[0] : "distributed_mem");
		MPI_Finalize();
		return EXIT_FAILURE;
	}

	const int n = grid_dim;
	const int interior_rows_global = n - 2;

	if (interior_rows_global < size) {
		if (rank == 0) {
			std::cerr << "Error: number of processes exceeds interior rows." << std::endl;
		}
		MPI_Finalize();
		return EXIT_FAILURE;
	}

	const double hx = 1.0 / static_cast<double>(n - 1);
	const double hy = hx;
	const double inv_hx2 = 1.0 / (hx * hx);
	const double inv_hy2 = 1.0 / (hy * hy);
	const double diag = 2.0 * (inv_hx2 + inv_hy2);

	const int base_rows = interior_rows_global / size;
	const int remainder = interior_rows_global % size;
	const int local_rows = base_rows + (rank < remainder ? 1 : 0);
	const int start_row = 1 + rank * base_rows + std::min(rank, remainder);

	const std::size_t row_extent = static_cast<std::size_t>(n);
	const std::size_t alloc_rows = static_cast<std::size_t>(local_rows + 2);
	const std::size_t total_points_local = alloc_rows * row_extent;

	std::vector<double> u_old(total_points_local, 0.0);
	std::vector<double> u_new(total_points_local, 0.0);
	std::vector<double> forcing(total_points_local, 0.0);

	for (int local_i = 1; local_i <= local_rows; ++local_i) {
		const int global_i = start_row + local_i - 1;
		const double y = global_i * hy;
		for (int j = 1; j < n - 1; ++j) {
			const double x = j * hx;
			const std::size_t idx = static_cast<std::size_t>(local_i) * n + j;
			forcing[idx] = rhs(x, y);
		}
	}

	const double t_start = MPI_Wtime();

	double diff_norm = 0.0;
	int iterations = 0;

	for (iterations = 0; iterations < max_iterations; ++iterations) {
		MPI_Request requests[4];
		int req_count = 0;

		if (rank > 0) {
			MPI_Irecv(u_old.data(), n, MPI_DOUBLE, rank - 1, 101, MPI_COMM_WORLD,
					 &requests[req_count++]);
			MPI_Isend(u_old.data() + n, n, MPI_DOUBLE, rank - 1, 102, MPI_COMM_WORLD,
					  &requests[req_count++]);
		} else {
			std::fill(u_old.begin(), u_old.begin() + n, 0.0);
		}

		if (rank < size - 1) {
			MPI_Irecv(u_old.data() + static_cast<std::size_t>(local_rows + 1) * n, n, MPI_DOUBLE,
					 rank + 1, 102, MPI_COMM_WORLD, &requests[req_count++]);
			MPI_Isend(u_old.data() + static_cast<std::size_t>(local_rows) * n, n, MPI_DOUBLE,
					  rank + 1, 101, MPI_COMM_WORLD, &requests[req_count++]);
		} else {
			std::fill(u_old.begin() + static_cast<std::size_t>(local_rows + 1) * n,
					  u_old.begin() + static_cast<std::size_t>(local_rows + 2) * n, 0.0);
		}

		if (req_count > 0) {
			MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);
		}

		double local_sum = 0.0;
		for (int local_i = 1; local_i <= local_rows; ++local_i) {
			for (int j = 1; j < n - 1; ++j) {
				const std::size_t idx = static_cast<std::size_t>(local_i) * n + j;
				const double updated = ((u_old[idx - 1] + u_old[idx + 1]) * inv_hx2 +
										(u_old[idx - n] + u_old[idx + n]) * inv_hy2 -
										forcing[idx]) /
									   diag;
				const double diff = updated - u_old[idx];
				u_new[idx] = updated;
				local_sum += diff * diff;
			}
		}

		double global_sum = 0.0;
		MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		diff_norm = std::sqrt(global_sum);
		std::swap(u_old, u_new);

		if (diff_norm < tolerance) {
			++iterations;
			break;
		}
	}

	const double t_end = MPI_Wtime();
	const double local_elapsed = t_end - t_start;

	double max_elapsed = 0.0;
	MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

	const int completed_iterations = std::min(iterations, max_iterations);
	double avg_iter_time = 0.0;
	if (rank == 0 && completed_iterations > 0 && max_elapsed > 0.0) {
		avg_iter_time = max_elapsed / completed_iterations;
	}

	double local_error_sq = 0.0;
	for (int local_i = 1; local_i <= local_rows; ++local_i) {
		const int global_i = start_row + local_i - 1;
		const double y = global_i * hy;
		for (int j = 1; j < n - 1; ++j) {
			const double x = j * hx;
			const std::size_t idx = static_cast<std::size_t>(local_i) * n + j;
			const double diff = u_old[idx] - exact_solution(x, y);
			local_error_sq += diff * diff;
		}
	}

	double global_error_sq = 0.0;
	MPI_Reduce(&local_error_sq, &global_error_sq, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

	if (rank == 0) {
		const double interior_points = static_cast<double>(n - 2) * (n - 2);
		constexpr double bytes_per_point = sizeof(double) * 6.0;
		const double total_bytes = bytes_per_point * interior_points * completed_iterations;
		const double bandwidth_gbs =
			(completed_iterations > 0 && max_elapsed > 0.0) ? total_bytes / (max_elapsed * 1e9) : 0.0;
		const double l2_error = std::sqrt(global_error_sq / interior_points);

		std::cout << std::fixed << std::setprecision(6);
		std::cout << "Grid size: " << n << " x " << n << '\n';
		std::cout << "Processes: " << size << '\n';
		std::cout << "Tolerance: " << tolerance << '\n';
		std::cout << "Max iterations: " << max_iterations << '\n';
		std::cout << "Completed iterations: " << completed_iterations << '\n';
		std::cout << "Final diff norm: " << diff_norm << '\n';
		std::cout << "Total solve time [s]: " << max_elapsed << '\n';
		std::cout << "Time per iteration [s]: " << avg_iter_time << '\n';
		std::cout << "Achieved bandwidth [GB/s]: " << bandwidth_gbs << '\n';
		std::cout << "L2 error vs exact: " << l2_error << '\n';

		if (diff_norm >= tolerance && completed_iterations == max_iterations) {
			std::cerr << "Warning: solver did not meet tolerance." << std::endl;
		}
	}

	MPI_Finalize();
	return EXIT_SUCCESS;
}
