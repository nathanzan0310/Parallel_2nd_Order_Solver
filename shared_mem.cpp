// shared_mem.cpp — Plain Jacobi, OpenMP, residual-based stopping.
// Reports time/iter, iterations, achieved bandwidth per loop, and AI.
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr double kDefaultTol = 1e-6;
constexpr int    kDefaultIterations = 10'000;
constexpr int    kDefaultGridSize  = 512;

inline double rhs(double x, double y) {
  const double pi = std::acos(-1.0);
  return -8.0 * pi * pi * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y);
}
inline double exact_solution(double x, double y) {
  const double pi = std::acos(-1.0);
  return std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y);
}
void print_usage(const std::string& program) {
  std::cerr << "Usage: " << program << " [grid_dim (>=3)] [tolerance] [max_iterations]\n";
}
} // namespace

int main(int argc, char** argv) {
  int    n            = kDefaultGridSize;  // total grid points per dim (incl. boundary)
  double tol          = kDefaultTol;       // L2 residual tolerance
  int    max_iters    = kDefaultIterations;

  if (argc > 1) n         = std::atoi(argv[1]);
  if (argc > 2) tol       = std::atof(argv[2]);
  if (argc > 3) max_iters = std::atoi(argv[3]);
  if (n < 3 || tol <= 0.0 || max_iters <= 0) {
    print_usage(argc ? argv[0] : "shared_mem");
    return EXIT_FAILURE;
  }

  const double hx = 1.0 / static_cast<double>(n - 1);
  const double hy = hx; // square
  const double inv_hx2 = 1.0 / (hx * hx);
  const double inv_hy2 = 1.0 / (hy * hy);
  const double diag    = 2.0 * (inv_hx2 + inv_hy2);

  const std::size_t total_points = static_cast<std::size_t>(n) * n;
  const std::size_t interior_pts = static_cast<std::size_t>(n - 2) * (n - 2);

  std::vector<double> u_old(total_points, 0.0);
  std::vector<double> u_new(total_points, 0.0);
  std::vector<double> f    (total_points, 0.0);

  // Initialize RHS f(i,j) for interior points
  #pragma omp parallel for collapse(2)
  for (int i = 1; i < n - 1; ++i)
  for (int j = 1; j < n - 1; ++j) {
    const double x = j * hx;
    const double y = i * hy;
    f[static_cast<std::size_t>(i) * n + j] = rhs(x, y);
  }

  // Arithmetic intensity (flop/byte) for Roofline (approximate)
  // Update loop per interior point:
  //   flops ~ 6 (4 neighbor adds => 3 adds, + (h-terms) 2 mul + 1 add, + final mul)
  //   bytes ~ 4 neighbor reads + 1 rhs read + 1 write = 6 * 8 = 48 B
  const double ai_update = 6.0 / 48.0; // ~0.125 flop/B

  // Residual loop per interior point (compute Au - f and L2):
  //   Au uses center + 4 neighbors (5 reads) + f (1 read) = 6 reads = 48 B
  //   flops ~ 10-ish (couple of mul/adds); we print AI ~0.2 as a typical proxy
  const double ai_residual = 10.0 / 48.0; // ~0.208 flop/B (rough)

  // Timers
  double total_update_sec   = 0.0;
  double total_residual_sec = 0.0;

  const auto t_start = std::chrono::high_resolution_clock::now();

  double res_l2 = std::numeric_limits<double>::infinity();
  int    iters  = 0;

  for (iters = 0; iters < max_iters; ++iters) {
    // --- Update (Jacobi) ---
    const auto t0 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < n - 1; ++i)
    for (int j = 1; j < n - 1; ++j) {
      const std::size_t k = static_cast<std::size_t>(i) * n + j;
      const double updated =
        ((u_old[k - 1] + u_old[k + 1]) * inv_hx2 +
         (u_old[k - n] + u_old[k + n]) * inv_hy2 -
          f[k]) / diag;
      u_new[k] = updated;
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    total_update_sec += std::chrono::duration<double>(t1 - t0).count();

    // Swap: new solution becomes current
    std::swap(u_old, u_new);

    // Residual (L2)
    double r2 = 0.0;
    const auto t2 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for reduction(+ : r2) collapse(2)
    for (int i = 1; i < n - 1; ++i)
    for (int j = 1; j < n - 1; ++j) {
      const std::size_t k = static_cast<std::size_t>(i) * n + j;
      const double Au =
          (u_old[k - 1] - 2.0 * u_old[k] + u_old[k + 1]) * inv_hx2 +
          (u_old[k - n] - 2.0 * u_old[k] + u_old[k + n]) * inv_hy2;
      const double r = f[k] - Au;
      r2 += r * r;
    }
    const auto t3 = std::chrono::high_resolution_clock::now();
    total_residual_sec += std::chrono::duration<double>(t3 - t2).count();

    res_l2 = std::sqrt(r2 / static_cast<double>(interior_pts));
    if (res_l2 < tol) { ++iters; break; } // count this successful iter
  }

  const auto t_end = std::chrono::high_resolution_clock::now();
  const double total_sec     = std::chrono::duration<double>(t_end - t_start).count();
  const int    done_iters    = std::min(iters, max_iters);
  const double time_per_iter = (done_iters > 0) ? (total_sec / done_iters) : 0.0;

  // Achieved bandwidth per loop (GB/s), averaged over iterations
  const double bytes_update_per_pt   = 6.0 * sizeof(double); // 48 B
  const double bytes_resid_per_pt    = 6.0 * sizeof(double); // 48 B
  const double GB = 1e9;

  const double avg_update_sec   = (done_iters > 0) ? (total_update_sec   / done_iters) : 0.0;
  const double avg_residual_sec = (done_iters > 0) ? (total_residual_sec / done_iters) : 0.0;

  const double update_GBs   = (avg_update_sec   > 0.0) ? (interior_pts * bytes_update_per_pt) / (avg_update_sec   * GB) : 0.0;
  const double residual_GBs = (avg_residual_sec > 0.0) ? (interior_pts * bytes_resid_per_pt)  / (avg_residual_sec * GB) : 0.0;

  // Post-run exact L2 error (not a stopping criterion, just informative)
  double err2 = 0.0;
  #pragma omp parallel for reduction(+ : err2) collapse(2)
  for (int i = 0; i < n; ++i)
  for (int j = 0; j < n; ++j) {
    const double x = j * hx;
    const double y = i * hy;
    const std::size_t k = static_cast<std::size_t>(i) * n + j;
    const double diff = u_old[k] - exact_solution(x, y);
    err2 += diff * diff;
  }
  const double l2_error = std::sqrt(err2 / static_cast<double>(total_points));

  // Report
  std::cout << std::fixed << std::setprecision(6);
  #ifdef _OPENMP
  std::cout << "Threads: " << omp_get_max_threads() << "\n";
  #endif
  std::cout << "Grid size: " << n << " x " << n << '\n';
  std::cout << "Tolerance (L2 residual): " << tol << '\n';
  std::cout << "Max iterations: " << max_iters << '\n';
  std::cout << "Completed iterations: " << done_iters << '\n';
  std::cout << "Final residual L2: " << res_l2 << '\n';
  std::cout << "Total solve time [s]: " << total_sec << '\n';
  std::cout << "Time per iteration [s]: " << time_per_iter << "\n\n";

  std::cout << "[Update loop]\n";
  std::cout << "  Avg time / iter [s]:    " << avg_update_sec << '\n';
  std::cout << "  Achieved bandwidth [GB/s]: " << update_GBs << '\n';
  std::cout << "  Arithmetic intensity [flop/byte]: " << ai_update << "\n\n";

  std::cout << "[Residual loop]\n";
  std::cout << "  Avg time / iter [s]:    " << avg_residual_sec << '\n';
  std::cout << "  Achieved bandwidth [GB/s]: " << residual_GBs << '\n';
  std::cout << "  Arithmetic intensity [flop/byte]: " << ai_residual << "\n\n";

  std::cout << "L2 error vs exact (whole grid): " << l2_error << '\n';

  if (res_l2 >= tol && done_iters == max_iters) {
    std::cerr << "Warning: solver did not reach residual tolerance.\n";
  }
  return EXIT_SUCCESS;
}
