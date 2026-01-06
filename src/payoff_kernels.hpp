#ifndef __PAYOFF_KERNELS_HPP__
#define __PAYOFF_KERNELS_HPP__

#include <cuda_runtime.h>

// Constants for convertible bond pricing
#define REDEMPTION_TIME_PERIOD 30
#define REDEMPTION_PERCENT 1.3
#define REDEMPTION_COUNT_PERIOD 15
#define PUT_PERCENT 0.7
#define PUT_CHECK_PERIOD 30
#define PUT_PRICE 100
#define RESET_PROVISION_WINDOW 20
#define RESET_PROVISION_MULTIPLIER 1.1
#define RESET_PROVISION_PROBABILITY_THRESHOLD 0.6
#define TRADING_DAYS_PER_YEAR 252

/**
 * Enum for kernel type selection
 */
enum PayoffKernelType {
    PAYOFF_KERNEL_WITH_PRECOMPUTED_PATHS = 0,  // Compute payoff from pre-computed stock paths
    PAYOFF_KERNEL_WITH_PATH_GENERATION = 1,    // Generate paths and compute payoff in one kernel
    PAYOFF_KERNEL_WITH_ROLLING_WINDOW = 2,     // Compute payoff with rolling window optimization
    PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D = 3,  // Compute payoff with rolling window, only save final payoff (1D)
    PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D_FLOAT = 4,  // Compute payoff with rolling window using float precision, only save final payoff (1D)
    PAYOFF_KERNEL_WITH_PATH_GENERATION_FLOAT = 5  // Generate paths and compute payoff in one kernel using float precision
};

/**
 * Launch function for payoff calculation kernel
 * 
 * @param simulations Number of simulation paths
 * @param n Number of time steps
 * @param d_stockvalue Device pointer to stock paths array (simulations, n)
 * @param d_payoff Device pointer to payoff output array (simulations, n)
 * @param strike_price Strike price
 * @param conversion_start Time step when conversion is allowed
 * @param put_start Time step when put option is active
 * @param r Risk-free rate
 * @param v Volatility
 * @param S Spot price
 * @param AT Time step (1 / TIME_STEP_DENOMINATOR)
 * @param seed Random seed for cuRAND
 * @param kernel_type Kernel type enum: 0=with_precomputed_paths, 1=with_path_generation, 2=with_rolling_window
 */
void launch_calculate_payoff_kernel(
    int simulations,
    int n,
    double* d_stockvalue,
    double* d_payoff,
    double strike_price,
    int conversion_start,
    int put_start,
    double r,
    double v,
    double S,
    double AT,
    unsigned long long seed,
    double coupon,
    double redemption_price,
    double time_remain_year,
    PayoffKernelType kernel_type = PAYOFF_KERNEL_WITH_PRECOMPUTED_PATHS,
    float* d_payoff_float = nullptr,
    float* d_stockvalue_float = nullptr,
    void* d_rngState = nullptr
);

/**
 * Profiling wrapper for payoff calculation kernel
 * 
 * @param simulations Number of simulation paths
 * @param n Number of time steps
 * @param d_stockvalue Device pointer to stock paths array (simulations, n)
 * @param d_payoff Device pointer to payoff output array (simulations, n)
 * @param strike_price Strike price
 * @param conversion_start Time step when conversion is allowed
 * @param put_start Time step when put option is active
 * @param r Risk-free rate
 * @param v Volatility
 * @param S Spot price
 * @param AT Time step (1 / TIME_STEP_DENOMINATOR)
 * @param seed Random seed for cuRAND
 * @param num_runs Number of timed runs
 * @param warmup_runs Number of warmup runs
 * @param kernel_type Kernel type enum: 0=with_precomputed_paths, 1=with_path_generation, 2=with_rolling_window
 */
void profiling_calculate_payoff_kernel(
    int simulations,
    int n,
    double* d_stockvalue,
    double* d_payoff,
    double strike_price,
    int conversion_start,
    int put_start,
    double r,
    double v,
    double S,
    double AT,
    unsigned long long seed,
    double coupon,
    double redemption_price,
    double time_remain_year,
    int num_runs = 1,
    int warmup_runs = 1,
    PayoffKernelType kernel_type = PAYOFF_KERNEL_WITH_PRECOMPUTED_PATHS,
    float* d_payoff_float = nullptr,
    float* d_stockvalue_float = nullptr,
    void* d_rngState = nullptr
);

#endif  // __PAYOFF_KERNELS_HPP__
