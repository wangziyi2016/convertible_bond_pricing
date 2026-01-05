#include <curand_kernel.h>
#include <math.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fstream>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cassert>
#include <limits>
#include "tensor.hpp"
#include "check.hpp"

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

#define TENSOR_MAGIC_NUMBER 0x33ff1101



__global__ void calculate_payoff_kernel(
    int simulations,
    int n,
    const double* __restrict__ stockvalue, // (simulations, n)
    double* __restrict__ payoff,            // (simulations, n)
    double strike_price,
    int conversion_start,
    int put_start,
    double r,
    unsigned long long seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= simulations) return;

    // Initialize RNG (one state per path)
    curandStatePhilox4_32_10_t state;
    curand_init(seed, i, 0, &state);

    double strike = strike_price;
    double conversion_ratio = 100.0 / strike;
    const double* stockvalue_ptr = stockvalue + i * n;

    // Zero payoff row (important!)
    for (int j = 0; j < n; ++j) {
        payoff[i * n + j] = 0.0;
    }

    for (int j = conversion_start; j < n; ++j) {

        // ---- Redemption check ----
        double redemption_threshold = strike * REDEMPTION_PERCENT;
        int redemption_count = 0;
        double redemption_sum = 0.0;

        // Python: select = stockvalue[i, j - REDEMPTION_TIME_PERIOD:j]
        // This handles negative indices by starting from 0
        int redemption_start = (j - REDEMPTION_TIME_PERIOD > 0) ? (j - REDEMPTION_TIME_PERIOD) : 0;
        for (int k = redemption_start; k < j; ++k) {
            double v = stockvalue_ptr[k];
            if (v > redemption_threshold) {
                redemption_count++;
                redemption_sum += v;
            }
        }

        if (redemption_count >= REDEMPTION_COUNT_PERIOD) {
            double mean_redemption = redemption_sum / redemption_count;
            double payoff_j = mean_redemption * conversion_ratio;

            payoff[i * n + j] = payoff_j;
            payoff[i * n + (n - 1)] =
                payoff_j * exp(r * (double)(n - 1 - j) / TRADING_DAYS_PER_YEAR);
            break;
        }

        // ---- Put option check ----
        // Python uses elif, so this only runs if redemption didn't trigger
        // Python reuses the same 'select' array from redemption check
        if (j > put_start) {
            double put_threshold = strike * PUT_PERCENT;
            int put_count = 0;

            // Python reuses select = stockvalue[i, j - REDEMPTION_TIME_PERIOD:j]
            // So we use the same window as redemption check
            int put_start_idx = (j - REDEMPTION_TIME_PERIOD > 0) ? (j - REDEMPTION_TIME_PERIOD) : 0;
            int put_window_size = j - put_start_idx;
            for (int k = put_start_idx; k < j; ++k) {
                if (stockvalue_ptr[k] < put_threshold) {
                    put_count++;
                }
            }

            // Python: put_count == PUT_CHECK_PERIOD (requires all PUT_CHECK_PERIOD elements below threshold)
            // This only triggers if window has exactly PUT_CHECK_PERIOD elements and all are below threshold
            if (put_window_size == PUT_CHECK_PERIOD && put_count == PUT_CHECK_PERIOD) {
                double prob = curand_uniform_double(&state);

                if (prob >= RESET_PROVISION_PROBABILITY_THRESHOLD) {
                    double payoff_j = PUT_PRICE;

                    payoff[i * n + j] = payoff_j;
                    payoff[i * n + (n - 1)] =
                        payoff_j * exp(r * (double)(n - 1 - j) / TRADING_DAYS_PER_YEAR);
                    break;
                } else {
                    // ---- Reset provision ----
                    // Python: stockvalue[i, j - RESET_PROVISION_WINDOW: j]
                    // This handles negative indices by starting from 0
                    int reset_start = (j - RESET_PROVISION_WINDOW > 0) ? (j - RESET_PROVISION_WINDOW) : 0;
                    int reset_count = j - reset_start;
                    double sum_window = 0.0;
                    for (int k = reset_start; k < j; ++k) {
                        sum_window += stockvalue_ptr[k];
                    }

                    double avg_price = (reset_count > 0) ? (sum_window / reset_count) : stockvalue_ptr[j];
                    double new_strike = avg_price * RESET_PROVISION_MULTIPLIER;

                    // Python: strike = min(strike, new_strike)
                    if (new_strike < strike) {
                        strike = new_strike;
                        conversion_ratio = 100.0 / strike;
                    }
                }
            }
        }
    }
}


void launch_calculate_payoff(
    int simulations,
    int n,
    double* d_stockvalue,
    double* d_payoff,
    double strike_price,
    int conversion_start,
    int put_start,
    double r,
    int num_runs = 1,
    int warmup_runs = 1
) {
    int threads = 256;
    int blocks = (simulations + threads - 1) / threads;

    unsigned long long seed = 123456ULL;

    
    // Timed runs
    if (num_runs > 1) {
        // Multiple runs with timing
    // Warmup runs
    for (int i = 0; i < warmup_runs; ++i) {
        checkKernel(
            calculate_payoff_kernel<<<blocks, threads>>>(
                simulations,
                n,
                d_stockvalue,
                d_payoff,
                strike_price,
                conversion_start,
                put_start,
                r,
                seed
            )
        );
    }

        cudaEvent_t start, stop;
        checkRuntime(cudaEventCreate(&start));
        checkRuntime(cudaEventCreate(&stop));

        checkRuntime(cudaEventRecord(start));
        for (int i = 0; i < num_runs; ++i) {
            checkKernel(
                calculate_payoff_kernel<<<blocks, threads>>>(
                    simulations,
                    n,
                    d_stockvalue,
                    d_payoff,
                    strike_price,
                    conversion_start,
                    put_start,
                    r,
                    seed
                )
            );
        }
        checkRuntime(cudaEventRecord(stop));
        checkRuntime(cudaEventSynchronize(stop));

        float milliseconds = 0;
        checkRuntime(cudaEventElapsedTime(&milliseconds, start, stop));
        double avg_time_ms = milliseconds / num_runs;
        double avg_time_s = avg_time_ms / 1000.0;

        std::cout << "\n=== Performance Results ===" << std::endl;
        std::cout << "Warmup runs: " << warmup_runs << std::endl;
        std::cout << "Timed runs: " << num_runs << std::endl;
        std::cout << "Total time: " << std::fixed << std::setprecision(3) << milliseconds << " ms" << std::endl;
        std::cout << "Average time per run: " << std::fixed << std::setprecision(6) << avg_time_ms << " ms (" 
                  << avg_time_s << " s)" << std::endl;

        checkRuntime(cudaEventDestroy(start));
        checkRuntime(cudaEventDestroy(stop));
    } else {
        // Single run without timing (num_runs == 1)
        checkKernel(
            calculate_payoff_kernel<<<blocks, threads>>>(
                simulations,
                n,
                d_stockvalue,
                d_payoff,
                strike_price,
                conversion_start,
                put_start,
                r,
                seed
            )
        );
    }
}


int main(int argc, char* argv[]) {
    // Default parameters (can be overridden by command line arguments)
    const char* tensor_file = "stockvalue.tensor";
    double strike_price = 17.72;
    int conversion_start = 30;
    int put_start = -498;
    double r = 0.026602;
    double coupon = 0.5;
    double redemption_price = 112.0;
    double time_remain_year = 3.378082191780822;
    int num_runs = 200;
    int warmup_runs = 5;
    
    // Load tensor file using nv::Tensor
    std::cout << "Loading tensor from: " << tensor_file << std::endl;
    nv::Tensor tensor = nv::Tensor::load(tensor_file, false); // Load to host first
    
    if (tensor.empty()) {
        std::cerr << "Failed to load tensor file" << std::endl;
        return 1;
    }
    
    // Get dimensions
    int simulations = static_cast<int>(tensor.size(0));
    int n = static_cast<int>(tensor.size(1));
    
    std::cout << "Tensor shape: [" << tensor.size(0) << ", " << tensor.size(1) << "]" << std::endl;
    std::cout << "Simulations: " << simulations << ", Time steps: " << n << std::endl;
    std::cout << "Strike price: " << strike_price << std::endl;
    std::cout << "Conversion start: " << conversion_start << std::endl;
    std::cout << "Put start: " << put_start << std::endl;
    std::cout << "Risk-free rate: " << r << std::endl;
    
    // Convert tensor data to double array for GPU
    std::vector<double> stockvalue_host(simulations * n);
    double* tensor_ptr = tensor.ptr<double>();
    for (int i = 0; i < simulations * n; i++) {
        stockvalue_host[i] = static_cast<double>(tensor_ptr[i]);
    }
    
    // Allocate GPU memory
    double* d_stockvalue;
    double* d_payoff;
    size_t stockvalue_size = simulations * n * sizeof(double);
    size_t payoff_size = simulations * n * sizeof(double);
    
    checkRuntime(cudaMalloc(&d_stockvalue, stockvalue_size));
    checkRuntime(cudaMalloc(&d_payoff, payoff_size));
    
    // Copy stockvalue to GPU
    checkRuntime(cudaMemcpy(d_stockvalue, stockvalue_host.data(), stockvalue_size, cudaMemcpyHostToDevice));
    
    // Initialize payoff to zero
    checkRuntime(cudaMemset(d_payoff, 0, payoff_size));
    
    // Launch kernel
    std::cout << "\nLaunching CUDA kernel..." << std::endl;
    if (num_runs > 1 || warmup_runs > 1) {
        std::cout << "Benchmarking mode: " << num_runs << " timed runs after " << warmup_runs << " warmup runs" << std::endl;
    }
    launch_calculate_payoff(simulations, n, d_stockvalue, d_payoff, 
                           strike_price, conversion_start, put_start, r,
                           num_runs, warmup_runs);
    
    // Copy results back
    std::vector<double> payoff_host(simulations * n);
    checkRuntime(cudaMemcpy(payoff_host.data(), d_payoff, payoff_size, cudaMemcpyDeviceToHost));
    
    // Print results summary
    std::cout << "\n=== Results Summary ===" << std::endl;
    double conversion_ratio = 100 / strike_price;

    // Count non-zero payoffs
    int non_zero_count = 0;
    double total_payoff = 0.0;
    for (int i = 0; i < simulations; i++) {
        double final_payoff = payoff_host[i * n + (n - 1)];
        if (final_payoff > 0.0) {
            non_zero_count++;
            total_payoff += final_payoff;
        }else{
            double value = stockvalue_host[i * n + (n - 1)] * conversion_ratio + std::max(time_remain_year, 1.0) * coupon;
            final_payoff = std::min(std::max(value, redemption_price), std::numeric_limits<double>::infinity());
            total_payoff += final_payoff;
        }
    }
    
    double mean_payoff = total_payoff / simulations;
    double discounted_pv = mean_payoff * exp(r * -n / TRADING_DAYS_PER_YEAR);
    
    std::cout << "Simulations with early exercise: " << non_zero_count << " / " << simulations << std::endl;
    std::cout << "Mean final payoff: " << std::fixed << std::setprecision(6) << mean_payoff << std::endl;
    std::cout << "Present value (discounted): " << std::fixed << std::setprecision(6) << discounted_pv << std::endl;
    
    // Cleanup
    checkRuntime(cudaFree(d_stockvalue));
    checkRuntime(cudaFree(d_payoff));
    
    std::cout << "\nCalculation completed successfully!" << std::endl;
    
    return 0;
}
