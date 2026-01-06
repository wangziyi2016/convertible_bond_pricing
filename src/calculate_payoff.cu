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
#include "payoff_kernels.hpp"
#include <curand_kernel.h>

#define TENSOR_MAGIC_NUMBER 0x33ff1101


int main(int argc, char* argv[]) {
    // Default parameters (can be overridden by command line arguments)
    const char* tensor_file = "stockvalue.tensor";
    bool generate_tensor = false;  // If true, generate tensor; if false, load from file
    double strike_price = 17.72;
    int conversion_start = 30;
    int put_start = -498;
    double r = 0.026602;
    double coupon = 0.5;
    double redemption_price = 112.0;
    double time_remain_year = 3.378082191780822;
    int num_runs = 1;
    int warmup_runs = 5;
    
    // Parameters for generating stock paths (used when generate_tensor is true)
    int simulations = 100000;
    int n = 850;
    double v = 0.48110269714450676;    // Volatility
    double S = 14.9;  // Spot price
    double AT = 0.003968253968253968;  // Time step (1 / TIME_STEP_DENOMINATOR)
    unsigned long long seed = 42ULL;
    PayoffKernelType kernel_type = PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D;
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--simulations") == 0 && i + 1 < argc) {
            simulations = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--num-runs") == 0 && i + 1 < argc) {
            num_runs = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--kernel-type") == 0 && i + 1 < argc) {
            int kernel_type_int = std::atoi(argv[++i]);
            if (kernel_type_int >= 0 && kernel_type_int <= 5) {
                kernel_type = static_cast<PayoffKernelType>(kernel_type_int);
            } else {
                std::cerr << "Error: kernel-type must be 0, 1, 2, 3, 4, or 5" << std::endl;
                return 1;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --simulations N             Number of simulation paths (default: 100000)\n"
                      << "  --num-runs N                Number of timed runs (default: 1)\n"
                      << "  --kernel-type N             Kernel type: 0=with_precomputed_paths, 1=with_path_generation, 2=with_rolling_window, 3=with_rolling_window_1d, 4=with_rolling_window_1d_float, 5=with_path_generation_float (default: 3)\n"
                      << "  --help, -h                  Show this help message\n";
            return 0;
        } else {
            std::cerr << "Unknown option: " << argv[i] << std::endl;
            std::cerr << "Use --help for usage information" << std::endl;
            return 1;
        }
    }

    nv::Tensor tensor;
    int simulations_actual = simulations;  // Initialize with default values
    int n_actual = n;  // Initialize with default values
    double* d_stockvalue = nullptr;  // GPU memory for stock paths (reused after generation)
    size_t stockvalue_size = simulations * n * sizeof(double);
    checkRuntime(cudaMalloc(&d_stockvalue, stockvalue_size));

    // Use actual dimensions from tensor
    int simulations_final = simulations_actual;
    int n_final = n_actual;
    
    // Only print tensor shape if tensor is not empty (i.e., if we loaded from file)
    if (!tensor.empty()) {
        std::cout << "\nTensor shape: [" << tensor.size(0) << ", " << tensor.size(1) << "]" << std::endl;
    } else {
        std::cout << "\nTensor not created (using generated paths directly from GPU)" << std::endl;
    }
    std::cout << "Simulations: " << simulations_final << ", Time steps: " << n_final << std::endl;
    std::cout << "Strike price: " << strike_price << std::endl;
    std::cout << "Conversion start: " << conversion_start << std::endl;
    std::cout << "Put start: " << put_start << std::endl;
    std::cout << "Risk-free rate: " << r << std::endl;
    std::cout << "Kernel type: " << kernel_type << std::endl;
    
    // d_stockvalue is already on GPU (either from generation or loaded branch)
    // Allocate GPU memory for payoff (2D for kernels 0,1,2,5; 1D for kernels 3,4)
    double* d_payoff;
    bool is_1d_payoff = (kernel_type == PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D || 
                         kernel_type == PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D_FLOAT);
    size_t payoff_size;
    if (is_1d_payoff) {
        payoff_size = simulations_final * sizeof(double);  // 1D: only final payoffs
    } else {
        payoff_size = simulations_final * n_final * sizeof(double);  // 2D: all payoffs
    }
    checkRuntime(cudaMalloc(&d_payoff, payoff_size));
    
    // Allocate float arrays for float-precision kernels
    float* d_payoff_float = nullptr;
    float* d_stockvalue_float = nullptr;
    void* d_rngState = nullptr;
    
    if (kernel_type == PAYOFF_KERNEL_WITH_PATH_GENERATION_FLOAT) {
        // Allocate 2D float arrays for kernel type 5
        size_t payoff_float_size = simulations_final * n_final * sizeof(float);
        size_t stockvalue_float_size = simulations_final * n_final * sizeof(float);
        checkRuntime(cudaMalloc(&d_payoff_float, payoff_float_size));
        checkRuntime(cudaMalloc(&d_stockvalue_float, stockvalue_float_size));
    } else if (kernel_type == PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D_FLOAT) {
        // Allocate 1D float payoff and RNG state for kernel type 4
        size_t payoff_float_size = simulations_final * sizeof(float);
        size_t rngState_size = simulations_final * sizeof(curandStatePhilox4_32_10_t);
        checkRuntime(cudaMalloc(&d_payoff_float, payoff_float_size));
        checkRuntime(cudaMalloc(&d_rngState, rngState_size));
    }
    
    // Initialize payoff to zero
    checkRuntime(cudaMemset(d_payoff, 0, payoff_size));
    profiling_calculate_payoff_kernel(simulations_final, n_final, d_stockvalue, d_payoff, 
                           strike_price, conversion_start, put_start, r, v, S, AT,
                           seed, coupon, redemption_price, time_remain_year,
                           num_runs, warmup_runs, kernel_type,
                           d_payoff_float, d_stockvalue_float, d_rngState);
                           //0: basic, 1: merged, 2: rolling_window, 3: rolling_window_1d, 4: rolling_window_1d_float, 5: merged_float
    // Copy results back (1D or 2D depending on kernel type)
    std::vector<double> payoff_host;
    if (is_1d_payoff) {
        payoff_host.resize(simulations_final);
    } else {
        payoff_host.resize(simulations_final * n_final);
    }
    checkRuntime(cudaMemcpy(payoff_host.data(), d_payoff, payoff_size, cudaMemcpyDeviceToHost));
    
    // Copy stock values back from GPU for final calculation
    std::vector<double> stockvalue_host(simulations_final * n_final);
    size_t stockvalue_size_final = simulations_final * n_final * sizeof(double);
    checkRuntime(cudaMemcpy(stockvalue_host.data(), d_stockvalue, stockvalue_size_final, cudaMemcpyDeviceToHost));
    
    // Print results summary
    std::cout << "\n=== Results Summary ===" << std::endl;

    // Compute average payoff (kernels now compute final payoff directly)
    double total_payoff = 0.0;
    for (int i = 0; i < simulations_final; i++) {
        double final_payoff;
        if (is_1d_payoff) {
            // 1D payoff array: payoff_host[i] contains final payoff
            final_payoff = payoff_host[i];
        } else {
            // 2D payoff array: payoff_host[i * n_final + (n_final - 1)] contains final payoff
            final_payoff = payoff_host[i * n_final + (n_final - 1)];
        }
        total_payoff += final_payoff;
    }
    
    double mean_payoff = total_payoff / simulations_final;
    double discounted_pv = mean_payoff * exp(-r * n_final / TRADING_DAYS_PER_YEAR);
    
    std::cout << "Mean final payoff: " << std::fixed << std::setprecision(6) << mean_payoff << std::endl;
    std::cout << "Present value (discounted): " << std::fixed << std::setprecision(6) << discounted_pv << std::endl;
    
    // Cleanup
    checkRuntime(cudaFree(d_stockvalue));
    checkRuntime(cudaFree(d_payoff));
    if (d_payoff_float != nullptr) {
        checkRuntime(cudaFree(d_payoff_float));
    }
    if (d_stockvalue_float != nullptr) {
        checkRuntime(cudaFree(d_stockvalue_float));
    }
    if (d_rngState != nullptr) {
        checkRuntime(cudaFree(d_rngState));
    }
    
    std::cout << "\nCalculation completed successfully!" << std::endl;
    
    return 0;
}
