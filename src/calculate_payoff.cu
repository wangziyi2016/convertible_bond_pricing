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
    PayoffKernelType kernel_type = PAYOFF_KERNEL_WITH_ROLLING_WINDOW;
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--simulations") == 0 && i + 1 < argc) {
            simulations = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--num-runs") == 0 && i + 1 < argc) {
            num_runs = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--kernel-type") == 0 && i + 1 < argc) {
            int kernel_type_int = std::atoi(argv[++i]);
            if (kernel_type_int >= 0 && kernel_type_int <= 2) {
                kernel_type = static_cast<PayoffKernelType>(kernel_type_int);
            } else {
                std::cerr << "Error: kernel-type must be 0, 1, or 2" << std::endl;
                return 1;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --simulations N             Number of simulation paths (default: 100000)\n"
                      << "  --num-runs N                Number of timed runs (default: 1)\n"
                      << "  --kernel-type N             Kernel type: 0=with_precomputed_paths, 1=with_path_generation, 2=with_rolling_window (default: 2)\n"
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
    // Allocate GPU memory for payoff
    double* d_payoff;
    size_t payoff_size = simulations_final * n_final * sizeof(double);
    checkRuntime(cudaMalloc(&d_payoff, payoff_size));
    
    // Initialize payoff to zero
    checkRuntime(cudaMemset(d_payoff, 0, payoff_size));
    profiling_calculate_payoff_kernel(simulations_final, n_final, d_stockvalue, d_payoff, 
                           strike_price, conversion_start, put_start, r, v, S, AT,
                           seed, num_runs, warmup_runs, kernel_type);
                           //0: basic, 1: merged
    // Copy results back
    std::vector<double> payoff_host(simulations_final * n_final);
    checkRuntime(cudaMemcpy(payoff_host.data(), d_payoff, payoff_size, cudaMemcpyDeviceToHost));
    
    // Copy stock values back from GPU for final calculation
    std::vector<double> stockvalue_host(simulations_final * n_final);
    size_t stockvalue_size_final = simulations_final * n_final * sizeof(double);
    checkRuntime(cudaMemcpy(stockvalue_host.data(), d_stockvalue, stockvalue_size_final, cudaMemcpyDeviceToHost));
    
    // Print results summary
    std::cout << "\n=== Results Summary ===" << std::endl;
    double conversion_ratio = 100 / strike_price;

    // Count non-zero payoffs
    int non_zero_count = 0;
    double total_payoff = 0.0;
    for (int i = 0; i < simulations_final; i++) {
        double final_payoff = payoff_host[i * n_final + (n_final - 1)];
        if (final_payoff > 0.0) {
            non_zero_count++;
            total_payoff += final_payoff;
        }else{
            double value = stockvalue_host[i * n_final + (n_final - 1)] * conversion_ratio + std::max(time_remain_year, 1.0) * coupon;
            final_payoff = std::min(std::max(value, redemption_price), std::numeric_limits<double>::infinity());
            total_payoff += final_payoff;
        }
    }
    
    double mean_payoff = total_payoff / simulations_final;
    double discounted_pv = mean_payoff * exp(r * -n_final / TRADING_DAYS_PER_YEAR);
    
    std::cout << "Simulations with early exercise: " << non_zero_count << " / " << simulations_final << std::endl;
    std::cout << "Mean final payoff: " << std::fixed << std::setprecision(6) << mean_payoff << std::endl;
    std::cout << "Present value (discounted): " << std::fixed << std::setprecision(6) << discounted_pv << std::endl;
    
    // Cleanup
    checkRuntime(cudaFree(d_stockvalue));
    checkRuntime(cudaFree(d_payoff));
    
    std::cout << "\nCalculation completed successfully!" << std::endl;
    
    return 0;
}
