#include <curand_kernel.h>
#include <math.h>
#include <cuda_runtime.h>
#include "check.hpp"

/**
 * GPU kernel to generate stock price paths using Geometric Brownian Motion
 * 
 * Each thread handles one simulation path. For each path, we:
 * 1. Generate random numbers using cuRAND
 * 2. Compute cumulative sum incrementally
 * 3. Apply GBM formula: S * exp(cumsum((r - 0.5*v^2)*AT + v*sqrt(AT)*Z))
 * 4. Set first time step to S
 * 
 * Output format: (simulations, n) - each row is a path, each column is a time step
 * 
 * @param simulations Number of simulation paths
 * @param n Number of time steps
 * @param stockvalue Output array of shape (simulations, n)
 * @param S Spot price (initial stock price)
 * @param r Risk-free rate
 * @param v Volatility
 * @param AT Time step (1 / TIME_STEP_DENOMINATOR)
 * @param seed Random seed for cuRAND
 */
__global__ void generate_stock_paths_kernel(
    int simulations,
    int n,
    double* __restrict__ stockvalue,  // Output: (simulations, n)
    double S,
    double r,
    double v,
    double AT,
    unsigned long long seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= simulations) return;

    // Initialize RNG state for this path
    curandStatePhilox4_32_10_t state;
    curand_init(seed, i, 0, &state);
    // curand_init(seed, threadIdx.x, 0, &state);
    // curand_init(blockIdx.x  , threadIdx.x, 0, &state);
    // curand_init(blockIdx.x + gridDim.x * device_id, threadIdx.x, 0, &rngState[tid]);


    // Precompute constants
    double drift = (r - 0.5 * v * v) * AT;
    double diffusion = v * sqrt(AT);
    
    // Pointer to this path's data
    double* path = stockvalue + i * n;
    
    // Initialize first time step
    
    // Cumulative sum accumulator
    double cumsum = 0.0;
    
    // Generate path for remaining time steps
    for (int j = 0; j < n; ++j) {
        // Generate standard normal random number
        // stockvalue = S * np.exp(np.cumsum((r - 0.5 * v ** 2) * AT +v * math.sqrt(AT) *np.random.standard_normal((n, simulations)), axis=0))
        double Z = curand_normal_double(&state);
        
        // Update cumulative sum: (r - 0.5*v^2)*AT + v*sqrt(AT)*Z
        cumsum += drift + diffusion * Z;
        // Apply GBM formula: S * exp(cumsum)
        path[j] = S * exp(cumsum);
    }
    path[0] = S;
}

/**
 * Launch function for stock path generation kernel
 * 
 * @param simulations Number of simulation paths
 * @param n Number of time steps
 * @param d_stockvalue Device pointer to output array (simulations, n)
 * @param S Spot price
 * @param r Risk-free rate
 * @param v Volatility
 * @param AT Time step
 * @param seed Random seed
 */
void launch_generate_stock_paths(
    int simulations,
    int n,
    double* d_stockvalue,
    double S,
    double r,
    double v,
    double AT,
    unsigned long long seed
) {
    int threads = 256;
    int blocks = (simulations + threads - 1) / threads;
    
    checkKernel(
        generate_stock_paths_kernel<<<blocks, threads>>>(
            simulations,
            n,
            d_stockvalue,
            S,
            r,
            v,
            AT,
            seed
        )
    );
}

