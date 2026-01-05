#ifndef __GENERATE_STOCK_PATHS_HPP__
#define __GENERATE_STOCK_PATHS_HPP__

#include <cuda_runtime.h>

/**
 * Launch function for stock path generation kernel
 * 
 * @param simulations Number of simulation paths
 * @param n Number of time steps
 * @param d_stockvalue Device pointer to output array (simulations, n)
 * @param S Spot price
 * @param r Risk-free rate
 * @param v Volatility
 * @param AT Time step (1 / TIME_STEP_DENOMINATOR)
 * @param seed Random seed for cuRAND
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
);

#endif  // __GENERATE_STOCK_PATHS_HPP__

