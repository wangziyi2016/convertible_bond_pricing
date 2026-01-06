#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include "generate_stock_paths.hpp"
#include "check.hpp"
#include "tensor.hpp"

class GenerateStockPathsTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Default test parameters
        simulations = 10000;
        n = 100;
        S = 100.0;  // Spot price
        r = 0.05;   // Risk-free rate
        v = 0.2;    // Volatility
        AT = 1.0 / 252.0;  // Time step (1 / TIME_STEP_DENOMINATOR)
        seed = 42ULL;
        
        // Allocate GPU memory
        size_t size = simulations * n * sizeof(double);
        checkRuntime(cudaMalloc(&d_stockvalue, size));
    }
    
    void TearDown() override {
        if (d_stockvalue) {
            checkRuntime(cudaFree(d_stockvalue));
            d_stockvalue = nullptr;
        }
    }
    
    void GeneratePaths() {
        launch_generate_stock_paths(simulations, n, d_stockvalue, S, r, v, AT, seed);
        
        // Copy results back to host
        stockvalue_host.resize(simulations * n);
        size_t size = simulations * n * sizeof(double);
        checkRuntime(cudaMemcpy(stockvalue_host.data(), d_stockvalue, size, cudaMemcpyDeviceToHost));
    }
    
    int simulations;
    int n;
    double S;
    double r;
    double v;
    double AT;
    unsigned long long seed;
    double* d_stockvalue = nullptr;
    std::vector<double> stockvalue_host;
};

// Test that all paths start with the spot price
TEST_F(GenerateStockPathsTest, AllPathsStartWithSpotPrice) {
    GeneratePaths();
    
    for (int i = 0; i < simulations; i++) {
        double initial_price = stockvalue_host[i * n + 0];
        EXPECT_NEAR(initial_price, S, 1e-10) 
            << "Path " << i << " should start with spot price " << S;
    }
}

// Test that paths are positive (stock prices cannot be negative)
TEST_F(GenerateStockPathsTest, AllPricesArePositive) {
    GeneratePaths();
    
    for (int i = 0; i < simulations * n; i++) {
        EXPECT_GT(stockvalue_host[i], 0.0) 
            << "All stock prices must be positive, found " << stockvalue_host[i];
    }
}

// Test that paths are monotonically increasing in expectation
// The mean final price should be close to S * exp(r * T)
TEST_F(GenerateStockPathsTest, MeanFinalPriceMatchesExpected) {
    GeneratePaths();
    
    double sum = 0.0;
    for (int i = 0; i < simulations; i++) {
        double final_price = stockvalue_host[i * n + (n - 1)];
        sum += final_price;
    }
    double mean = sum / simulations;
    double expected = S * exp(r * n * AT);
    
    // Allow 5% tolerance for Monte Carlo error
    double tolerance = expected * 0.05;
    EXPECT_NEAR(mean, expected, tolerance)
        << "Mean final price should be close to expected value";
}

// Test that paths have reasonable variance
// The standard deviation should be proportional to volatility
TEST_F(GenerateStockPathsTest, VarianceIsReasonable) {
    GeneratePaths();
    
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int i = 0; i < simulations; i++) {
        double final_price = stockvalue_host[i * n + (n - 1)];
        sum += final_price;
        sum_sq += final_price * final_price;
    }
    double mean = sum / simulations;
    double variance = (sum_sq / simulations) - (mean * mean);
    double std_dev = sqrt(variance);
    
    // Standard deviation should be positive and reasonable
    EXPECT_GT(std_dev, 0.0) << "Standard deviation should be positive";
    
    // For GBM, the coefficient of variation should be related to volatility
    double cv = std_dev / mean;
    // With v=0.2, T=100/252, we expect CV around 0.2*sqrt(100/252) ≈ 0.126
    // Allow a wide range for Monte Carlo variance
    EXPECT_GT(cv, 0.05) << "Coefficient of variation seems too small";
    EXPECT_LT(cv, 0.5) << "Coefficient of variation seems too large";
}

// Test that different seeds produce different results
TEST_F(GenerateStockPathsTest, DifferentSeedsProduceDifferentPaths) {
    // Generate paths with seed 42
    seed = 42ULL;
    GeneratePaths();
    std::vector<double> paths_seed42 = stockvalue_host;
    
    // Generate paths with seed 123
    seed = 123ULL;
    GeneratePaths();
    std::vector<double> paths_seed123 = stockvalue_host;
    
    // Check that at least some values are different
    bool found_difference = false;
    for (size_t i = 0; i < paths_seed42.size(); i++) {
        if (std::abs(paths_seed42[i] - paths_seed123[i]) > 1e-10) {
            found_difference = true;
            break;
        }
    }
    EXPECT_TRUE(found_difference) << "Different seeds should produce different paths";
}

// Test that paths are continuous (no jumps that are too large)
// This is a sanity check - GBM paths should be continuous
TEST_F(GenerateStockPathsTest, PathsAreContinuous) {
    GeneratePaths();
    
    // Check that consecutive time steps don't have unreasonably large jumps
    // For a reasonable time step, the change should be bounded
    double max_jump_ratio = 0.0;
    for (int i = 0; i < simulations; i++) {
        for (int j = 1; j < n; j++) {
            double prev = stockvalue_host[i * n + (j - 1)];
            double curr = stockvalue_host[i * n + j];
            double jump_ratio = std::abs(curr - prev) / prev;
            max_jump_ratio = std::max(max_jump_ratio, jump_ratio);
        }
    }
    
    // With AT = 1/252 and v = 0.2, a 5-sigma move would be about 0.2*sqrt(1/252)*5 ≈ 0.063
    // Allow some margin for extreme events
    EXPECT_LT(max_jump_ratio, 0.2) << "Found unreasonably large price jump: " << max_jump_ratio;
}

// Test with different parameters
TEST_F(GenerateStockPathsTest, DifferentParameters) {
    // Test with higher volatility
    v = 0.4;
    S = 50.0;
    r = 0.03;
    
    GeneratePaths();
    
    // All paths should still start with spot price
    for (int i = 0; i < simulations; i++) {
        EXPECT_NEAR(stockvalue_host[i * n + 0], S, 1e-10);
    }
    
    // All prices should be positive
    for (int i = 0; i < simulations * n; i++) {
        EXPECT_GT(stockvalue_host[i], 0.0);
    }
}

// Test edge case: single time step
TEST_F(GenerateStockPathsTest, SingleTimeStep) {
    n = 1;
    simulations = 100;
    
    // Reallocate memory
    if (d_stockvalue) {
        checkRuntime(cudaFree(d_stockvalue));
    }
    size_t size = simulations * n * sizeof(double);
    checkRuntime(cudaMalloc(&d_stockvalue, size));
    
    GeneratePaths();
    
    // All paths should equal spot price
    for (int i = 0; i < simulations; i++) {
        EXPECT_NEAR(stockvalue_host[i], S, 1e-10);
    }
}

// Test edge case: small number of simulations
TEST_F(GenerateStockPathsTest, SmallNumberOfSimulations) {
    simulations = 10;
    n = 50;
    
    // Reallocate memory
    if (d_stockvalue) {
        checkRuntime(cudaFree(d_stockvalue));
    }
    size_t size = simulations * n * sizeof(double);
    checkRuntime(cudaMalloc(&d_stockvalue, size));
    
    GeneratePaths();
    
    // Should still work correctly
    for (int i = 0; i < simulations; i++) {
        EXPECT_NEAR(stockvalue_host[i * n + 0], S, 1e-10);
        EXPECT_GT(stockvalue_host[i * n + (n - 1)], 0.0);
    }
}

