#include <curand_kernel.h>
#include <math.h>
#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include "check.hpp"
#include "generate_stock_paths.hpp"
#include "payoff_kernels.hpp"

__global__ void rngSetupStates(curandStatePhilox4_32_10_t *rngState, unsigned long long seed)
{
    // determine global thread id
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    // Each threadblock gets different seed,
    // Threads within a threadblock get different sequence numbers
    curand_init(seed + blockIdx.x, threadIdx.x, 0, &rngState[tid]);
}

__global__ void compute_payoff_with_path_generation_kernel(
    int simulations,
    int n,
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
    double* payoff,      // [simulations * n]
    double* stockvalue   // [simulations * n]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= simulations) return;

    // --- RNG ---
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, tid, 0, &rng);

    double strike = strike_price;
    double conversion_ratio = 100.0 / strike;

    const double drift = (r - 0.5 * v * v) * AT;
    const double vol = v * sqrt(AT);

    // --- Step 1: generate stock path ---
    stockvalue[tid * n] = S;
    for (int j = 1; j < n; ++j) {
        double z = curand_normal_double(&rng);
        stockvalue[tid * n + j] =
            stockvalue[tid * n + j - 1] * exp(drift + vol * z);
    }

    // --- Step 2: payoff logic ---
    for (int j = conversion_start; j < n; ++j) {
        // redemption window
        int redemption_count = 0;
        double redemption_sum = 0.0;
        double redemption_threshold = strike * REDEMPTION_PERCENT;

        for (int k = j - REDEMPTION_TIME_PERIOD; k < j; ++k) {
            double val = stockvalue[tid * n + k];
            if (val > redemption_threshold) {
                redemption_sum += val;
                redemption_count++;
            }
        }

        if (redemption_count >= REDEMPTION_COUNT_PERIOD) {
            double p = (redemption_sum / redemption_count) * conversion_ratio;
            payoff[tid * n + j] = p;
            payoff[tid * n + (n - 1)] =
                p * exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
            return;
        }

        // put / reset
        if (j > put_start) {
            int put_count = 0;
            double put_threshold = strike * PUT_PERCENT;

            for (int k = j - PUT_CHECK_PERIOD; k < j; ++k) {
                if (stockvalue[tid * n + k] < put_threshold)
                    put_count++;
            }

            if (put_count == PUT_CHECK_PERIOD) {
                double prob = curand_uniform_double(&rng);
                if (prob >= RESET_PROVISION_PROBABILITY_THRESHOLD) {
                    payoff[tid * n + j] = PUT_PRICE;
                    payoff[tid * n + (n - 1)] =
                        PUT_PRICE * exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                    return;
                } else {
                    // reset strike
                    double sum = 0.0;
                    for (int k = j - RESET_PROVISION_WINDOW; k < j; ++k)
                        sum += stockvalue[tid * n + k];

                    double new_strike =
                        (sum / RESET_PROVISION_WINDOW) *
                        RESET_PROVISION_MULTIPLIER;

                    strike = min(strike, new_strike);
                    conversion_ratio = 100.0 / strike;
                }
            }
        }
    }
    
    // If no early exercise, compute final payoff
    double final_stock_price = stockvalue[tid * n + (n - 1)];
    double value = final_stock_price * conversion_ratio + max(time_remain_year, 1.0) * coupon;
    double final_payoff = min(max(value, redemption_price), INFINITY);
    payoff[tid * n + (n - 1)] = final_payoff;
}


__global__ void compute_payoff_with_path_generation_kernel_float(
    int simulations,
    int n,
    float strike_price,
    int conversion_start,
    int put_start,
    float r,
    float v,
    float S,
    float AT,
    unsigned long long seed,
    float coupon,
    float redemption_price,
    float time_remain_year,
    float* payoff,      // [simulations * n]
    float* stockvalue   // [simulations * n]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= simulations) return;

    // --- RNG ---
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, tid, 0, &rng);

    float strike = strike_price;
    float conversion_ratio = 100.0f / strike;

    const float drift = (r - 0.5f * v * v) * AT;
    const float vol = v * sqrtf(AT);

    // --- Step 1: generate stock path ---
    stockvalue[tid * n] = S;
    for (int j = 1; j < n; ++j) {
        float z = curand_normal(&rng);
        stockvalue[tid * n + j] =
            stockvalue[tid * n + j - 1] * expf(drift + vol * z);
    }

    // --- Step 2: payoff logic ---
    for (int j = conversion_start; j < n; ++j) {
        // redemption window
        int redemption_count = 0;
        float redemption_sum = 0.0f;
        float redemption_threshold = strike * REDEMPTION_PERCENT;

        for (int k = j - REDEMPTION_TIME_PERIOD; k < j; ++k) {
            float val = stockvalue[tid * n + k];
            if (val > redemption_threshold) {
                redemption_sum += val;
                redemption_count++;
            }
        }

        if (redemption_count >= REDEMPTION_COUNT_PERIOD) {
            float p = (redemption_sum / redemption_count) * conversion_ratio;
            payoff[tid * n + j] = p;
            payoff[tid * n + (n - 1)] =
                p * expf(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
            return;
        }

        // put / reset
        if (j > put_start) {
            int put_count = 0;
            float put_threshold = strike * PUT_PERCENT;

            for (int k = j - PUT_CHECK_PERIOD; k < j; ++k) {
                if (stockvalue[tid * n + k] < put_threshold)
                    put_count++;
            }

            if (put_count == PUT_CHECK_PERIOD) {
                float prob = curand_uniform(&rng);
                if (prob >= RESET_PROVISION_PROBABILITY_THRESHOLD) {
                    payoff[tid * n + j] = PUT_PRICE;
                    payoff[tid * n + (n - 1)] =
                        PUT_PRICE * expf(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                    return;
                } else {
                    // reset strike
                    float sum = 0.0f;
                    for (int k = j - RESET_PROVISION_WINDOW; k < j; ++k)
                        sum += stockvalue[tid * n + k];

                    float new_strike =
                        (sum / RESET_PROVISION_WINDOW) *
                        RESET_PROVISION_MULTIPLIER;

                    strike = min(strike, new_strike);
                    conversion_ratio = 100.0f / strike;
                }
            }
        }
    }
    
    // If no early exercise, compute final payoff
    float final_stock_price = stockvalue[tid * n + (n - 1)];
    float value = final_stock_price * conversion_ratio + max(time_remain_year, 1.0f) * coupon;
    float final_payoff = min(max(value, redemption_price), INFINITY);
    payoff[tid * n + (n - 1)] = final_payoff;
}


__global__ void compute_payoff_with_rolling_window_kernel(
    int simulations,
    int n,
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
    double* payoff,        // [simulations * n]
    double* stockvalue     // [simulations * n]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= simulations) return;

    // ---------------- RNG ----------------
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, tid, 0, &rng);

    // ---------------- Constants ----------------
    double drift = (r - 0.5 * v * v) * AT;
    double vol   = v * sqrt(AT);

    // ---------------- Per-path state ----------------
    double strike = strike_price;
    double conversion_ratio = 100.0 / strike;

    // ---------------- Rolling window ----------------
    double window[REDEMPTION_TIME_PERIOD];
    int wpos = 0;          // index of oldest element
    int filled = 0;        // number of valid elements

    // ---------------- Initial price ----------------
    double prev_price = S;
    stockvalue[tid * n] = S;

    // ---------------- Time loop ----------------
    for (int j = 1; j < n; ++j) {
        // Generate next price
        double z = curand_normal_double(&rng);
        double price = prev_price * exp(drift + vol * z);
        prev_price = price;

        // Save full stock path (for later stages)
        stockvalue[tid * n + j] = price;

        // Update rolling window
        window[wpos] = price;
        wpos = (wpos + 1) % REDEMPTION_TIME_PERIOD;
        if (filled < REDEMPTION_TIME_PERIOD)
            filled++;

        // Conversion not allowed yet
        if (j < conversion_start)
            continue;

        // ---------------- Redemption logic ----------------
        if (filled >= REDEMPTION_TIME_PERIOD) {
            int redemption_count = 0;
            double redemption_sum = 0.0;
            double redemption_threshold = strike * REDEMPTION_PERCENT;

            // Chronological: [j-W, ..., j-1]
            for (int k = 0; k < REDEMPTION_TIME_PERIOD; ++k) {
                int idx = (wpos + k) % REDEMPTION_TIME_PERIOD;
                double val = window[idx];
                if (val > redemption_threshold) {
                    redemption_sum += val;
                    redemption_count++;
                }
            }

            if (redemption_count >= REDEMPTION_COUNT_PERIOD) {
                double p = (redemption_sum / redemption_count) * conversion_ratio;
                payoff[tid * n + j] = p;
                payoff[tid * n + (n - 1)] =
                    p * exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                return;
            }
        }

        // ---------------- Put / reset logic ----------------
        if (j > put_start && filled >= PUT_CHECK_PERIOD) {
            int put_count = 0;
            double put_threshold = strike * PUT_PERCENT;

            // Last PUT_CHECK_PERIOD prices
            for (int k = 0; k < PUT_CHECK_PERIOD; ++k) {
                int idx =
                    (wpos - 1 - k + REDEMPTION_TIME_PERIOD)
                    % REDEMPTION_TIME_PERIOD;
                if (window[idx] < put_threshold)
                    put_count++;
            }

            if (put_count == PUT_CHECK_PERIOD) {
                double prob = curand_uniform_double(&rng);
                if (prob >= RESET_PROVISION_PROBABILITY_THRESHOLD) {
                    payoff[tid * n + j] = PUT_PRICE;
                    payoff[tid * n + (n - 1)] =
                        PUT_PRICE * exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                    return;
                } else {
                    // Reset strike using most recent RESET_PROVISION_WINDOW prices
                    double sum = 0.0;
                    for (int k = 0; k < RESET_PROVISION_WINDOW; ++k) {
                        int idx =
                            (wpos - 1 - k + REDEMPTION_TIME_PERIOD)
                            % REDEMPTION_TIME_PERIOD;
                        sum += window[idx];
                    }

                    double new_strike =
                        (sum / RESET_PROVISION_WINDOW)
                        * RESET_PROVISION_MULTIPLIER;

                    strike = min(strike, new_strike);
                    conversion_ratio = 100.0 / strike;
                }
            }
        }
    }
    
    // If no early exercise, compute final payoff
    double final_stock_price = stockvalue[tid * n + (n - 1)];
    double value = final_stock_price * conversion_ratio + max(time_remain_year, 1.0) * coupon;
    double final_payoff = min(max(value, redemption_price), INFINITY);
    payoff[tid * n + (n - 1)] = final_payoff;
}


__global__ void compute_payoff_with_rolling_window_1d_kernel(
    int simulations,
    int n,
    double strike_price,
    int conversion_start,
    int put_start,
    double r,
    double v,
    double S,
    double AT,
    curandStatePhilox4_32_10_t* rngState,
    double coupon,
    double redemption_price,
    double time_remain_year,
    double* payoff        // [simulations] - only final payoff
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= simulations) return;

    // ---------------- RNG ----------------
    curandStatePhilox4_32_10_t rng = rngState[tid];

    // ---------------- Constants ----------------
    double drift = (r - 0.5 * v * v) * AT;
    double vol   = v * sqrt(AT);

    // ---------------- Per-path state ----------------
    double strike = strike_price;
    double conversion_ratio = 100.0 / strike;

    // ---------------- Rolling window ----------------
    double window[REDEMPTION_TIME_PERIOD];
    int wpos = 0;          // index of oldest element
    int filled = 0;        // number of valid elements

    // ---------------- Initial price ----------------
    double prev_price = S;
    
    // Initialize window with initial price
    window[wpos] = S;
    wpos = (wpos + 1) % REDEMPTION_TIME_PERIOD;
    filled = 1;

    // ---------------- Time loop ----------------
    for (int j = 1; j < n; ++j) {
        // Generate next price
        double z = curand_normal_double(&rng);
        double price = prev_price * exp(drift + vol * z);
        prev_price = price;

        // Update rolling window
        window[wpos] = price;
        wpos = (wpos + 1) % REDEMPTION_TIME_PERIOD;
        if (filled < REDEMPTION_TIME_PERIOD)
            filled++;

        // Conversion not allowed yet
        if (j < conversion_start)
            continue;

        // ---------------- Redemption logic ----------------
        if (filled >= REDEMPTION_TIME_PERIOD) {
            int redemption_count = 0;
            double redemption_sum = 0.0;
            double redemption_threshold = strike * REDEMPTION_PERCENT;

            // Chronological: [j-W, ..., j-1]
            for (int k = 0; k < REDEMPTION_TIME_PERIOD; ++k) {
                int idx = (wpos + k) % REDEMPTION_TIME_PERIOD;
                double val = window[idx];
                if (val > redemption_threshold) {
                    redemption_sum += val;
                    redemption_count++;
                }
            }

            if (redemption_count >= REDEMPTION_COUNT_PERIOD) {
                double p = (redemption_sum / redemption_count) * conversion_ratio;
                // Only save final payoff at n-1
                payoff[tid] = p * exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                return;
            }
        }

        // ---------------- Put / reset logic ----------------
        if (j > put_start && filled >= PUT_CHECK_PERIOD) {
            int put_count = 0;
            double put_threshold = strike * PUT_PERCENT;

            // Last PUT_CHECK_PERIOD prices
            #pragma unroll
            for (int k = 0; k < PUT_CHECK_PERIOD; ++k) {
                int idx =
                    (wpos - 1 - k + REDEMPTION_TIME_PERIOD)
                    % REDEMPTION_TIME_PERIOD;
                if (window[idx] < put_threshold)
                    put_count++;
            }

            if (put_count == PUT_CHECK_PERIOD) {
                double prob = curand_uniform_double(&rng);
                if (prob >= RESET_PROVISION_PROBABILITY_THRESHOLD) {
                    // Only save final payoff at n-1
                    payoff[tid] = PUT_PRICE * exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                    return;
                } else {
                    // Reset strike using most recent RESET_PROVISION_WINDOW prices
                    double sum = 0.0;
                    #pragma unroll
                    for (int k = 0; k < RESET_PROVISION_WINDOW; ++k) {
                        int idx =
                            (wpos - 1 - k + REDEMPTION_TIME_PERIOD)
                            % REDEMPTION_TIME_PERIOD;
                        sum += window[idx];
                    }

                    double new_strike =
                        (sum / RESET_PROVISION_WINDOW)
                        * RESET_PROVISION_MULTIPLIER;

                    strike = min(strike, new_strike);
                    conversion_ratio = 100.0 / strike;
                }
            }
        }
    }
    
    // If no early exercise, compute final payoff using the last price
    double final_stock_price = prev_price;
    double value = final_stock_price * conversion_ratio + max(time_remain_year, 1.0) * coupon;
    double final_payoff = min(max(value, redemption_price), INFINITY);
    payoff[tid] = final_payoff;
}


__global__ void compute_payoff_with_rolling_window_1d_kernel_float(
    int simulations,
    int n,
    float strike_price,
    int conversion_start,
    int put_start,
    float r,
    float v,
    float S,
    float AT,
    curandStatePhilox4_32_10_t* rngState,
    float coupon,
    float redemption_price,
    float time_remain_year,
    float* payoff        // [simulations] - only final payoff
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= simulations) return;

    // ---------------- RNG ----------------
    curandStatePhilox4_32_10_t rng = rngState[tid];

    // ---------------- Constants ----------------
    float drift = (r - 0.5f * v * v) * AT;
    float vol   = v * sqrtf(AT);

    // ---------------- Per-path state ----------------
    float strike = strike_price;
    float conversion_ratio = 100.0f / strike;

    // ---------------- Rolling window ----------------
    float window[REDEMPTION_TIME_PERIOD];
    int wpos = 0;          // index of oldest element
    int filled = 0;        // number of valid elements

    // ---------------- Initial price ----------------
    float prev_price = S;
    
    // Initialize window with initial price
    window[wpos] = S;
    wpos = (wpos + 1) % REDEMPTION_TIME_PERIOD;
    filled = 1;

    // ---------------- Time loop ----------------
    for (int j = 1; j < n; ++j) {
        // Generate next price
        float z = curand_normal(&rng);
        float price = prev_price * expf(drift + vol * z);
        prev_price = price;

        // Update rolling window
        window[wpos] = price;
        wpos = (wpos + 1) % REDEMPTION_TIME_PERIOD;
        if (filled < REDEMPTION_TIME_PERIOD)
            filled++;

        // Conversion not allowed yet
        if (j < conversion_start)
            continue;

        // ---------------- Redemption logic ----------------
        if (filled >= REDEMPTION_TIME_PERIOD) {
            int redemption_count = 0;
            float redemption_sum = 0.0f;
            float redemption_threshold = strike * REDEMPTION_PERCENT;

            // Chronological: [j-W, ..., j-1]
            for (int k = 0; k < REDEMPTION_TIME_PERIOD; ++k) {
                int idx = (wpos + k) % REDEMPTION_TIME_PERIOD;
                float val = window[idx];
                if (val > redemption_threshold) {
                    redemption_sum += val;
                    redemption_count++;
                }
            }

            if (redemption_count >= REDEMPTION_COUNT_PERIOD) {
                float p = (redemption_sum / redemption_count) * conversion_ratio;
                // Only save final payoff at n-1
                payoff[tid] = p * expf(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                return;
            }
        }

        // ---------------- Put / reset logic ----------------
        if (j > put_start && filled >= PUT_CHECK_PERIOD) {
            int put_count = 0;
            float put_threshold = strike * PUT_PERCENT;

            // Last PUT_CHECK_PERIOD prices
            #pragma unroll
            for (int k = 0; k < PUT_CHECK_PERIOD; ++k) {
                int idx =
                    (wpos - 1 - k + REDEMPTION_TIME_PERIOD)
                    % REDEMPTION_TIME_PERIOD;
                if (window[idx] < put_threshold)
                    put_count++;
            }

            if (put_count == PUT_CHECK_PERIOD) {
                float prob = curand_uniform(&rng);
                if (prob >= RESET_PROVISION_PROBABILITY_THRESHOLD) {
                    // Only save final payoff at n-1
                    payoff[tid] = PUT_PRICE * expf(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR);
                    return;
                } else {
                    // Reset strike using most recent RESET_PROVISION_WINDOW prices
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < RESET_PROVISION_WINDOW; ++k) {
                        int idx =
                            (wpos - 1 - k + REDEMPTION_TIME_PERIOD)
                            % REDEMPTION_TIME_PERIOD;
                        sum += window[idx];
                    }

                    float new_strike =
                        (sum / RESET_PROVISION_WINDOW)
                        * RESET_PROVISION_MULTIPLIER;

                    strike = min(strike, new_strike);
                    conversion_ratio = 100.0f / strike;
                }
            }
        }
    }
    
    // If no early exercise, compute final payoff using the last price
    float final_stock_price = prev_price;
    float value = final_stock_price * conversion_ratio + max(time_remain_year, 1.0f) * coupon;
    float final_payoff = min(max(value, redemption_price), INFINITY);
    payoff[tid] = final_payoff;
}


__global__ void convert_float_to_double_kernel(
    int n,
    const float* __restrict__ input,
    double* __restrict__ output
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        output[tid] = static_cast<double>(input[tid]);
    }
}


__global__ void compute_payoff_with_precomputed_paths_kernel(
    int simulations,
    int n,
    const double* __restrict__ stockvalue, // (simulations, n)
    double* __restrict__ payoff,            // (simulations, n)
    double strike_price,
    int conversion_start,
    int put_start,
    double r,
    unsigned long long seed,
    double coupon,
    double redemption_price,
    double time_remain_year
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
            return;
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
                    return;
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
    
    // If no early exercise, compute final payoff
    double final_stock_price = stockvalue_ptr[n - 1];
    double value = final_stock_price * conversion_ratio + max(time_remain_year, 1.0) * coupon;
    double final_payoff = min(max(value, redemption_price), INFINITY);
    payoff[i * n + (n - 1)] = final_payoff;
}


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
    PayoffKernelType kernel_type,
    float* d_payoff_float,
    float* d_stockvalue_float,
    void* d_rngState
) {
    int threads = 64;
    int blocks = (simulations + threads - 1) / threads;

    if (kernel_type == PAYOFF_KERNEL_WITH_PRECOMPUTED_PATHS) {
        // Generate paths separately, then compute payoff from pre-computed paths
        launch_generate_stock_paths(simulations, n, d_stockvalue, S, r, v, AT, seed);
        checkKernel(
            compute_payoff_with_precomputed_paths_kernel<<<blocks, threads>>>(
                simulations,
                n,
                d_stockvalue,
                d_payoff,
                strike_price,
                conversion_start,
                put_start,
                r, seed,
                coupon,
                redemption_price,
                time_remain_year
            )
        );
    }
    else if (kernel_type == PAYOFF_KERNEL_WITH_PATH_GENERATION) {
        // Generate paths and compute payoff in one kernel
        checkKernel(
            compute_payoff_with_path_generation_kernel<<<blocks, threads>>>(
                simulations,
                n,
                strike_price,
                conversion_start,
                put_start,
                r,
                v,
                S,
                AT,
                seed,
                coupon,
                redemption_price,
                time_remain_year,
                d_payoff,   
                d_stockvalue
            )
        );
    }
    else if (kernel_type == PAYOFF_KERNEL_WITH_PATH_GENERATION_FLOAT) {
        // Generate paths and compute payoff in one kernel using float precision
        // Note: d_payoff_float and d_stockvalue_float must be pre-allocated by caller
        
        // Convert input parameters from double to float
        float strike_price_f = static_cast<float>(strike_price);
        float r_f = static_cast<float>(r);
        float v_f = static_cast<float>(v);
        float S_f = static_cast<float>(S);
        float AT_f = static_cast<float>(AT);
        float coupon_f = static_cast<float>(coupon);
        float redemption_price_f = static_cast<float>(redemption_price);
        float time_remain_year_f = static_cast<float>(time_remain_year);
        
        // Compute payoff with float kernel
        checkKernel(
            compute_payoff_with_path_generation_kernel_float<<<blocks, threads>>>(
                simulations,
                n,
                strike_price_f,
                conversion_start,
                put_start,
                r_f,
                v_f,
                S_f,
                AT_f,
                seed,
                coupon_f,
                redemption_price_f,
                time_remain_year_f,
                d_payoff_float,   
                d_stockvalue_float
            )
        );
        
        // Convert float results back to double
        int total_elements = simulations * n;
        int convert_threads = 256;
        int convert_blocks = (total_elements + convert_threads - 1) / convert_threads;
        
        checkKernel(
            convert_float_to_double_kernel<<<convert_blocks, convert_threads>>>(
                total_elements,
                d_payoff_float,
                d_payoff
            )
        );
        
        checkKernel(
            convert_float_to_double_kernel<<<convert_blocks, convert_threads>>>(
                total_elements,
                d_stockvalue_float,
                d_stockvalue
            )
        );
        
        // Note: float arrays are freed by caller
    }
    else if (kernel_type == PAYOFF_KERNEL_WITH_ROLLING_WINDOW) {
        // Compute payoff with rolling window optimization
        checkKernel(
            compute_payoff_with_rolling_window_kernel<<<blocks, threads>>>(
                simulations,
                n,
                strike_price,
                conversion_start,
                put_start,
                r,
                v,
                S,  
                AT,
                seed,
                coupon,
                redemption_price,
                time_remain_year,
                d_payoff,
                d_stockvalue
            )
        );
    }
    else if (kernel_type == PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D) {
        // Compute payoff with rolling window optimization, only save final payoff (1D)
        
        // Allocate device memory for random states
        curandStatePhilox4_32_10_t* d_rngState;
        size_t rngState_size = simulations * sizeof(curandStatePhilox4_32_10_t);
        checkRuntime(cudaMalloc(&d_rngState, rngState_size));
        
        // Initialize random states
        checkKernel(
            rngSetupStates<<<blocks, threads>>>(
                d_rngState,
                seed
            )
        );
        
        // Compute payoff with pre-initialized random states
        checkKernel(
            compute_payoff_with_rolling_window_1d_kernel<<<blocks, threads>>>(
                simulations,
                n,
                strike_price,
                conversion_start,
                put_start,
                r,
                v,
                S,  
                AT,
                d_rngState,
                coupon,
                redemption_price,
                time_remain_year,
                d_payoff
            )
        );
        
        // Free random state memory
        checkRuntime(cudaFree(d_rngState));
    }
    else if (kernel_type == PAYOFF_KERNEL_WITH_ROLLING_WINDOW_1D_FLOAT) {
        // Compute payoff with rolling window optimization using float precision, only save final payoff (1D)
        // Note: d_payoff_float and d_rngState must be pre-allocated by caller
        
        // Cast d_rngState to proper type
        curandStatePhilox4_32_10_t* rngState = static_cast<curandStatePhilox4_32_10_t*>(d_rngState);
        
        // Initialize random states
        checkKernel(
            rngSetupStates<<<blocks, threads>>>(
                rngState,
                seed
            )
        );
        
        // Convert input parameters from double to float
        float strike_price_f = static_cast<float>(strike_price);
        float r_f = static_cast<float>(r);
        float v_f = static_cast<float>(v);
        float S_f = static_cast<float>(S);
        float AT_f = static_cast<float>(AT);
        float coupon_f = static_cast<float>(coupon);
        float redemption_price_f = static_cast<float>(redemption_price);
        float time_remain_year_f = static_cast<float>(time_remain_year);
        
        // Compute payoff with float kernel
        checkKernel(
            compute_payoff_with_rolling_window_1d_kernel_float<<<blocks, threads>>>(
                simulations,
                n,
                strike_price_f,
                conversion_start,
                put_start,
                r_f,
                v_f,
                S_f,  
                AT_f,
                rngState,
                coupon_f,
                redemption_price_f,
                time_remain_year_f,
                d_payoff_float
            )
        );
        
        // Convert float results back to double
        checkKernel(
            convert_float_to_double_kernel<<<blocks, threads>>>(
                simulations,
                d_payoff_float,
                d_payoff
            )
        );
        
        // Note: float arrays and RNG state are freed by caller
    }
}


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
    int num_runs,
    int warmup_runs,
    PayoffKernelType kernel_type,
    float* d_payoff_float,
    float* d_stockvalue_float,
    void* d_rngState
) {
    // Timed runs
    if (num_runs > 1) {
        // Multiple runs with timing
        // Warmup runs
        for (int i = 0; i < warmup_runs; ++i) {
            launch_calculate_payoff_kernel(simulations, n, d_stockvalue, d_payoff, strike_price, conversion_start, put_start, r, v, S, AT, seed, coupon, redemption_price, time_remain_year, kernel_type, d_payoff_float, d_stockvalue_float, d_rngState);
        }

        cudaEvent_t start, stop;
        checkRuntime(cudaEventCreate(&start));
        checkRuntime(cudaEventCreate(&stop));

        checkRuntime(cudaEventRecord(start));
        for (int i = 0; i < num_runs; ++i) {
            launch_calculate_payoff_kernel(simulations, n, d_stockvalue, d_payoff, strike_price, conversion_start, put_start, r, v, S, AT, seed, coupon, redemption_price, time_remain_year, kernel_type, d_payoff_float, d_stockvalue_float, d_rngState);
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
        launch_calculate_payoff_kernel(simulations, n, d_stockvalue, d_payoff, strike_price, conversion_start, put_start, r, v, S, AT, seed, coupon, redemption_price, time_remain_year, kernel_type, d_payoff_float, d_stockvalue_float, d_rngState);
    }
}

