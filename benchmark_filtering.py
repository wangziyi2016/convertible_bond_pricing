import numpy as np
import time
from main import (
    RANDOM_SEED,
    REDEMPTION_PERCENT,
    PUT_PERCENT,
    REDEMPTION_COUNT_PERIOD,
    REDEMPTION_TIME_PERIOD
)


def benchmark_filtering_operations(num_iterations=10000, array_size=30):
    """
    Benchmark different implementations of filtering operations.
    
    Parameters:
    -----------
    num_iterations : int
        Number of iterations to run for timing
    array_size : int
        Size of the test array (simulates REDEMPTION_TIME_PERIOD)
    """
    print("=" * 60)
    print("Benchmarking Filtering Operations")
    print("=" * 60)
    
    # Generate test data
    np.random.seed(RANDOM_SEED)
    test_data = np.random.randn(num_iterations, array_size) * 10 + 100  # Stock prices around 100
    strike = 100.0
    redemption_threshold = strike * REDEMPTION_PERCENT
    put_threshold = strike * PUT_PERCENT
    
    # Test 1: Redemption check (count only)
    print(f"\nTest 1: Redemption Check - Count Only (> {redemption_threshold:.2f})")
    print(f"  Array size: {array_size}, Iterations: {num_iterations}")
    
    # Method 1: List comprehension (original)
    start_time = time.perf_counter()
    method1_results = []
    for i in range(num_iterations):
        select = test_data[i]
        redemption_check = [x for x in select if x > redemption_threshold]
        method1_results.append(len(redemption_check))
    method1_time = time.perf_counter() - start_time
    
    # Method 2: NumPy sum on boolean mask
    start_time = time.perf_counter()
    method2_results = []
    for i in range(num_iterations):
        select = test_data[i]
        redemption_mask = select > redemption_threshold
        redemption_count = np.sum(redemption_mask)
        method2_results.append(redemption_count)
    method2_time = time.perf_counter() - start_time
    
    # Method 3: NumPy count_nonzero (optimized)
    start_time = time.perf_counter()
    method3_results = []
    for i in range(num_iterations):
        select = test_data[i]
        redemption_count = np.count_nonzero(select > redemption_threshold)
        method3_results.append(redemption_count)
    method3_time = time.perf_counter() - start_time
    
    # Method 4: Direct loop (for very small arrays)
    start_time = time.perf_counter()
    method4_results = []
    for i in range(num_iterations):
        select = test_data[i]
        count = 0
        for x in select:
            if x > redemption_threshold:
                count += 1
        method4_results.append(count)
    method4_time = time.perf_counter() - start_time
    
    # Verify all methods produce same results
    results_match = (np.array_equal(method1_results, method2_results) and
                    np.array_equal(method2_results, method3_results) and
                    np.array_equal(method3_results, method4_results))
    
    print(f"  Method 1 (list comprehension):     {method1_time*1000:.2f} ms")
    print(f"  Method 2 (np.sum on mask):         {method2_time*1000:.2f} ms  ({method1_time/method2_time:.2f}x)")
    print(f"  Method 3 (np.count_nonzero):       {method3_time*1000:.2f} ms  ({method1_time/method3_time:.2f}x) ⭐")
    print(f"  Method 4 (direct loop):            {method4_time*1000:.2f} ms  ({method1_time/method4_time:.2f}x)")
    print(f"  Results match: {results_match}")
    
    # Test 2: Put check (count only)
    print(f"\nTest 2: Put Check - Count Only (< {put_threshold:.2f})")
    print(f"  Array size: {array_size}, Iterations: {num_iterations}")
    
    # Method 1: List comprehension
    start_time = time.perf_counter()
    for i in range(num_iterations):
        select = test_data[i]
        put_check = [x for x in select if x < put_threshold]
        _ = len(put_check)
    method1_put_time = time.perf_counter() - start_time
    
    # Method 3: NumPy count_nonzero (optimized)
    start_time = time.perf_counter()
    for i in range(num_iterations):
        select = test_data[i]
        _ = np.count_nonzero(select < put_threshold)
    method3_put_time = time.perf_counter() - start_time
    
    speedup_put = method1_put_time / method3_put_time if method3_put_time > 0 else float('inf')
    
    print(f"  Method 1 (list comprehension):     {method1_put_time*1000:.2f} ms")
    print(f"  Method 3 (np.count_nonzero):       {method3_put_time*1000:.2f} ms  ({speedup_put:.2f}x) ⭐")
    
    # Test 3: Redemption check with mean calculation (realistic use case)
    print(f"\nTest 3: Redemption Check - Count + Mean (realistic)")
    print(f"  Array size: {array_size}, Iterations: {num_iterations}")
    
    # Method 1: List comprehension
    start_time = time.perf_counter()
    method1_mean_results = []
    for i in range(num_iterations):
        select = test_data[i]
        redemption_check = [x for x in select if x > redemption_threshold]
        if len(redemption_check) >= REDEMPTION_COUNT_PERIOD:
            method1_mean_results.append(np.mean(redemption_check))
        else:
            method1_mean_results.append(0)
    method1_mean_time = time.perf_counter() - start_time
    
    # Method 3: NumPy count_nonzero + mean
    start_time = time.perf_counter()
    method3_mean_results = []
    for i in range(num_iterations):
        select = test_data[i]
        redemption_mask = select > redemption_threshold
        redemption_count = np.count_nonzero(redemption_mask)
        if redemption_count >= REDEMPTION_COUNT_PERIOD:
            method3_mean_results.append(np.mean(select[redemption_mask]))
        else:
            method3_mean_results.append(0)
    method3_mean_time = time.perf_counter() - start_time
    
    speedup_mean = method1_mean_time / method3_mean_time if method3_mean_time > 0 else float('inf')
    
    print(f"  Method 1 (list comprehension):     {method1_mean_time*1000:.2f} ms")
    print(f"  Method 3 (np.count_nonzero):       {method3_mean_time*1000:.2f} ms  ({speedup_mean:.2f}x) ⭐")
    
    print("\n" + "=" * 60)
    print(f"Best Method: np.count_nonzero (Method 3)")
    print(f"Average Speedup: {(method1_time/method3_time + speedup_put + speedup_mean) / 3:.2f}x")
    print("=" * 60 + "\n")
    
    return {
        'redemption_speedup': method1_time / method3_time,
        'put_speedup': speedup_put,
        'mean_speedup': speedup_mean,
        'results_match': results_match
    }


if __name__ == '__main__':
    benchmark_filtering_operations(num_iterations=50000, array_size=REDEMPTION_TIME_PERIOD)

