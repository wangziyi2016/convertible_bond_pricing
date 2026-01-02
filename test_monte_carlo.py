import pandas as pd
from main import get_monte_carlo_price, load_bond_data


def test_get_monte_carlo_price():
    """
    Test case for get_monte_carlo_price function.
    Tests pricing for '联诚转债' on '2023-03-02' with 1000 simulations.
    """
    # Load and filter convertible bond data
    all = pd.read_parquet('all_convertible_bond.parquet')
    all = all[all['bond_type'] == 'cb']
    all = all[pd.isnull(all['stop_trading_date'])]
    all = all[all['value_date'] > pd.Timestamp('2019-01-01')]
    
    # Test parameters
    date = '2023-03-02'
    mc_times = 1000
    bond_name = '联诚转债'
    
    # Load bond-specific data outside the function
    bond_info, real_price, yield_curve_row, stock_price_df, conversion_price_df = load_bond_data(
        bond_name, date, all
    )
    
    # Run the Monte Carlo pricing with pre-loaded data
    result1, result2 = get_monte_carlo_price(
        bond_info, bond_name, date, mc_times,
        real_price=real_price,
        yield_curve_row=yield_curve_row,
        stock_price_df=stock_price_df,
        conversion_price_df=conversion_price_df
    )
    
    # Basic assertions
    assert result1 is not None, "Model price should not be None"
    assert result2 is not None, "Real price should not be None"
    assert isinstance(result1, (int, float)), "Model price should be a number"
    assert isinstance(result2, (int, float)), "Real price should be a number"
    assert result1 > 0, "Model price should be positive"
    assert result2 > 0, "Real price should be positive"
    
    # Assert expected values (with tolerance for floating point comparison)
    # Expected values based on test run with seed=42
    expected_model_price = 117.84507468714567
    expected_real_price = 125.3
    tolerance = 1e-6
    
    assert abs(result1 - expected_model_price) < tolerance, \
        f"Model price {result1} does not match expected {expected_model_price}"
    assert abs(result2 - expected_real_price) < tolerance, \
        f"Real price {result2} does not match expected {expected_real_price}"
    
    print(f"Test passed: Model price = {result1}, Real price = {result2}")


if __name__ == '__main__':
    test_get_monte_carlo_price()

