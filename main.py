import pandas as pd
import sys
import numpy as np
import talib as ta
import math
import multiprocessing as mp
import random
# import warnings
# warnings.filterwarnings("ignore")

# Constants for Monte Carlo simulation
RANDOM_SEED = 42
COUPON_RATE_MULTIPLIER = 100
VOLATILITY_ROLLING_WINDOW = 120
VOLATILITY_EMA_WINDOW = 65
TRADING_DAYS_PER_YEAR = 252
ANNUALIZATION_FACTOR = 252
DAYS_PER_MONTH = 30
DAYS_PER_YEAR = 365
REDEMPTION_TIME_PERIOD = 30
REDEMPTION_COUNT_PERIOD = 15
REDEMPTION_PERCENT = 1.3
PUT_PERCENT = 0.7
PUT_PRICE = 100
PUT_START_OFFSET_DAYS = 30
CONVERSION_START_OFFSET_DAYS = 30
TIME_STEP_DENOMINATOR = 252
PUT_CHECK_PERIOD = 30
RESET_PROVISION_PROBABILITY_THRESHOLD = 0.6
RESET_PROVISION_WINDOW = 20
RESET_PROVISION_MULTIPLIER = 1.1


def load_bond_data(bond_name, date, all_info):
    """
    Load and filter all parquet data needed for bond pricing.
    
    Parameters:
    -----------
    bond_name : str
        The name of the convertible bond
    date : str
        The pricing date
    all_info : DataFrame
        DataFrame containing convertible bond information
        
    Returns:
    --------
    tuple : (bond_info, real_price, yield_curve_row, stock_price_df, conversion_price_df)
        - bond_info: DataFrame, filtered bond information for the given bond_name
        - real_price: float, the real price of the bond on the date
        - yield_curve_row: Series, yield curve data for the date
        - stock_price_df: DataFrame, filtered stock price history
        - conversion_price_df: DataFrame, filtered conversion price data
    """
    # Get bond info
    info = all_info[all_info['symbol'] == bond_name]
    order_book_id = info['order_book_id'].iloc[0]
    stock_code = info['stock_code'].iloc[0]
    
    # Load real price
    real_price_df = pd.read_parquet('conversible_bond_price.parquet')
    real_price_df = real_price_df.reset_index()
    real_price_df = real_price_df[real_price_df['order_book_id'] == order_book_id]
    real_price_df = real_price_df[real_price_df.date == date]
    real_price = float(real_price_df.close.iloc[0])
    
    # Load yield curve
    yc_df = pd.read_parquet('yield_curve.parquet')
    yield_curve_row = yc_df[yc_df.index == date].iloc[-1]
    
    # Load stock price history
    start = str(int(date.split('-')[0]) - 1) + '-' + date.split('-')[1] + '-' + date.split('-')[2]
    stock_price_df = pd.read_parquet('stock_price.parquet')
    stock_price_df = stock_price_df.reset_index()
    stock_price_df = stock_price_df[stock_price_df.order_book_id == stock_code]
    stock_price_df = stock_price_df[stock_price_df.date <= date]
    stock_price_df = stock_price_df[stock_price_df.date >= start]
    
    # Load conversion price
    conversion_price_df = pd.read_parquet('conversion_price.parquet')
    conversion_price_df = conversion_price_df.reset_index()
    conversion_price_df = conversion_price_df[conversion_price_df.order_book_id == order_book_id]
    
    return info, real_price, yield_curve_row, stock_price_df, conversion_price_df


def calculate_payoff(simulations, n, stockvalue, strike_price, conversion_start, 
                     put_start, r):
    '''
    Calculate payoff matrix for Monte Carlo simulation of convertible bonds.
    
    Parameters:
    -----------
    simulations : int
        Number of simulation paths
    n : int
        Number of time steps
    stockvalue : ndarray
        Simulated stock values, shape (simulations, n)
    strike_price : float
        Initial conversion strike price
    conversion_start : int
        Time step when conversion can start
    put_start : int
        Time step when put option can start
    r : float
        Risk-free rate
        
    Returns:
    --------
    ndarray
        Payoff matrix, shape (simulations, n)
    '''
    payoff = np.zeros((simulations, n))
    for i in range(simulations):
        strike = strike_price
        convertion_ratio = 100 / strike
        for j in range(conversion_start, n):
            select = stockvalue[i, j - REDEMPTION_TIME_PERIOD:j]
            redemption_threshold = strike * REDEMPTION_PERCENT
            redemption_mask = select > redemption_threshold
            redemption_count = np.count_nonzero(redemption_mask)

            if redemption_count >= REDEMPTION_COUNT_PERIOD:
                redemption_values = select[redemption_mask]
                payoff[i, j] = np.mean(redemption_values) * convertion_ratio
                payoff[i, n - 1] = payoff[i, j] * np.exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR)
                break

            elif j > put_start:
                put_threshold = strike * PUT_PERCENT
                put_count = np.count_nonzero(select < put_threshold)
                if put_count == PUT_CHECK_PERIOD:
                    prob = np.random.uniform(0, 1)
                    if prob >= RESET_PROVISION_PROBABILITY_THRESHOLD:
                        payoff[i, j] = PUT_PRICE
                        payoff[i, n - 1] = payoff[i, j] * np.exp(r * (n - 1 - j) / TRADING_DAYS_PER_YEAR)
                        break
                    else:
                        strike = min(strike, np.mean(stockvalue[i, j - RESET_PROVISION_WINDOW: j]) * RESET_PROVISION_MULTIPLIER)
                        convertion_ratio = 100 / strike
    
    return payoff


def get_monte_carlo_price(bond_info, bond_name, date, simulations, 
                          real_price, yield_curve_row, 
                          stock_price_df, conversion_price_df):
    '''
    pricing the convertible bonds based on monte carlo simulation
    return model price and real price on that date

    Parameters:
    -----------
    bond_info : DataFrame
        DataFrame containing filtered convertible bond information for the given bond_name
    bond_name : str
        The name of the convertible bonds
    date : str
        The pricing date
    simulations : int
        The number of paths in each simulation
    real_price : float
        Pre-loaded real price
    yield_curve_row : Series
        Pre-loaded yield curve row for the date
    stock_price_df : DataFrame
        Pre-loaded stock price history
    conversion_price_df : DataFrame
        Pre-loaded conversion price data
        
    Returns:
    --------
    tuple : (model_price, real_price)
        Model price and real price on that date
    '''
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    info = bond_info
    order_book_id = info['order_book_id'].iloc[0]
    stock_code = info['stock_code'].iloc[0]
    maturity_date = info['maturity_date'].iloc[0]
    conversion_start_date = info['conversion_start_date'].iloc[0]
    conversion_end_date = info['conversion_end_date'].iloc[0]
    coupon = info['coupon_rate'].iloc[0] * COUPON_RATE_MULTIPLIER
    value_date = info['value_date'].iloc[0]
    de_listed_date = info['de_listed_date'].iloc[0]

    yc = yield_curve_row

    date_pd = pd.Timestamp(date)
    time_remain_month = ((maturity_date - date_pd).days) / DAYS_PER_MONTH
    time_remain_year = ((maturity_date - date_pd).days) / DAYS_PER_YEAR

    if time_remain_year <= 1:
        if time_remain_month <= 1:
            risk_free = yc['1M']
        elif time_remain_month <= 2:
            risk_free = yc['2M']
        elif time_remain_month <= 3:
            risk_free = yc['3M']
        elif time_remain_month <= 6:
            risk_free = yc['6M']
        elif time_remain_month <= 9:
            risk_free = yc['9M']
        else:
            risk_free = yc['1Y']
    else:
        year = math.ceil(time_remain_year)
        risk_free = yc[str(year) + 'Y']
        if str(risk_free) == 'nan':
            risk_free = (yc[str(year - 1) + 'Y'] + yc[str(year + 1) + 'Y']) / 2

    stock_price = stock_price_df.copy()
    spot_price = stock_price['close'].iloc[-1]

    stock_price['ret'] = stock_price['close'] / stock_price['close'].shift(1) - 1
    stock_price['vol'] = pd.Series(dtype='float64')
    stock_price['vol'] = np.sqrt(ANNUALIZATION_FACTOR) * stock_price['ret'].rolling(window=VOLATILITY_ROLLING_WINDOW).std()
    stock_price['vol_ema'] = ta.EMA(stock_price['vol'], VOLATILITY_EMA_WINDOW)
    spot_vol = stock_price['vol_ema'].iloc[-1]

    conversion_price = conversion_price_df.copy()
    date_pd = pd.Timestamp(date)
    strike_price = -1
    
    if date_pd >= conversion_price['effective_date'].iloc[-1]:
        strike_price = conversion_price['conversion_price'].iloc[-1]
    else:
        for i in range(len(conversion_price) - 1):
            if date_pd >= conversion_price['effective_date'].iloc[i] and date_pd < \
                    conversion_price['effective_date'].iloc[i + 1]:
                strike_price = conversion_price['conversion_price'].iloc[i]
                break

    if strike_price == -1:
        print(bond_name + ': Calculation time is before the first conversion price release date')
        sys.exit(0)

    redemption_price = bond_info['redemption_price'].iloc[0]

    natrual_days = conversion_end_date - date_pd
    natrual_days = natrual_days.days
    n = int(natrual_days / DAYS_PER_YEAR * TRADING_DAYS_PER_YEAR)

    conversion_start_days = conversion_start_date - date_pd
    conversion_start_days = conversion_start_days.days
    conversion_start = int(conversion_start_days / DAYS_PER_YEAR * TRADING_DAYS_PER_YEAR)

    put_start = conversion_start + PUT_START_OFFSET_DAYS

    v = spot_vol
    r = risk_free
    S = spot_price
    AT = 1 / TIME_STEP_DENOMINATOR

    stockvalue = S * np.exp(np.cumsum((r - 0.5 * v ** 2) * AT +
                            v * math.sqrt(AT) *
                            np.random.standard_normal((n, simulations)), axis=0))
    stockvalue[0] = S
    stockvalue = stockvalue.T

    conversion_start = conversion_start + CONVERSION_START_OFFSET_DAYS if conversion_start > 0 else CONVERSION_START_OFFSET_DAYS

    payoff = calculate_payoff(simulations, n, stockvalue, strike_price, 
                               conversion_start, put_start, r)

    payoff = payoff.T
    convertion_ratio = 100 / strike_price  # Use initial conversion ratio for final payoff
    payoff[-1, payoff[-1, :] == 0] = np.clip(stockvalue.T[-1, payoff[-1, :] == 0] * convertion_ratio + max(time_remain_year, 1) * coupon, a_min = redemption_price, a_max = np.inf)

    pv = np.mean(payoff.T[:, n - 1]) * np.exp(r * -n / TRADING_DAYS_PER_YEAR)

    return pv, real_price


# def get_table(bond_name):
#     """
#     function to calculate time series of model price by bond name
#     """
#     all_info = pd.read_parquet('all_convertible_bond.parquet')
#     table = []
#     # get bond info
#     info = all_info[all_info['symbol'] == bond_name]
#     order_book_id = info['order_book_id'].iloc[0]
#     conversion_end_date = info['conversion_end_date'].iloc[0]
#     conversion_start_date = info['conversion_start_date'].iloc[0]
#     value_date = info['value_date'].iloc[0]
#     today = pd.Timestamp('2023-06-12') #datetime.date.today()
#     if (conversion_end_date - today).days > 30:
#         end_date = today
#     else:
#         end_date = conversion_end_date + pd.Timedelta(days=-30)

#     # get the close price of underlying stocks
#     # real_price = rq.get_price(order_book_id, start_date=value_date, end_date=end_date, frequency='1d',
#     #                           fields=None,
#     #                           adjust_type='pre', skip_suspended=False, market='cn')
#     real_price = pd.read_parquet('conversible_bond_price.parquet')
#     real_price = real_price.reset_index()
#     real_price = real_price[real_price['order_book_id'] == order_book_id]
#     real_price = real_price[real_price.date >= value_date]
#     date_str = real_price.date
#     total_length = len(date_str)
#     count = 0

#     for date in date_str:
#         try:
#             date = str(date)[:10]
#             mc_times = 500
#             result = get_monte_carlo_price(all_info, bond_name, date, mc_times)
#             table.append([date, bond_name, result[0], result[1]])
#             count += 1
#             print('Bond: ' + bond_name + ', ' + 'Validation: ' + str(count) + '/' + str(total_length))
#         except:
#             count += 1
#             print('With Error Bond: ' + bond_name + ', ' + 'Validation: ' + str(count) + '/' + str(total_length))
#             continue
#     print(bond_name + ' is finished')

#     return table


if __name__ == '__main__':

    # all = pd.read_parquet('all_convertible_bond.parquet')
    # bond_list = all['symbol']
    # res_list = []
    # for bond_name in bond_list[-5:]:
    #     res_list.append(get_table(bond_name))
    # df = pd.DataFrame()
    # for res in res_list:
    #     b = pd.DataFrame(res)
    #     df = df.append(b)
    # df.to_excel('2023Result.xlsx')

    all = pd.read_parquet('all_convertible_bond.parquet')
    all = all[all['bond_type'] == 'cb']
    # all['date_delta'] = all['maturity_date'] - pd.Timestamp('2023-06-12')
    # all = all[all['date_delta'] >= pd.Timedelta(days=765)]
    all = all[pd.isnull(all['stop_trading_date'])]
    all = all[all['value_date'] > pd.Timestamp('2019-01-01')]
    bond_list = all['symbol']
    # import pdb;pdb.set_trace()
    date = '2023-03-02'
    mc_times = 1000
    bond_name = '联诚转债'
    
    bond_info, real_price, yield_curve_row, stock_price_df, conversion_price_df = load_bond_data(bond_name, date, all)
    result1, result2 = get_monte_carlo_price(bond_info, bond_name, date, mc_times, real_price, yield_curve_row, stock_price_df, conversion_price_df)
    print(f"Monte Carlo Results: Model Price = {result1:}, Real Price = {result2:}")
    # import pdb;pdb.set_trace()
    # result = get_table('联诚转债')
    # print(result)
    # bond_list = ['宏川转债', '联诚转债']
    
    # res_list = []
    # number_processes = mp.cpu_count()
    # pool = mp.Pool(number_processes)
    # pool_outputs = pool.map(get_table, bond_list[-10:])
    # pool.close()
    # pool.join()
    # df = pd.DataFrame()
    # for res in pool_outputs:
    #     tmp = pd.DataFrame(res)
    #     # df = df.append(tmp)
    #     df = pd.concat([df, tmp], ignore_index=True)
    # df.to_excel('MC_result_Pool2.xlsx')
