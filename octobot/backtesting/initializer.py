import contextlib
import decimal
import logging
import math
import time
import numpy
import typing
import datetime

import octobot.api
import octobot.backtesting
import octobot.community
import octobot.constants as constants
import octobot.backtesting.minimal_data_importer as minimal_data_importer

import octobot_backtesting.api
import octobot_backtesting.backtest_data

import octobot_commons.constants as common_constants
import octobot_commons.enums as common_enums
import octobot_commons.logging as commons_logging
import octobot_commons.pretty_printer as pretty_printer
import octobot_commons.profiles as commons_profiles
import octobot_commons.symbols as commons_symbols
import octobot_commons.list_util as list_util
import octobot_commons.timestamp_util as timestamp_util

import octobot_tentacles_manager.api

import octobot_trading.api
import octobot_trading.enums as trading_enums
import octobot_trading.constants as trading_constants
import octobot_trading.util.test_tools.exchange_data as exchange_data_import

import octobot.backtesting.errors as backtesting_errors

# todo
# - api to start a backtesting from profile_data
# - include load exchange fees if necessary


def _empty_config_proxy(*_, **__):
    return {}


async def run_backtesting(
    exchange_data: exchange_data_import.ExchangeData,
    profile_data: commons_profiles.ProfileData,
) -> octobot.backtesting.IndependentBacktesting:
    octobot_tentacles_manager.api.set_tentacle_config_proxy(_empty_config_proxy)
    backtest_data = await _init_backtest_data(exchange_data, profile_data)
    independent_backtesting = None
    try:
        with commons_logging.temporary_log_level(logging.INFO):
            independent_backtesting = _init_independent_backtesting(
                exchange_data, profile_data, backtest_data, enable_logs=False
            )
            await octobot.api.initialize_and_run_independent_backtesting(independent_backtesting)
            await independent_backtesting.join_backtesting_updater(None)
        # independent_backtesting.log_report()  # uncomment to debug
        return independent_backtesting
    finally:
        if independent_backtesting is not None:
            with commons_logging.temporary_log_level(logging.INFO):
                await octobot.api.clear_backtesting_fetched_data(independent_backtesting)
                await octobot.api.stop_independent_backtesting(independent_backtesting)


def _init_independent_backtesting(
    exchange_data: exchange_data_import.ExchangeData,
    profile_data: commons_profiles.ProfileData,
    backtest_data: octobot_backtesting.backtest_data.BacktestData,
    enable_logs: bool = False,
) -> octobot.backtesting.IndependentBacktesting:
    independent_backtesting = octobot.api.create_independent_backtesting(
        backtest_data.config,
        backtest_data.tentacles_config,
        backtest_data.data_files,
        run_on_common_part_only=True,
        start_timestamp=None,
        end_timestamp=None,
        enable_logs=enable_logs,
        stop_when_finished=False,
        run_on_all_available_time_frames=False,
        enforce_total_databases_max_size_after_run=False,
        enable_storage=False,
        backtesting_data=backtest_data,
        config_by_tentacle={
            tentacle.name: tentacle.config
            for tentacle in profile_data.tentacles
        },
        services_config={},
    )
    independent_backtesting.symbols_to_create_exchange_classes.update({
        exchange: [
            commons_symbols.parse_symbol(s)
            for s in list_util.deduplicate([
                market_details.symbol
                for market_details in exchange_data.markets
                if market_details.has_full_candles()
            ])
        ]
        for exchange in [exchange_data.exchange_details.name]   # TODO handle multi exchanges
    })
    return independent_backtesting


async def update_backtesting_symbols_data(
    historical_client: octobot.community.HistoricalBackendClient,
    profile_data: commons_profiles.ProfileData,
    exchange_name: str, symbols: list, time_frames: list,
    exchange_data: exchange_data_import.ExchangeData,
    start_time: float, end_time: float,
    first_traded_symbols: list, last_traded_symbols: list, first_traded_symbols_time: float,
    close_price_only: bool = False,
    requires_traded_symbol_prices_at_all_time: bool = True,
) -> (exchange_data_import.ExchangeData, float):
    updated_start_times = []
    is_custom_strategy = octobot.community.models.is_custom_strategy_profile(profile_data)
    # can adapt backtesting start and end time on custom strategies that require symbol prices at all time
    allow_any_backtesting_start_and_end_time = is_custom_strategy and requires_traded_symbol_prices_at_all_time

    all_ohlcvs = await historical_client.fetch_extended_candles_history(
        exchange_name, symbols, time_frames, start_time, end_time
    )

    for symbol, str_time_frame, ohlcvs in iter_fetched_ohlcvs(all_ohlcvs):
        time_frame = common_enums.TimeFrames(str_time_frame)
        # do not take current incomplete candle into account
        last_open_time = end_time - common_enums.TimeFramesMinutes[time_frame] * common_constants.MINUTE_TO_SECONDS
        # When symbol in is first_traded_symbols, it should be available from the start
        # EXCEPT for custom strategies that might require trading pairs that don't exist for long enough
        # (when compatible with trading mode).
        # Otherwise, when it is available doesn't really matter.
        # If it's not available from the start, adapt start time to start as early as possible,
        # latest being first_traded_symbols_time.
        required_from_the_start = symbol in first_traded_symbols and (
            requires_traded_symbol_prices_at_all_time or not is_custom_strategy
        )
        required_till_the_end = symbol in last_traded_symbols
        updated_start_time = ensure_ohlcv_validity(
            ohlcvs, exchange_name, symbol, time_frame, start_time, last_open_time,
            required_from_the_start, required_till_the_end, first_traded_symbols_time,
            allow_any_backtesting_start_and_end_time
        )
        if updated_start_time is not None:
            updated_start_times.append(updated_start_time)
        exchange_data.markets.append(exchange_data_import.MarketDetails(
            symbol=symbol,
            time_frame=time_frame.value,
            close=[ohlcv[common_enums.PriceIndexes.IND_PRICE_CLOSE.value] for ohlcv in ohlcvs],
            open=[ohlcv[common_enums.PriceIndexes.IND_PRICE_OPEN.value] for ohlcv in ohlcvs]
            if not close_price_only else [],
            high=[ohlcv[common_enums.PriceIndexes.IND_PRICE_HIGH.value] for ohlcv in ohlcvs]
            if not close_price_only else [],
            low=[ohlcv[common_enums.PriceIndexes.IND_PRICE_LOW.value] for ohlcv in ohlcvs]
            if not close_price_only else [],
            volume=[ohlcv[common_enums.PriceIndexes.IND_PRICE_VOL.value] for ohlcv in ohlcvs]
            if not close_price_only else [],
            time=[ohlcv[common_enums.PriceIndexes.IND_PRICE_TIME.value] for ohlcv in ohlcvs],
        ))
    updated_start_time = max(updated_start_times) if updated_start_times else start_time
    if updated_start_time != start_time:
        # start time changed: remove extra candles
        _get_logger().warning(
            f"Adapting backtesting start time according to data availability. "
            f"Updated start time: {timestamp_util.convert_timestamp_to_datetime(updated_start_time)}. "
            f"Initial start time: {timestamp_util.convert_timestamp_to_datetime(start_time)}"
        )
        adapt_exchange_data_for_updated_start_time(exchange_data, updated_start_time)
    return exchange_data, updated_start_time


def _get_logger():
    return commons_logging.get_logger("backtesting_init")


def ensure_ohlcv_validity(
    ohlcvs: list, exchange: str, symbol: str, time_frame: common_enums.TimeFrames,
    start_time: float, last_open_time: float, required_from_the_start: bool, required_till_the_end: bool,
    first_traded_symbols_time: float, allow_any_backtesting_start_and_end_time: bool
) -> typing.Optional[float]:
    if not ohlcvs:
        raise backtesting_errors.InvalidBacktestingDataError(f"No {symbol} {time_frame.value} {exchange} OHLCV data")
    # ensure history is going approximately to start_time
    first_candle_time = ohlcvs[0][common_enums.PriceIndexes.IND_PRICE_TIME.value]
    last_candle_time = ohlcvs[-1][common_enums.PriceIndexes.IND_PRICE_TIME.value]
    return ensure_compatible_candle_time(
        exchange, symbol, time_frame, start_time, last_open_time, first_candle_time, last_candle_time,
        False, required_from_the_start, required_till_the_end, first_traded_symbols_time,
        allow_any_backtesting_start_and_end_time
    )


def adapt_exchange_data_for_updated_start_time(
    exchange_data: exchange_data_import.ExchangeData, first_candle_time: float
):
    _get_logger().info(f"Filtering out backtesting candles to start at {first_candle_time}")
    for market in exchange_data.markets:
        market.time = [
            candle_time
            for candle_time in market.time
            if candle_time >= first_candle_time
        ]
        market.close = market.close[-len(market.time):]
        market.open = market.open[-len(market.time):]
        market.high = market.high[-len(market.time):]
        market.low = market.low[-len(market.time):]
        market.volume = market.volume[-len(market.time):]


def ensure_compatible_candle_time(
    exchange: str, symbol: str, time_frame: common_enums.TimeFrames,
    first_open_time: float, last_open_time: float, first_candle_time: float, last_candle_time: float,
    allow_candles_beyond_range: bool, required_from_the_start: bool, required_till_the_end: bool,
    first_traded_symbols_time: float, allow_any_backtesting_start_and_end_time: bool
) -> typing.Optional[float]:
    adapted_start_time = None
    # ensure history is going approximately to first_open_time
    if not allow_candles_beyond_range:
        # first_candle_time starting before the first_open_time (more candles than required)
        if first_candle_time < first_open_time - constants.BACKTESTING_DATA_ALLOWED_PRICE_WINDOW:
            raise backtesting_errors.InvalidBacktestingDataError(
                f"{symbol} {time_frame.value} {exchange} OHLCV data starts too early "
                f"({first_candle_time} vs {first_open_time})"
            )
    time_frame_seconds = common_enums.TimeFramesMinutes[time_frame] * common_constants.MINUTE_TO_SECONDS
    if first_candle_time > first_open_time + time_frame_seconds:
        if required_from_the_start:
            max_allowed_delayed_start = first_traded_symbols_time + constants.BACKTESTING_DATA_ALLOWED_PRICE_WINDOW
            # missing initial candles, align start time to the first candle time when possible
            if allow_any_backtesting_start_and_end_time or first_candle_time < max_allowed_delayed_start:
                adapted_start_time = first_candle_time 
                _get_logger().info(
                    f"{symbol} {time_frame.value} {exchange} OHLCV data starts too late "
                    f"({first_candle_time} vs {first_open_time}): this is acceptable, start time is adapted to "
                    f"{first_candle_time} (delta: {datetime.timedelta(seconds=first_candle_time - first_open_time)})"
                )
            else:
                raise backtesting_errors.InvalidBacktestingDataError(
                    f"{symbol} {time_frame.value} {exchange} OHLCV data starts too late "
                    f"({first_candle_time} vs {first_open_time})"
                )
        else:
            _get_logger().info(
                f"{symbol} {time_frame.value} {exchange} OHLCV data starts too late "
                f"({first_candle_time} vs {first_open_time}): this is acceptable, this symbol is not required from "
                f"the start"
            )
    # ensure history is going approximately until last_open_time
    if not allow_candles_beyond_range:
        # last_open_time ending after the last_candle_time (more candles than required)
        if last_open_time < last_candle_time:
            raise backtesting_errors.InvalidBacktestingDataError(
                f"{symbol} {time_frame.value} {exchange} OHLCV data ends too late ({last_open_time} vs {last_candle_time})"
            )

    if last_open_time - constants.BACKTESTING_DATA_ALLOWED_PRICE_WINDOW > last_candle_time:
        if required_till_the_end:
            raise backtesting_errors.InvalidBacktestingDataError(
                f"{symbol} {time_frame.value} {exchange} OHLCV data ends too early ({last_candle_time} vs {last_open_time})"
            )
        else:
            _get_logger().info(
                f"{symbol} {time_frame.value} {exchange} OHLCV data ends too early "
                f"({last_candle_time} vs {last_open_time}): this is acceptable, this symbol is not required till "
                f"the end of the run"
            )
    if adapted_start_time is not None and not allow_any_backtesting_start_and_end_time:
        # ensure adapted_start_time is not reducing too much the global backtesting duration
        ideal_duration = last_open_time - first_open_time
        adapted_duration = last_candle_time - adapted_start_time
        if adapted_duration < ideal_duration * constants.BACKTESTING_MIN_DURATION_RATIO:
            raise backtesting_errors.InvalidBacktestingDataError(
                f"{symbol} {time_frame.value} {exchange} OHLCV adapted backtesting start time starts too late resulting "
                f"in a {round(adapted_duration/common_constants.DAYS_TO_SECONDS, 1)} days backtesting duration "
                f"vs {round(ideal_duration/common_constants.DAYS_TO_SECONDS, 1)} ideal days. Min allowed is "
                f"{round(ideal_duration * constants.BACKTESTING_MIN_DURATION_RATIO / common_constants.DAYS_TO_SECONDS, 1)} days."
            )
    return adapted_start_time


def iter_fetched_ohlcvs(ohlcvs: list[list[typing.Union[float, str]]]):
    ohlcvs_by_symbol = {}
    for ohlcv in ohlcvs:
        time_frame = ohlcv[0]
        symbol = ohlcv[1]
        candles = ohlcv[2:]
        if symbol not in ohlcvs_by_symbol:
            ohlcvs_by_symbol[symbol] = {}
        if time_frame not in ohlcvs_by_symbol[symbol]:
            ohlcvs_by_symbol[symbol][time_frame] = []
        ohlcvs_by_symbol[symbol][time_frame].append(candles)
    for symbol, time_frames in ohlcvs_by_symbol.items():
        for time_frame, ohlcvs in time_frames.items():
            yield symbol, time_frame, ohlcvs


async def _init_backtest_data(
    exchange_data: exchange_data_import.ExchangeData,
    profile_data: commons_profiles.ProfileData,
) -> octobot_backtesting.backtest_data.BacktestData:
    tentacles_config = kw_configuration.get_full_tentacles_setup_config(profile_data)
    kw_configuration.apply_leverage_config(profile_data)
    profile_data.exchanges = [] # clear exchange to avoid conflicts with backtesting exchanges
    config = kw_configuration.get_config(
        profile_data, exchange_data, tentacles_config, False, False, False
    )
    backtest_data = await octobot_backtesting.api.create_and_init_backtest_data(
        [], config.config, tentacles_config, True
    )
    backtest_data.use_cached_markets = True
    await _init_importers(exchange_data, backtest_data)
    importer = next(iter(backtest_data.importers_by_data_file.values()))
    start_time, end_time = await importer.get_data_timestamp_interval()
    await _init_preloaded_candle_managers(exchange_data, backtest_data, start_time, end_time)
    return backtest_data


async def _init_importers(
    exchange_data: exchange_data_import.ExchangeData,
    backtest_data: octobot_backtesting.backtest_data.BacktestData,
):
    backtest_data.data_files = [f"simulated_{exchange_data.exchange_details.name}_file.data"]
    backtest_data.default_importer = minimal_data_importer.MinimalDataImporter
    await backtest_data.initialize()
    for importer in backtest_data.importers_by_data_file.values():
        importer.update_from_exchange_data(exchange_data)


async def _init_preloaded_candle_managers(
    exchange_data: exchange_data_import.ExchangeData,
    backtest_data: octobot_backtesting.backtest_data.BacktestData,
    start_time,
    end_time
):
    for exchange_details in [exchange_data.exchange_details]:
        for market_details in exchange_data.markets:
            if not market_details.has_full_candles():
                continue
            key = backtest_data._get_key(
                exchange_details.name, market_details.symbol, common_enums.TimeFrames(market_details.time_frame),
                start_time, end_time
            )
            backtest_data.preloaded_candle_managers[key] = await octobot_trading.api.create_preloaded_candles_manager(
                market_details.get_formatted_candles()
            )
