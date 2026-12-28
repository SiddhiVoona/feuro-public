from feuro.align import move, price_at


def candle(end_ts, mid):
    return {"end_ts": end_ts, "bid": mid - 0.01, "ask": mid + 0.01}


def test_never_reads_a_candle_that_ends_after_t():
    candles = [candle(100, 0.40), candle(160, 0.90)]
    assert abs(price_at(candles, 159) - 0.40) < 1e-9
    assert abs(price_at(candles, 160) - 0.90) < 1e-9


def test_changing_the_future_changes_nothing():
    past = [candle(100, 0.40), candle(160, 0.45)]
    assert price_at(past + [candle(220, 0.99)], 200) == price_at(past + [candle(220, 0.01)], 200)


def test_old_or_missing_prices_give_none():
    assert price_at([], 100) is None
    assert price_at([candle(100, 0.40)], 100_000) is None
    assert move([candle(100, 0.40)], 50, 100) is None


def test_move():
    assert abs(move([candle(100, 0.40), candle(200, 0.55)], 100, 200) - 0.15) < 1e-9
