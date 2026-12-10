# Adaptive Hedge: online learning and algorithmic trading

Hedge, the classic algorithm for prediction with expert advice, needs its learning rate fixed in advance. AdaHedge (van Erven et al., NeurIPS 2011) tunes it while it runs. This project implements both from scratch and tests them twice: on synthetic data with known answers, then as a portfolio allocator on real market data.

## Results

- **Stochastic regime** (one expert clearly best): AdaHedge keeps η = 1 for all 10,000 rounds. Regret 2.28, the same as the best fixed rate.
- **Adversarial regime** (the best expert swaps halfway): regret 1.72, against a worst-case bound of 313.13.
- **Low-gap regime** (experts 0.01 apart): AdaHedge resets its rate five times and ends at regret 60.06. That's slightly worse than the best fixed rate on this run, but far inside its bound of 440.49. A worst-case guarantee is not a promise to win every run.
- **Trading** (9 US sector ETFs, 2019–2026): AdaHedge lost money, −8.9% a year with a −62% drawdown, and paid 4.5% a year in trading costs. Equal-weight buy-and-hold made +15.2% a year.

## What's here

| Path | Contents |
|---|---|
| `code/adahedge.py` | Hedge and AdaHedge on three synthetic regimes |
| `code/portfolio_trading_backtest.py` | AdaHedge as a portfolio allocator, compared with six other strategies |
| `reports/adaptive-hedge-online-learning.pdf` | The report on the synthetic experiments, with its LaTeX source |
| `reports/trading-performance-metrics.txt` | The backtest's results table |
| `figures/` | Every plot, made by the code |

## Run it

Python 3.15:

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python code/adahedge.py
python code/portfolio_trading_backtest.py
```

Both scripts overwrite `figures/`. The synthetic experiments are seeded, so every run gives the same numbers. The backtest downloads prices from Yahoo Finance into `data/`, which git ignores. Yahoo revises old prices now and then, so a later run can shift slightly.
