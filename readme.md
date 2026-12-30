# No Regrets, Just Losses: Online Learning with Adaptive Hedge

AdaHedge listens to a group of experts and learns whom to trust. Theory limits its regret: how much more it can lose than the best of them. I wrote it from scratch, tested it on coin flips, then gave it a pretend $1,000 and 36 trading rules. It kept within the limit, as the algorithm counts losses, and $453 was left.

![Wealth from 2019 to June 2026: AdaHedge turns $1,000 into $453, buy-and-hold turns it into $2,882](figures/trading-01-cumulative-wealth.png)

The [report](reports/adaptive-hedge-online-learning.pdf) explains the algorithm. I wrote it for Nicolò Cesa-Bianchi's machine learning course at the University of Milan.

## Run it

With Python 3.15:

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python code/adahedge.py                      # the algorithm, on coin flips
python code/when_adapting_pays.py            # when it helps, and when it doesn't
python code/portfolio_trading_backtest.py    # the 36 trading rules, on real prices
python code/market_checks.py                 # was it bad luck?
python -m unittest discover tests
```
