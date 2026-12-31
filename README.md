# Forecast-plus-optimize

Forecasts a week of retail demand, solves for the cheapest order within a budget, and lets a planner
change that order in plain English. It uses the public M5 data: one Walmart store and 100 items.

```
M5 data -> features -> LightGBM -> HiGHS -> Streamlit app
                                     ^          |
                                     +-- LLM <--+
```

The LLM never chooses an order or writes a figure. It turns a sentence into a change, the user confirms
it, and the solver does the rest.

![The app with a change waiting for confirmation](docs/app.png)

*Made-up data, and the model's reply is scripted for the picture. The real M5 data can't be published.*

## Results

On the real M5 data:

- **The forecast beats the baseline by 6.1%** in mean pinball loss over 8 holdout weeks: 1.508 against
  1.606 units. It is better in 6 of 8 weeks, and worse for hobby items. [Details](docs/forecasting.md)
- **The orders cost 3.6% to 10.6% less than a reorder rule** over the same weeks, in all six
  combinations of limits and holding cost. Costs, stock and suppliers are assumed, because M5
  has none. [Details](docs/ordering.md)
- **The chat reads 23 of 24 held-out requests correctly** in all three tries, and none of the 72 runs led
  to a wrong change. The author of the prompt wrote those 24, which makes them weaker
  evidence than requests from someone else. Minimums for groups of items came later. That version got all 178 tuning cases right, but has no held-out score yet. [Details](docs/evaluation.md)

## Set it up

Needs Python 3.12 or 3.13. On macOS 11, use 3.12, because PyArrow has no 3.13
build for it. The install then picks PyArrow 16.0.0, the last version that works there.

```
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On a Mac, check that LightGBM loads:

```
python -c "import lightgbm; print(lightgbm.__version__)"
```

If that fails with `Library not loaded: @rpath/libomp.dylib`, LightGBM can't find the
OpenMP library, which its Mac build doesn't include. Scikit-learn, installed alongside
MLflow, does include a copy. On an Intel Mac, link it to a folder LightGBM searches. Run
this from the repo folder; it asks for your Mac password:

```
sudo mkdir -p /usr/local/opt/libomp/lib
sudo ln -s "$(python -c 'import sklearn; print(sklearn.__path__[0])')/.dylibs/libomp.dylib" /usr/local/opt/libomp/lib/libomp.dylib
```

If you use Homebrew on a macOS version it supports, `brew install libomp` also works.

Download these files from the
[M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
and put them in `data/raw/`:

- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

If they are already in another folder, leave them there and pass that folder to the
build with `--raw-dir`. `data/` is git-ignored, so the M5 files stay on your machine.

## Run it

```
python -m src.data        # clean the data, or add --raw-dir with the folder of the CSVs
python -m src.forecast    # train, score and calibrate the model, takes several minutes
streamlit run app.py
```

The app opens at http://localhost:8501. Press Ctrl+C in the terminal to stop it.

- **Orders** has what to order from each supplier and of each item, with the stockout risk and a CSV.
- **Forecast by item** has past forecasts next to what sold, and the week being planned.
- **Forecast error** follows the model and the baseline week by week. It only uses weeks that had
  ended by the date of the order.
- **The chat** changes the order or answers questions about it. A change is solved only after you
  press the button.

Started like this, the app only accepts connections from your own computer, because anyone who can open
it can spend money on your API key. If the page stays blank in an old version of Safari, use Firefox or
Chrome. The page was tested in Chrome 138, the last version for macOS 11.

### Turn on the chat

Everything else works without an API key. For the chat, create one at
https://platform.claude.com/settings/keys, and set a monthly spend limit there too. Then stop the app and run this line on its own in
the same terminal (zsh, the default on a Mac):

```
read -s "ANTHROPIC_API_KEY?Key: " && export ANTHROPIC_API_KEY
```

At `Key:`, paste the key and press Enter. It isn't shown or saved, and lasts until you close the
terminal. Then start the app again. [What the chat can do](docs/chat.md)

### Run it on AWS

The app also runs in a container on AWS, for about $0.03 an hour and only while you use it.
[Steps, costs and limits](docs/deploy.md)

### Share a public demo

`demo/streamlit_app.py` is the same page on made-up data, with limits on the chat, for hosting on
Streamlit Community Cloud. [Steps and limits](docs/demo.md)

### Try it without the M5 files

This makes a small random dataset in the M5 format. The results mean nothing, but every step runs:

```
python -m tests.sample data/sample
python -m src.data --raw-dir data/sample --out data/sample/clean.parquet --n-items 10
python -m src.forecast --data data/sample/clean.parquet --out data/sample/forecasts.parquet --past-out data/sample/past_forecasts.parquet --models-dir data/sample/models --tracking-uri sqlite:///data/sample/mlflow.db
streamlit run app.py -- --data data/sample/clean.parquet --forecasts data/sample/forecasts.parquet --past-forecasts data/sample/past_forecasts.parquet
```

### In the terminal

| | |
| --- | --- |
| `python -m src.baseline` | Score the baseline alone |
| `python -m src.simulate` | Compare ordering costs over the holdout weeks |
| `python -m src.plan --cap S2=300` | Plan a week with other limits, without a key |
| `python -m src.answers orders S1` | Answer a question about the plan, without a key |
| `python -m src.agent` | The same chat as in the app |
| `python -m src.evaluate` | Measure how well the chat reads requests |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Browse the training runs |
| `pytest` | Run the tests, on made-up data. CI does this for every pull request |

## Design decisions

These matter most. [The full list](docs/decisions.md) has the smaller ones.

- **The solver decides and the LLM only translates.** HiGHS proves that its order is the cheapest one
  within the limits. An LLM can't, and might break a limit without noticing.
- **The model names a fact and the code writes it.** An explanation is made of clauses from the solver, such as
  "spend with S2 falls from $684.28 to $300.00". The model may only pick them and join them with words
  such as "because". Checking its own numbers against a list would accept a real number in the wrong place.
- **A wrong change counts as worse than a needless question.** A question costs seconds. A change that
  looks right can be confirmed by mistake, so the evaluation counts those on their own.
- **Forecasts are ranges, not single numbers.** What is worth ordering depends on how high sales could
  go. The model forecasts three quantiles, and a curve through them gives the solver 20 scenarios.
- **The baseline has a range too.** Beating a bare average would be easy, and would say nothing about ordering.
- **The backtest copies real use.** Each forecast uses only what was known on its date, and a test changes
  all later sales to check that nothing moves.
- **The code asks before it goes over a limit.** If a supplier's minimum doesn't fit in the budget, it finds the
  smallest overrun and lets the user decide.
- **The app and the terminal run the same chat code.** That code stops at each question, and the app
  shows it as buttons while the terminal waits for typing. So the confirmation can't be skipped in one of them,
  and an accuracy score holds for both.

## What went wrong

- **The order model thought that spikes were impossible.** Sales went above the 95% forecast in 7.6% of
  cases instead of 5%, and the plan ignored most of that. Real shortages cost $44.59 a week in one
  setting where $8.04 was planned. Calibrating on the model's own past errors fixed the coverage, but hardly changed real costs.
- **A good match hid two errors.** Planned costs were within 5% of the real ones in some settings, but only because
  the missing spikes made them too low and a crude demand curve made them too high. Fixing the first
  made the match worse, which is how the second was found. Planned costs still run 5% to 10% high.
- **Every number was right and the sentence was nonsense.** The first live explanation said "S2 spend drops to
  from $684.28 to $300.00". The tests had used replies that happened to fit. Now each fact is a whole
  clause, and the live phrases are test cases.
- **Fixing one prompt failure caused a worse one.** After a change to the prompt, "S1 needs a 95% fill rate" set 95% for the whole
  order, where before it was refused. All cases are now run again after every change, and the
  code warns if a named supplier or item isn't part of the change.
- **The accuracy score missed false claims.** In one test all 54 runs were scored as right, but 12 of the replies said that the report had
  something it doesn't. Only reading them showed it.
- **The chat can still drop part of a request.** Asked to send a CSV to a buyer, it wrote the file and didn't
  say that it can't send it. The prompt forbids this, and fixing the prompt for one example didn't fix the habit.
- **The holdout isn't untouched any more.** Its 8 weeks showed what to fix, so they can't fully prove the fixes.
- **Installing on an old Mac took work.** Two PyArrow versions crash on macOS 11, a newer protobuf needs
  macOS 12, and LightGBM comes without a library it needs. `requirements.txt` and the setup steps handle these.

## What it doesn't do

- M5 records sales and not demand, so sales missed because the shelf was empty are invisible.
- Each week is planned on its own, and an order arrives the next day.
- Demand doesn't react to a price change.
- Nothing runs on a schedule yet. The data is historical and ends in May 2016.
