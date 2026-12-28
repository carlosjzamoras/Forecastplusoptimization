"""Compare the optimizer's cost with a simple reorder rule on the holdout weeks.

    python -m src.simulate

Reads data/clean.parquet and data/forecasts.parquet. Each way of ordering starts
with the same stock, places one order a week, and carries its own leftovers into
the next week. Prints the costs and writes every order to data/orders.parquet.

Also compares planned and real costs for two ways to fill in demand between the
forecasts, first on the weeks before the holdout in data/past_forecasts.parquet.
"""

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.backtest import daily_units
from src.features import price_features, sales_features
from src.optimize import (
    COST_SHARE,
    CURVE,
    HOLD_RATE,
    LINES,
    demand_scenarios,
    expected_costs,
    item_costs,
    optimize_orders,
    target_probability,
)

RULE = "reorder rule"
FORECAST = "forecast only"
OPTIMIZER = "optimizer"
POLICIES = (RULE, FORECAST, OPTIMIZER)

# Budget and capacity, as a share of what an average week of sales takes.
LIMIT_SHARES = {"no limits": None, "limits at 100%": 1.0, "limits at 80%": 0.8}


def starting_stock(weekly_average, seed=0):
    """Return a random whole-unit stock between zero and one average week."""
    share = np.random.default_rng(seed).uniform(0, 1, len(weekly_average))
    return (weekly_average * share).round().astype(int)


def rule_target(average, spread, costs):
    """Return the textbook stock level: average sales plus safety stock.

    It assumes normally distributed sales, and uses the same costs as the
    optimizer to decide how much safety stock is worth holding.
    """
    z = target_probability(costs).map(NormalDist().inv_cdf)
    return (average + z * spread).clip(lower=0).round().astype(int)


def forecast_target(demand, costs):
    """Return the lowest scenario that reaches each item's target probability."""
    n = demand.shape[1]
    position = np.ceil(target_probability(costs) * n - 1e-9).astype(int) - 1
    picked = demand.to_numpy()[np.arange(len(demand)), position]
    return pd.Series(picked, index=demand.index).astype(int)


def fit_to_limits(wanted, unit_cost, budget, capacity):
    """Shrink every order by the same share until the limits are met.

    Rounding down leaves some room, which goes to the items that lost the
    largest fraction of a unit.
    """
    budget = np.inf if budget is None else budget
    capacity = np.inf if capacity is None else capacity
    spend, units = (wanted * unit_cost).sum(), wanted.sum()
    if spend <= budget and units <= capacity:
        return wanted
    exact = wanted * min(budget / spend, capacity / units)
    orders = np.floor(exact).astype(int)
    spend, units = (orders * unit_cost).sum(), orders.sum()
    for item in (exact - orders).sort_values(ascending=False, kind="stable").index:
        fits = spend + unit_cost[item] <= budget and units + 1 <= capacity
        if fits and orders[item] < wanted[item]:
            orders[item] += 1
            spend += unit_cost[item]
            units += 1
    return orders


def check_orders(orders, unit_cost, budget, capacity):
    """Raise ValueError if the orders break a limit."""
    if (orders < 0).any() or (orders != orders.round()).any():
        raise ValueError("Orders must be whole units, zero or more")
    if budget is not None and (orders * unit_cost).sum() > budget + 1e-4:
        raise ValueError("Orders go over the budget")
    if capacity is not None and orders.sum() > capacity + 1e-4:
        raise ValueError("Orders go over the capacity")


def run(
    clean,
    forecasts,
    cost_share=COST_SHARE,
    hold_rate=HOLD_RATE,
    seed=0,
    policies=POLICIES,
    shape=CURVE,
    limit_shares=LIMIT_SHARES,
):
    """Return one row per limit, way of ordering, forecast date and item."""
    units = daily_units(clean)
    history = sales_features(units)
    price = price_features(clean)["price"]
    dates = sorted(forecasts["forecast_date"].unique())
    items = sorted(forecasts["item_id"].unique())
    if len(forecasts) != len(dates) * len(items):
        raise ValueError("Forecasts need one row per item and date")

    first = dates[0]
    average = history["weekly_avg_4w"].loc[first, items]
    first_costs = item_costs(price.loc[first, items], cost_share, hold_rate)
    stock_at_start = starting_stock(average, seed)

    rows = []
    for limits, share in limit_shares.items():
        budget = capacity = None
        if share is not None:
            budget = share * (average * first_costs["unit_cost"]).sum()
            capacity = share * average.sum()
        stock = dict.fromkeys(policies, stock_at_start)
        for date in dates:
            week = forecasts[forecasts["forecast_date"] == date].set_index("item_id")
            week = week.loc[items]
            costs = item_costs(price.loc[date, items], cost_share, hold_rate)
            demand = demand_scenarios(week, shape=shape)
            targets = {
                RULE: rule_target(
                    history["weekly_avg_4w"].loc[date, items],
                    history["weekly_std_52w"].loc[date, items],
                    costs,
                ),
                FORECAST: forecast_target(demand, costs),
            }
            for policy, on_hand in stock.items():
                if policy == OPTIMIZER:
                    orders = optimize_orders(
                        on_hand, costs, demand, budget, capacity
                    ).orders
                else:
                    wanted = (targets[policy] - on_hand).clip(lower=0)
                    orders = fit_to_limits(wanted, costs["unit_cost"], budget, capacity)
                check_orders(orders, costs["unit_cost"], budget, capacity)

                planned_short, planned_hold = expected_costs(
                    orders, on_hand, costs, demand
                )
                gap = week["actual"] - on_hand - orders
                short, left = gap.clip(lower=0), (-gap).clip(lower=0)
                rows.append(
                    pd.DataFrame(
                        {
                            "limits": limits,
                            "policy": policy,
                            "forecast_date": date,
                            "stock": on_hand,
                            "order": orders,
                            "spend": orders * costs["unit_cost"],
                            "actual": week["actual"],
                            "short": short,
                            "left": left,
                            "short_cost": short * costs["short_cost"],
                            "hold_cost": left * costs["hold_cost"],
                            "budget": budget,
                            "capacity": capacity,
                            # Weekly totals, so they are the same for every item.
                            "planned_short_cost": planned_short,
                            "planned_hold_cost": planned_hold,
                        }
                    ).rename_axis("item_id")
                )
                stock[policy] = left.astype(int)
    results = pd.concat(rows).reset_index()
    results["cost"] = results["short_cost"] + results["hold_cost"]
    return results


def weekly_totals(results):
    """Return the totals over all items for each limit, policy and date."""
    keys = ["limits", "policy", "forecast_date"]
    sums = ["order", "spend", "actual", "short", "short_cost", "hold_cost", "cost"]
    weekly = results.groupby(keys, sort=False)[sums].sum()
    same = ["budget", "capacity", "planned_short_cost", "planned_hold_cost"]
    return weekly.join(results.groupby(keys, sort=False)[same].first())


def summarize(results):
    """Return average weekly cost and service for each limit and policy."""
    weekly = weekly_totals(results)
    by = ["limits", "policy"]
    table = weekly.groupby(by, sort=False)[
        [
            "spend",
            "short_cost",
            "hold_cost",
            "cost",
            "planned_short_cost",
            "planned_hold_cost",
        ]
    ].mean()
    if RULE in results["policy"].unique():
        table["vs rule"] = table["cost"] / table["cost"].xs(RULE, level="policy") - 1
    total = weekly.groupby(by, sort=False)[["short", "actual"]].sum()
    table["filled"] = 1 - total["short"] / total["actual"]
    return table


def report(results):
    """Return the printed comparison."""
    table = summarize(results)
    weekly = weekly_totals(results)
    dates = results["forecast_date"].unique()
    money, percent = "{:,.2f}".format, "{:.1%}".format
    lines = [
        f"{results['item_id'].nunique()} items x {len(dates)} weekly orders, "
        "average dollars per week (lower cost is better)",
    ]
    for limits in LIMIT_SHARES:
        part = table.loc[limits]
        weeks = weekly.loc[limits]
        budget, capacity = weeks[["budget", "capacity"]].iloc[0]
        title = limits
        if pd.notna(budget):
            title += f": ${budget:,.2f} and {capacity:,.0f} units a week"
        cost = weeks["cost"].unstack("policy")
        ours = part.loc[OPTIMIZER]
        better = (cost[OPTIMIZER] < cost[RULE]).sum()
        lines += [
            "",
            title,
            part[["spend", "short_cost", "hold_cost", "cost", "vs rule", "filled"]]
            .rename_axis(None)
            .to_string(
                float_format=money,
                formatters={"vs rule": "{:+.1%}".format, "filled": percent},
            ),
            f"The optimizer costs less than the rule in {better} of {len(dates)} weeks. "
            f"It expected ${ours['planned_short_cost']:,.2f} of shortage and "
            f"${ours['planned_hold_cost']:,.2f} of holding cost a week, and got "
            f"${ours['short_cost']:,.2f} and ${ours['hold_cost']:,.2f}.",
        ]
    return "\n".join(lines)


def compare_shapes(clean, forecasts, policy, **options):
    """Return planned and real weekly cost for each way to fill in demand."""
    tables = {}
    for shape in (LINES, CURVE):
        results = run(clean, forecasts, policies=(policy,), shape=shape, **options)
        tables[shape] = summarize(results).xs(policy, level="policy")
    order = pd.MultiIndex.from_product([LIMIT_SHARES, tables], names=["limits", "shape"])
    table = pd.concat(tables, names=["shape"]).swaplevel().loc[order]
    table["planned"] = table["planned_short_cost"] + table["planned_hold_cost"]
    table["gap"] = table["planned"] / table["cost"] - 1
    names = {
        "planned_short_cost": "planned_short",
        "short_cost": "short",
        "planned_hold_cost": "planned_hold",
        "hold_cost": "hold",
        "planned": "planned",
        "cost": "cost",
        "gap": "gap",
    }
    return table[list(names)].rename(columns=names)


def shape_report(table, title):
    """Return the printed comparison of the two shapes."""
    text = table.rename_axis([None, None]).to_string(
        float_format="{:,.2f}".format, formatters={"gap": "{:+.1%}".format}
    )
    return f"{title}\n{text}"


def main():
    parser = argparse.ArgumentParser(description="Compare ordering costs.")
    parser.add_argument("--data", default="data/clean.parquet")
    parser.add_argument("--forecasts", default="data/forecasts.parquet")
    parser.add_argument("--past-forecasts", default="data/past_forecasts.parquet")
    parser.add_argument("--out", default="data/orders.parquet")
    parser.add_argument(
        "--cost-share", type=float, default=COST_SHARE, help="unit cost / price"
    )
    parser.add_argument(
        "--hold-rate",
        type=float,
        default=HOLD_RATE,
        help="weekly cost of a leftover unit / unit cost",
    )
    parser.add_argument("--seed", type=int, default=0, help="for the starting stock")
    args = parser.parse_args()

    steps = {
        args.data: "src.data",
        args.forecasts: "src.forecast",
        args.past_forecasts: "src.forecast",
    }
    for path, step in steps.items():
        if not Path(path).is_file():
            parser.exit(1, f"error: {path} not found, run python -m {step} first\n")
    clean, forecasts = pd.read_parquet(args.data), pd.read_parquet(args.forecasts)
    past = pd.read_parquet(args.past_forecasts)
    if "tail" not in forecasts:
        parser.exit(
            1, f"error: {args.forecasts} is out of date, run python -m src.forecast again\n"
        )
    options = {
        "cost_share": args.cost_share,
        "hold_rate": args.hold_rate,
        "seed": args.seed,
    }
    try:
        # Ordering by the forecast alone needs no solver, so a longer test stays quick.
        earlier = compare_shapes(clean, past, FORECAST, **options)
        weeks = past["forecast_date"].nunique()
        title = f"Planned and real cost of {FORECAST} on the {weeks} weeks before the holdout"
        print(shape_report(earlier, title) + "\n", flush=True)
        results = run(clean, forecasts, **options)
        shapes = compare_shapes(clean, forecasts, OPTIMIZER, **options)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")
    print(report(results))
    title = f"Planned and real cost of the {OPTIMIZER} on the holdout"
    print(f"\n{shape_report(shapes, title)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out, index=False)
    print(f"\nWrote {len(results):,} orders to {out}")


if __name__ == "__main__":
    main()
