"""Cost analysis for model comparison, especially LLM-based classifiers."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Approximate costs per 1M tokens (USD)
LLM_COSTS = {
    "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.0},
    "gpt-4o": {"input": 2.5, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

# Rough per-classification token estimates
AVG_INPUT_TOKENS = 800   # ~3000 chars of text + system prompt + few-shot
AVG_OUTPUT_TOKENS = 80   # JSON response with reasoning


def estimate_llm_cost(
    model_name: str,
    num_classifications: int,
    input_tokens_per_item: int = AVG_INPUT_TOKENS,
    output_tokens_per_item: int = AVG_OUTPUT_TOKENS,
) -> dict:
    """Estimate total cost for LLM-based classification."""
    costs = LLM_COSTS.get(model_name, {"input": 3.0, "output": 15.0})

    total_input = num_classifications * input_tokens_per_item
    total_output = num_classifications * output_tokens_per_item

    input_cost = (total_input / 1_000_000) * costs["input"]
    output_cost = (total_output / 1_000_000) * costs["output"]
    total_cost = input_cost + output_cost

    return {
        "model": model_name,
        "num_classifications": num_classifications,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "input_cost_usd": round(input_cost, 4),
        "output_cost_usd": round(output_cost, 4),
        "total_cost_usd": round(total_cost, 4),
        "cost_per_item_usd": round(total_cost / num_classifications, 6),
    }


def cost_accuracy_comparison(
    model_results: pd.DataFrame,
    llm_costs: dict | None = None,
) -> pd.DataFrame:
    """Add cost column to model comparison and compute accuracy-per-dollar.

    Args:
        model_results: DataFrame from compare_models with 'model', 'accuracy', 'f1_macro' columns
        llm_costs: Dict mapping model name to cost info from estimate_llm_cost or LLMClassifier.get_cost_estimate()
    """
    df = model_results.copy()

    # TF-IDF and transformer models have negligible marginal cost
    df["cost_per_1000"] = 0.0

    if llm_costs:
        for model_name, cost_info in llm_costs.items():
            mask = df["model"].str.contains(model_name.split("-")[1], case=False)
            if mask.any():
                cost_per_item = cost_info.get("cost_per_item_usd", cost_info.get("cost_per_classification", 0))
                df.loc[mask, "cost_per_1000"] = round(cost_per_item * 1000, 4)

    # Accuracy per dollar (higher is better; avoid division by zero)
    df["accuracy_per_dollar"] = df.apply(
        lambda row: round(row["f1_macro"] / row["cost_per_1000"], 2) if row["cost_per_1000"] > 0 else float("inf"),
        axis=1,
    )

    print("\n" + "=" * 80)
    print("COST-ACCURACY ANALYSIS")
    print("=" * 80)
    print(df[["model", "f1_macro", "latency_ms", "cost_per_1000", "accuracy_per_dollar"]].to_string(
        index=False, float_format="%.4f"
    ))

    # Budget tier recommendations
    print("\nRecommendations by budget tier:")
    free_models = df[df["cost_per_1000"] == 0].sort_values("f1_macro", ascending=False)
    if not free_models.empty:
        best_free = free_models.iloc[0]
        print(f"  Free tier:   {best_free['model']} (F1: {best_free['f1_macro']:.4f})")

    paid_models = df[df["cost_per_1000"] > 0].sort_values("accuracy_per_dollar", ascending=False)
    if not paid_models.empty:
        best_value = paid_models.iloc[0]
        print(f"  Best value:  {best_value['model']} (F1: {best_value['f1_macro']:.4f}, ${best_value['cost_per_1000']:.4f}/1K)")

    best_overall = df.sort_values("f1_macro", ascending=False).iloc[0]
    print(f"  Best quality: {best_overall['model']} (F1: {best_overall['f1_macro']:.4f})")

    return df
