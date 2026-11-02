"""Streamlit cart planner (optional extra: ``uv sync --extra ui``).

    uv run streamlit run src/recipe_to_cart_agent/ui/app.py

Runs the agent in-process by default; set ``R2C_API_URL`` to call a running API instead.
"""

from __future__ import annotations

import asyncio
import json
import os
from decimal import Decimal

import httpx
import streamlit as st

from recipe_to_cart_agent.agent.graph import plan_recipe
from recipe_to_cart_agent.config import DIETARY_TAGS, STORE_IDS
from recipe_to_cart_agent.schemas import PlanRequest, ShoppingPlan

EXAMPLE = """Weeknight Chili
Serves 4
Ingredients
- 1 lb ground beef
- 1 medium onion, diced
- 2 cloves garlic, minced
- 1 (14.5 oz) can diced tomatoes
- 1 (15 oz) can kidney beans, drained
- 2 tbsp chili powder
- Salt and pepper, to taste
"""


def run(req: PlanRequest) -> ShoppingPlan:
    api = os.environ.get("R2C_API_URL")
    if api:
        r = httpx.post(f"{api}/plan", json=json.loads(req.model_dump_json()), timeout=120)
        r.raise_for_status()
        return ShoppingPlan.model_validate(r.json())
    return asyncio.run(plan_recipe(req))


st.set_page_config(page_title="Recipe to cart", layout="wide")
st.title("Recipe → cart")
st.caption("Synthetic demo catalog: stores, brands and prices are invented.")

left, right = st.columns([3, 2])
with left:
    text = st.text_area("Paste a recipe", EXAMPLE, height=320)
with right:
    store = st.selectbox("Store", STORE_IDS, index=1)
    servings = st.number_input("Servings (0 = as written)", 0, 50, 0)
    budget = st.number_input("Budget $ (0 = none)", 0.0, 500.0, 0.0, step=5.0)
    dietary = st.multiselect("Dietary", DIETARY_TAGS)
    pantry = st.text_input("Already in pantry (comma separated)", "salt, pepper")

if st.button("Build cart", type="primary"):
    req = PlanRequest(
        recipe_text=text,
        store_id=store,
        servings=int(servings) or None,
        budget=Decimal(str(budget)) if budget else None,
        dietary=dietary,
        pantry=[p.strip() for p in pantry.split(",") if p.strip()],
    )
    with st.spinner("Shopping..."):
        plan = run(req)
    st.subheader(f"Total ${plan.total}" + (f" (budget ${plan.budget})" if plan.budget else ""))
    st.dataframe(
        [
            {
                "ingredient": ln.ingredient,
                "product": ln.product_name,
                "packs": ln.packs,
                "unit price": str(ln.unit_price),
                "promo": ln.promo or "",
                "line total": str(ln.line_total),
                "substitute for": ln.substitution_for or "",
                "why": ln.reason,
            }
            for ln in plan.lines
        ],
        use_container_width=True,
    )
    for s in plan.swaps:
        st.info(f"Budget swap: {s}")
    for u in plan.unresolved:
        st.warning(f"Not added: {u}")
    for v in plan.violations:
        st.error(f"Blocked by verify: {v.kind} - {v.detail}")
    with st.expander("Steps and tool calls"):
        st.table([s.model_dump() for s in plan.steps])
