"""Retention ideas use only a small set of service and billing facts."""
import json
import os

import requests

ACTIONS = {
    "Contract": "Ask whether the current contract still suits the customer. Offer a plan comparison if they want one.",
    "tenure": "Offer a check-in about the customer's experience so far and ask what could work better.",
    "MonthlyCharges": "Walk through the monthly bill and ask whether the current plan fits their budget.",
    "TotalCharges": "Offer a billing review and explain any charges the customer wants to discuss.",
    "InternetService": "Ask whether the internet plan fits their usage and offer a service review.",
    "TechSupport": "Offer help with setup or service questions and explain the available support options.",
    "PaymentMethod": "Ask whether the current payment method is convenient and explain other available options.",
}


def action_drivers(effects):
    positive = effects[effects > 0].sort_values(ascending=False)
    return [name for name in positive.index if name in ACTIONS][:3]


def local_ideas(effects):
    ideas = [ACTIONS[name] for name in action_drivers(effects)]
    return ideas or ["Offer a routine check-in and ask what the customer would like to improve."]


def ai_ideas(customer, probability, risk_group, effects, unit):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY to enable AI suggestions.")
    drivers = [{"field": name, "value": str(customer[name]),
                "upward_shap_effect": round(float(effects[name]), 4)}
               for name in action_drivers(effects)]
    facts = {"estimated_probability": round(float(probability), 4), "risk_group": risk_group,
             "shap_units": unit, "service_or_billing_drivers": drivers}
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "store": False,
              "messages": [
                  {"role": "system", "content":
                   "Suggest up to three short, practical retention actions using only these facts. "
                   "Explain which supplied service or billing detail supports each idea. "
                   "If no upward drivers are supplied, suggest a neutral check-in. "
                   "Do not invent facts, claim causation, promise discounts or guarantee outcomes."},
                  {"role": "user", "content": json.dumps(facts)}]},
        timeout=20,
    )
    response.raise_for_status()
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("The service returned an unreadable response.") from error
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The service returned no suggestions.")
    return content.strip()
