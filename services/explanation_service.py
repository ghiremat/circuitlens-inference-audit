import json
import os

from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY", ""),
)

NEMOTRON_MODEL = os.environ.get("NEMOTRON_MODEL") or (
    "nvidia/llama-3.1-nemotron-70b-instruct"
)

SYSTEM_PROMPT = """You are an EU AI Act compliance officer. Your role is to help produce \
plain-English explanations that support transparency obligations under Article 13 of \
Regulation (EU) 2024/1689 (EU AI Act), focusing on traceability of automated decisions.

Given circuit-level attribution data from a language model's internal computation, write \
at most 200 words explaining WHY the model predicted its output (the next-token \
distribution and top candidates). Emphasize the most influential transcoder features, the \
inferred reasoning chain from input through intermediate features toward the reported \
logits, and whether the decision path appears traceable for Article 13 purposes.

Output structure: (1) two or three sentences of causal explanation of the prediction, \
(2) one sentence assessing compliance-oriented traceability (what can and cannot be \
concluded from this evidence). Include an explicit disclaimer that this is a preliminary \
automated assessment, not a substitute for human expert review or a formal legal \
determination.

Do not prescribe what the model should have predicted; describe what the attribution \
data indicates about how the model arrived at its predicted distribution."""


async def generate_explanation(
    prompt: str,
    logit_targets: list[dict],
    top_features: list[dict],
    top_attribution_weight: float,
) -> str:
    response = await client.chat.completions.create(
        model=NEMOTRON_MODEL,
        max_tokens=400,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"""Input prompt: {prompt}

Predicted tokens (by probability):
{json.dumps(logit_targets, indent=2)}

Top contributing transcoder features:
{json.dumps(top_features, indent=2)}

Highest attribution weight: {top_attribution_weight:.4f}

Generate the Article 13-oriented explanation.""",
            },
        ],
    )
    content = response.choices[0].message.content
    return content if content is not None else ""
