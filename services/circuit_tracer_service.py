import torch
from transformers import AutoTokenizer

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.graph import Graph, prune_graph
from circuit_tracer.utils.create_graph_files import (
    create_nodes,
    create_used_nodes_and_edges,
)

_model_cache: dict[str, ReplacementModel] = {}

SUPPORTED_MODELS = {
    "google/gemma-2-2b": {
        "transcoder_sets": [
            "gemma",
            "mntss/clt-gemma-2-2b-426k",
            "mntss/clt-gemma-2-2b-2.5M",
        ],
        "backend": "transformerlens",
    },
    "meta-llama/Llama-3.2-1B": {
        "transcoder_sets": ["llama", "mntss/clt-llama-3.2-1b-524k"],
        "backend": "transformerlens",
    },
}


def validate_model_config(model_name: str, transcoder_set: str) -> None:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}. Supported: {list(SUPPORTED_MODELS.keys())}"
        )
    config = SUPPORTED_MODELS[model_name]
    if transcoder_set not in config["transcoder_sets"]:
        raise ValueError(
            f"Unsupported transcoder set '{transcoder_set}' for {model_name}. "
            f"Supported: {config['transcoder_sets']}"
        )


def get_model(model_name: str, transcoder_set: str) -> ReplacementModel:
    cache_key = f"{model_name}::{transcoder_set}"
    if cache_key not in _model_cache:
        backend = SUPPORTED_MODELS[model_name]["backend"]
        _model_cache[cache_key] = ReplacementModel.from_pretrained(
            model_name,
            transcoder_set,
            dtype=torch.bfloat16,
            backend=backend,
        )
    return _model_cache[cache_key]


def run_attribution(
    prompt: str,
    model_name: str,
    transcoder_set: str,
    max_n_logits: int,
    desired_logit_prob: float,
    max_feature_nodes: int,
    batch_size: int,
    node_threshold: float,
    edge_threshold: float,
) -> dict:
    validate_model_config(model_name, transcoder_set)
    model = get_model(model_name, transcoder_set)

    graph: Graph = attribute(
        prompt=prompt,
        model=model,
        max_n_logits=max_n_logits,
        desired_logit_prob=desired_logit_prob,
        batch_size=batch_size,
        max_feature_nodes=max_feature_nodes,
        offload="cpu",
        verbose=False,
    )

    node_mask, edge_mask, cumulative_scores = prune_graph(
        graph,
        node_threshold=node_threshold,
        edge_threshold=edge_threshold,
    )
    node_mask_cpu = node_mask.cpu()
    edge_mask_cpu = edge_mask.cpu()
    scores_cpu = cumulative_scores.cpu()

    tokenizer = AutoTokenizer.from_pretrained(graph.cfg.tokenizer_name)
    nodes_dict = create_nodes(graph, node_mask_cpu, tokenizer, scores_cpu)
    used_nodes, used_edges = create_used_nodes_and_edges(
        graph, nodes_dict, edge_mask_cpu
    )

    feature_nodes = [n for n in used_nodes if n.feature_type == "feature"]
    feature_nodes_sorted = sorted(
        feature_nodes,
        key=lambda n: abs(getattr(n, "activation", 0)),
        reverse=True,
    )
    top_features = [n.model_dump() for n in feature_nodes_sorted[:5]]

    feature_indices = [
        i
        for i, mask_val in enumerate(node_mask_cpu.tolist())
        if mask_val and i < len(graph.selected_features)
    ]
    top_attribution_weight = 0.0
    if feature_indices:
        top_attribution_weight = max(scores_cpu[i].item() for i in feature_indices)

    logit_targets = [
        {
            "token": target.token_str,
            "vocab_idx": target.vocab_idx,
            "probability": graph.logit_probabilities[i].item(),
        }
        for i, target in enumerate(graph.logit_targets)
    ]

    return {
        "nodes": [n.model_dump() for n in used_nodes],
        "edges": used_edges,
        "top_features": top_features,
        "logit_targets": logit_targets,
        "top_attribution_weight": top_attribution_weight,
        "total_feature_nodes": len(feature_nodes),
        "total_edges": len(used_edges),
    }


def run_intervention(
    prompt: str,
    interventions: list[dict],
    model_name: str,
    transcoder_set: str,
    generate: bool = False,
) -> dict:
    validate_model_config(model_name, transcoder_set)
    model = get_model(model_name, transcoder_set)

    intervention_tuples = [
        (i["layer"], i["position"], i["feature_idx"], i["value"])
        for i in interventions
    ]

    with torch.inference_mode():
        baseline_logits, _ = model.feature_intervention(prompt, [])
        intervened_logits, _ = model.feature_intervention(
            prompt, intervention_tuples
        )

    baseline_probs = torch.softmax(baseline_logits[0, -1], dim=-1)
    intervened_probs = torch.softmax(intervened_logits[0, -1], dim=-1)
    delta = intervened_probs - baseline_probs

    k = 10
    baseline_topk = baseline_probs.topk(k)
    intervened_topk = intervened_probs.topk(k)
    delta_topk = delta.abs().topk(k)

    tokenizer = model.tokenizer

    def decode_topk(values, indices):
        return [
            {"token": tokenizer.decode([idx]), "probability": round(val.item(), 6)}
            for val, idx in zip(values, indices)
        ]

    result = {
        "baseline_top_tokens": decode_topk(
            baseline_topk.values, baseline_topk.indices
        ),
        "intervened_top_tokens": decode_topk(
            intervened_topk.values, intervened_topk.indices
        ),
        "top_deltas": [
            {
                "token": tokenizer.decode([idx]),
                "delta": round(delta[idx].item(), 6),
            }
            for idx in delta_topk.indices
        ],
        "generated_text": None,
    }

    if generate:
        seq_len = len(model.tokenizer(prompt).input_ids)
        open_ended_interventions = [
            (i["layer"], slice(seq_len - 1, None, None), i["feature_idx"], i["value"])
            for i in interventions
        ]
        generated_text, _, _ = model.feature_intervention_generate(
            prompt, open_ended_interventions, do_sample=False
        )
        result["generated_text"] = generated_text

    return result
