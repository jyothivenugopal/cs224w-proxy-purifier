"""Fit a Proxy-Purifier using precomputed graph and teacher embeddings."""

import argparse
from pathlib import Path

import torch

from knowledge_compression_loss import KnowledgeCompressionLoss
from proxy_purifier import ProxyPurifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, help="Optional .pt file with aligned graph and teacher tensors.")
    args = parser.parse_args()

    torch.manual_seed(42)
    if args.embeddings is None:
        graph = torch.randn(64, 8)
        teacher = graph @ torch.randn(8, 12)
    else:
        cached = torch.load(args.embeddings, map_location="cpu", weights_only=True)
        graph, teacher = cached["graph"], cached["teacher"]
    graph, teacher = graph.detach().float(), teacher.detach().float()
    if graph.ndim != 2 or teacher.ndim != 2 or len(graph) != len(teacher) or len(graph) < 2:
        raise ValueError("Provide two row-aligned matrices with at least two examples.")

    # Reserve the final graph row to demonstrate teacher-free inference.
    train_graph, train_teacher = graph[:-1], teacher[:-1]
    model = ProxyPurifier(graph.size(1), teacher.size(1), hidden_dim=32)
    objective = KnowledgeCompressionLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(100):
        optimizer.zero_grad()
        loss = objective(model(train_graph), train_teacher)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        embedding = model(graph[-1:])
    print(f"Final training loss: {loss.item():.4f}")
    print(f"Held-out purified embedding shape: {tuple(embedding.shape)}")


if __name__ == "__main__":
    main()
