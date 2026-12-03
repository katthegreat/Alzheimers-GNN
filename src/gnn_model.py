import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, GINConv, GINEConv, global_mean_pool


# gin: main model, ignores edge weights
# gcn: robustness check, uses |weight|
# gine: gin variant that uses the signed weight as an edge feature
ENCODER_TYPES = ["gin", "gcn", "gine"]

GRAPH_COUNTS = {"regular": 1, "two_graphs": 2, "four_graphs": 4}


def make_mlp(input_dim, hidden_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )


class GraphEncoder(nn.Module):
    def __init__(self, input_dim=46, hidden_dim=32, encoder="gin", num_layers=2):
        super().__init__()

        if encoder not in ENCODER_TYPES:
            raise ValueError(f"Unknown encoder {encoder}, pick from {ENCODER_TYPES}")
        self.encoder = encoder

        self.convs = nn.ModuleList()
        for layer in range(num_layers):
            in_dim = input_dim if layer == 0 else hidden_dim
            if encoder == "gcn":
                self.convs.append(GCNConv(in_dim, hidden_dim))
            elif encoder == "gin":
                self.convs.append(GINConv(make_mlp(in_dim, hidden_dim)))
            else:
                self.convs.append(GINEConv(make_mlp(in_dim, hidden_dim), edge_dim=1))

    def run_layer(self, conv, x, edge_index, edge_weight):
        if self.encoder == "gcn":
            # gcn needs non-negative weights
            return conv(x, edge_index, edge_weight.abs())
        if self.encoder == "gin":
            return conv(x, edge_index)
        return conv(x, edge_index, edge_weight.unsqueeze(-1))

    def forward(self, graph):
        x, edge_index, edge_weight = graph.x, graph.edge_index, graph.edge_weight

        # a single (unbatched) graph has no batch vector
        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        for conv in self.convs:
            x = F.relu(self.run_layer(conv, x, edge_index, edge_weight))

        return global_mean_pool(x, batch)


class AlzheimerGNN(nn.Module):
    def __init__(self, representation="regular", hidden_dim=32, encoder="gin",
                 num_layers=2, shared_encoder=False, input_dim=46):
        super().__init__()

        if representation not in GRAPH_COUNTS:
            raise ValueError("Unknown graph representation")

        self.representation = representation
        self.encoder_type = encoder
        self.num_graphs = GRAPH_COUNTS[representation]

        # one branch per graph, or a single shared branch so the model
        # stays about the same size regardless of the number of graphs
        self.shared_encoder = shared_encoder
        num_encoders = 1 if shared_encoder else self.num_graphs
        self.encoders = nn.ModuleList([
            GraphEncoder(input_dim=input_dim, hidden_dim=hidden_dim, encoder=encoder,
                         num_layers=num_layers)
            for _ in range(num_encoders)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * self.num_graphs, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2),
        )

    def embed(self, graphs):
        if len(graphs) != self.num_graphs:
            raise ValueError(f"Expected {self.num_graphs} graphs, got {len(graphs)}")

        if self.shared_encoder:
            embeddings = [self.encoders[0](graph) for graph in graphs]
        else:
            embeddings = [encoder(graph) for encoder, graph in zip(self.encoders, graphs)]

        return torch.cat(embeddings, dim=1)

    def forward(self, graphs):
        return self.classifier(self.embed(graphs))


if __name__ == "__main__":
    from build_graphs import construct_graphs, compute_thresholds
    from load_dataset import load_dataset

    matrices, labels, filenames = load_dataset()
    example = construct_graphs(matrices[0], int(labels[0]), compute_thresholds(matrices))

    for encoder in ENCODER_TYPES:
        for representation, graphs in example.items():
            model = AlzheimerGNN(representation, encoder=encoder,
                                 input_dim=matrices.shape[1])
            output = model(graphs)
            num_params = sum(p.numel() for p in model.parameters())
            print(f"{encoder:4s} | {representation:11s}",
                  "| Output shape:", tuple(output.shape),
                  "| Parameters:", num_params)
