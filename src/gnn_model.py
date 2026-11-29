import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, GINConv, GINEConv, global_mean_pool


# the types of gnn layers we can choose from
#   gin  - our main choice (same as the ST-HACL base paper)
#          it only sees which regions are connected, not how strongly
#   gcn  - used as a second check; it uses the connection strengths as weights
#   gine - a version of gin that also uses the connection strengths
ENCODER_TYPES = ["gin", "gcn", "gine"]


def make_mlp(input_dim, hidden_dim):
    # small two layer network that gin uses inside each layer
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim)
    )


# using two gnn layers to get information from the brain graphs
class GraphEncoder(nn.Module):
    def __init__(self, input_dim=46, hidden_dim=32, encoder="gin"):
        super().__init__()

        if encoder not in ENCODER_TYPES:
            raise ValueError(f"Unknown encoder {encoder}, pick from {ENCODER_TYPES}")

        self.encoder = encoder

        if encoder == "gcn":
            self.conv1 = GCNConv(input_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)

        elif encoder == "gin":
            self.conv1 = GINConv(make_mlp(input_dim, hidden_dim))
            self.conv2 = GINConv(make_mlp(hidden_dim, hidden_dim))

        else:  # gine
            # edge_dim=1 because each edge has one number (its correlation)
            self.conv1 = GINEConv(make_mlp(input_dim, hidden_dim), edge_dim=1)
            self.conv2 = GINEConv(make_mlp(hidden_dim, hidden_dim), edge_dim=1)

    def run_layer(self, conv, x, edge_index, edge_weight):
        # each layer type takes the connection strengths in a different way
        if self.encoder == "gcn":
            # gcn needs positive weights so we use the absolute value
            return conv(x, edge_index, edge_weight.abs())

        if self.encoder == "gin":
            # plain gin ignores the weights completely
            return conv(x, edge_index)

        # gine takes the weights as an edge feature
        # here we keep the sign so it can tell positive and negative apart
        return conv(x, edge_index, edge_weight.unsqueeze(-1))

    def forward(self, graph):
        # getting the node features and connections
        x = graph.x
        edge_index = graph.edge_index
        edge_weight = graph.edge_weight

        # making a batch if we are only using one graph
        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=x.device
            )

        # passing the graph through the two gnn layers
        x = self.run_layer(self.conv1, x, edge_index, edge_weight)
        x = F.relu(x)

        x = self.run_layer(self.conv2, x, edge_index, edge_weight)
        x = F.relu(x)

        # combining the node features into one graph representation
        return global_mean_pool(x, batch)


# model for predicting alzheimers or normal control
class AlzheimerGNN(nn.Module):
    def __init__(self, representation="regular", hidden_dim=32, encoder="gin"):
        super().__init__()

        # number of graphs depends on which method we are testing
        graph_counts = {
            "regular": 1,
            "two_graphs": 2,
            "four_graphs": 4
        }

        if representation not in graph_counts:
            raise ValueError("Unknown graph representation")

        self.representation = representation
        self.encoder_type = encoder
        self.num_graphs = graph_counts[representation]

        # using a separate encoder for each graph
        self.encoders = nn.ModuleList([
            GraphEncoder(hidden_dim=hidden_dim, encoder=encoder)
            for _ in range(self.num_graphs)
        ])

        # using the graph features to predict the class
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * self.num_graphs, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, graphs):
        if len(graphs) != self.num_graphs:
            raise ValueError(
                f"Expected {self.num_graphs} graphs, got {len(graphs)}"
            )

        # getting the embeddings from each graph
        embeddings = [
            encoder(graph)
            for encoder, graph in zip(self.encoders, graphs)
        ]

        # putting all the graph embeddings together
        combined = torch.cat(embeddings, dim=1)

        return self.classifier(combined)


if __name__ == "__main__":
    from build_graphs import construct_graphs, compute_thresholds
    from load_dataset import load_dataset

    # loading the data to test the model
    matrices, labels, filenames = load_dataset()
    thresholds = compute_thresholds(matrices)

    example = construct_graphs(
        matrices[0],
        int(labels[0]),
        thresholds
    )

    # checking that every encoder works with all three graph methods
    for encoder in ENCODER_TYPES:
        for representation, graphs in example.items():
            model = AlzheimerGNN(representation, encoder=encoder)
            output = model(graphs)
            num_params = sum(p.numel() for p in model.parameters())
            print(
                f"{encoder:4s} | {representation:11s}",
                "| Output shape:", tuple(output.shape),
                "| Parameters:", num_params
            )
