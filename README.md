# Transformer-based z3 tactic selection

Current workflow is composed of:
- Generating strategies using `z3alpha`. Produced this way strategies serve as training data for the later components.
- Parsing `*.smt2` files into term DAGs (`src/smt_graph.py`, cached in `.cache.db`).
- Encoding the DAGs with a message-passing GNN (`src/gnn.py`) trained end-to-end with the tactic transformer, which attends over the GNN's node states.
- Training on the graphs together with `z3alpha`'s strategies.
- Using the network to produce linear strategy chains.

