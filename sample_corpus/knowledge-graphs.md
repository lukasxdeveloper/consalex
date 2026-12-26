# Knowledge Graphs

A knowledge graph represents information as nodes and edges. Nodes are documents, concepts, or entities; edges describe relationships such as "shares a topic with" or "defines".

## Entities and concepts

Entity extraction finds names and defined terms inside text. A sentence such as "Vulkan is a low-level graphics API" links the entity Vulkan to a short definition. When two documents mention the same entity, the graph can connect them even if their wording differs.

## Synaptic filaments

In a visual knowledge base, edges can be drawn as filaments between nodes. As more sources are added, related clusters become visible, and selecting a node reveals its neighbours, its indexed chunks, and the terms that justify each connection.

## Optimization

Graph optimization recomputes edge weights after many insertions. Rare shared terms should count more than very common ones, and a node degree can be used to scale how prominent a node appears in a visualization.
