
import json
import sys
from pathlib import Path

import numpy as np

from src.graph import Building
from src.wfc_building import WFCBuilding
from src.human import Human



EXPLORATION = 0.3



def generate_building_json(difficulty=5, seed=10, number_of_humans=3):

    print(f"Generating building with difficulty {difficulty}...")

    # Generate the difficulty-based graph first.
    np.random.seed(seed)

    base_building = Building(
        difficulty=difficulty,
        verbose=False
    )

    # Generate the same building using the hybrid WFC router.
    building = WFCBuilding(
        floors=base_building.floors,
        width=base_building.width,
        length=base_building.length,
        difficulty=difficulty,
        grid_resolution=2,
        seed=seed,
        generate_routes=True,
    )

    graph = building.graph

    
    humans = []

    for i in range(number_of_humans):

        # Give each human a different random seed.
        np.random.seed(seed + i + 1)

        # Create a completely new Human instance.
        human = Human(exploration=EXPLORATION)

        # Generate this human's individual path.
        human_path, human_path_types = human.get_path(building)

        humans.append({
            "id": i + 1,
            "exploration": human.exploration,
            "path": [
                list(position) for position in human_path
            ],
            "path_types": human_path_types
        })

        print(
            f"Human {i + 1}: "
            f"{len(human_path)} positions"
        )

    
    nodes = []

    for position, attributes in graph.nodes(data=True):

        nodes.append({
            "position": list(position),
            "attributes": dict(attributes)
        })

    
    edges = []
    routes = []

    hybrid_routes = {
        (route.source, route.target): route
        for route in building.routes
    }

    for source, target, attributes in graph.edges(data=True):

        edge_type = attributes.get("type", "floor")

        edges.append({
            "source": list(source),
            "target": list(target),
            "attributes": {
                **attributes,
                "kind": edge_type
            }
        })

        if edge_type not in ("stair", "slide"):
            continue

        route = hybrid_routes.get((source, target))

        if route is None:
            route = hybrid_routes.get((target, source))

        if route is None:
            raise RuntimeError(
                f"No hybrid route found for {edge_type}: "
                f"{source} -> {target}"
            )

        # Use the final accepted geometry from the hybrid router.
        geometry = building.validate_accepted_geometry(route)

        routes.append({
            "id": route.route_id,
            "type": edge_type,
            "source": list(source),
            "target": list(target),

            # NEW: Tell Blender whether this is a direct stair.
            "direct_stair": route.direct_stair,

            "geometry": [
                list(point) for point in geometry
            ]
        })

   
    data = {
        "schema_version": 1,

        "coordinate_system": {
            "axis_order": "x,y,z",
            "up_axis": "z",
            "unit": "graph_unit",
            "blender_units_per_graph_unit": 1.0,
            "origin": [0, 0, 0]
        },

        "generation": {
            "generator": "difficulty_based_hybrid_wfc",
            "difficulty": difficulty,
            "seed": seed,
            "grid_resolution": building.grid_resolution,
            "vertical_grid_resolution": building.vertical_grid_resolution
        },

        "building": {
            "floors": building.floors,
            "length": building.length,
            "width": building.width,
            "floor_elevations": list(range(building.floors)),
            "start": list(building.start_pos),
            "exit": list(building.exit_pos)
        },

        "graph": {
            "nodes": nodes,
            "edges": edges,
            "solution_path": [
                list(position) for position in building.path
            ]
        },

        # All individual human paths.
        "humans": humans,

        # Keep the first human under the old key
        # for compatibility with the previous Blender script.
        "human": humans[0],

        "routes": routes
    }

    output_path = Path("results/difficulty_building.json")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    print("\nBUILDING GENERATED!")

    print("Difficulty:", difficulty)
    print("Dimensions:", building.length, "x", building.width)
    print("Floors:", building.floors)

    print("Graph nodes:", len(nodes))
    print("Graph edges:", len(edges))

    print(
        "Stairs:",
        sum(r["type"] == "stair" for r in routes)
    )

    print(
        "Slides:",
        sum(r["type"] == "slide" for r in routes)
    )

    print("Hybrid routes:", len(building.routes))

    print("\nHUMANS")

    for human in humans:
        print(
            f"Human {human['id']}: "
            f"{len(human['path'])} positions"
        )

        print("Path:", human["path"])

    print("\nOutput:", output_path.resolve())



if __name__ == "__main__":
    difficulty = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    number_of_humans = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    generate_building_json(
        difficulty=difficulty,
        seed=seed,
        number_of_humans=number_of_humans
    )