from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import gamma

HUMAN_HEIGHT = 0.65
STAIR_HEIGHT = 0.07
MARGIN = 0.03


class Building(object):
    def __init__(self,
                 difficulty: int = 3,
                 node_res: int = 1,
                 verbose: bool = False,
                 record: bool = False) -> None:
        assert isinstance(difficulty, int) and difficulty in np.arange(1, 11), f"difficulty should be between 1 and 10. Got {difficulty}"
        
        self.configure_difficulty(difficulty)
        self.start_pos = (self.length-1, self.width-1, self.floors-1)
        self.exit_pos = (0, 0, 0)
        self.difficulty = difficulty
        self.node_res = node_res
        
        self.record_history = record
        self.graph_history = []
        
        invalid_graph = True
        while invalid_graph:
            self.graph = self.initialize_graph()
            
            if self.record_history:
                self.graph_history = [self.graph.copy()]
                
            self.num_recur = 0
            self.max_recur = 2_000
            
            print("Generating solution path...")
            path = self.generate_path(graph=self.graph, 
                                            start=self.start_pos, 
                                            targets=[self.exit_pos], 
                                            path=np.empty((0, 3), dtype = int), 
                                            visited=set(), 
                                            reserved_space=set(),
                                            p_intra=self.p_intra_sol,
                                            p_inter=self.p_inter_sol,
                                            min_edges=self.min_edges,
                                            max_edges=self.max_edges)
            self.path = list(map(tuple, path.tolist()))
            
            self.graph = self.update_graph(graph=self.graph, path=self.path)
            
            if verbose:
                self.display_graph(graph=self.graph)
            
            print("Populating graph...")
            self.graph, self.all_valid_notes = self.populate_graph(graph=self.graph, 
                                            path=self.path, 
                                            non_solution_edges=self.non_solution_edges,
                                            p_intra_pop=self.p_intra_pop,
                                            p_inter_pop=self.p_inter_pop)
            losing_nodes, unreachable_nodes, errors = self.validate_graph()

            print("Population errors")
            print(errors)
            
            if not self.allow_dead_ends:
                print("Removing dead ends...")
                for start in losing_nodes:
                    self.num_recur = 0
                    path = self.generate_path(graph=self.graph, 
                                            start=start, 
                                            targets=self.path, 
                                            path=np.empty((0, 3), dtype = int), 
                                            visited=set(), 
                                            reserved_space=set(),
                                            p_intra=self.p_intra_sol if not self.graph.nodes[start]["type"].endswith("tail") else 1,
                                            p_inter=self.p_inter_sol if not self.graph.nodes[start]["type"].endswith("tail") else 0,
                                            min_edges=1,
                                            max_edges=3)
                    path = list(map(tuple, path.tolist()))
                    self.graph = self.update_graph(graph=self.graph, path=path)
                    
                    _, unreachable_nodes, errors = self.validate_graph()
                    if unreachable_nodes:
                        print("Unreachable nodes:")
                        print(errors)
                
                losing_nodes, _, errors = self.validate_graph()
                if losing_nodes:
                    print("Dead end nodes:")
                    print(errors)
                
            if unreachable_nodes == [] and (self.allow_dead_ends or losing_nodes == []):
                invalid_graph = False
            
        if verbose:
            self.display_graph(graph=self.graph)
        
        print("Level created")

    def configure_difficulty(self, difficulty: int) -> None:
        min_area = 3
        self.floors = np.random.randint(max(2, difficulty-3), difficulty + 2)
        self.width = np.random.randint(max(min_area, difficulty-3), difficulty + min_area)
        self.length = np.random.randint(max(min_area, difficulty-3), difficulty + min_area)
        volume = self.length * self.width * self.floors

        self.min_edges = int(np.ceil(volume * 0.1))
        self.max_edges = int(np.ceil(volume * 0.2))
        self.non_solution_edges = int(np.ceil(volume * (0.15 * difficulty)))
        self.p_intra_sol = 0.9
        self.p_inter_sol = 0.1
        self.p_intra_pop = 0.99
        self.p_inter_pop = 0.01
        self.alpha = difficulty
        self.beta = 0.8
        self.std = 1
        self.allow_dead_ends = difficulty > 5
        
        return
    
    def initialize_graph(self) -> nx.DiGraph:
        # Create a graph with no edges
        graph = nx.grid_graph(dim = (self.floors, self.width, self.length))
        graph = nx.DiGraph(nx.create_empty_copy(graph))
        nx.set_node_attributes(graph, "wall", "type")
        nx.set_node_attributes(graph, True, "dead_end")
        nx.set_node_attributes(graph, False, "traversable")
        graph.nodes[self.start_pos]["type"] = "floor"
        graph.nodes[self.start_pos]["traversable"] = True
        
        return graph

    @staticmethod
    def gaussian_weight(u: tuple[int], v: tuple[int], std: float = 1.0) -> float:
        return np.exp(-1/2 * np.linalg.norm(u - v, axis = 1)**2 / std**2)
    
    def node_weight(self, target_nodes: list[tuple[int]], alpha: float, beta: float) -> float:
        """Returns the weight for a source node given by 
        the gamma function where the input is the shortest
        path length from the closest node in the solution path
        to the target node

        Args:
            target_nodes (list[tuple[int]]): list of target node(s)

        Returns:
            float: the weight(s)
        """
        # Run a shortest path algorithm
        all_distances = []
        for node in target_nodes:
            distance, path = nx.multi_source_dijkstra(self.graph, self.path, node, weight = "weight")
            all_distances.append(distance)
        all_distances = np.asarray(all_distances)
        
        # Compute weights by the gamma function
        return 1e-5 + gamma.pdf(all_distances, alpha, scale=1/beta)
        
    
    def generate_path(self,
                      graph: nx.DiGraph, 
                      start: tuple[int], 
                      targets: list[tuple[int]], 
                      path: list,
                      visited: set,
                      reserved_space: set,
                      min_edges: int = 2,
                      max_edges: int = 10,
                      p_intra: float = 0.9,
                      p_inter: float = 0.1) -> np.ndarray:
        no_solution = np.empty((0, 3), dtype = int)
        
        # Stop criterion
        if (start in targets):
            if (min_edges <= len(path) <= max_edges):
                path = np.append(path, [start], axis = 0)
                return path
            else:
                return no_solution
        
        if len(path) >= max_edges:
            return no_solution
        
        if self.num_recur >= self.max_recur:
            return no_solution
        
        self.num_recur += 1
        
        # Add our current node to the path
        path = np.append(path, [start], axis = 0)
        visited.add(start)
        
        # Draw from a categorical distr, whether to ascend/descend/stay
        order = np.random.choice(["intra", "inter"], 2, p = [p_intra, p_inter], replace=False) if p_intra != 1 else ["intra"]
        for c in order:
            avail_neigh = self.get_neighbors(start, step=c)
            new_p_intra, new_p_inter = self.update_transition_probabilities(p_intra, p_inter, step=c)
            
            if not avail_neigh:
                continue
            
            # Reorder neighbors according to their distance from the source node
            w_neigh = self.gaussian_weight(np.repeat([start], len(avail_neigh), axis = 0), avail_neigh, std = self.std)
            w_neigh = w_neigh / sum(w_neigh)
            neigh_order_idx = np.random.choice(np.arange(len(avail_neigh)), size = len(avail_neigh), replace = False, p = w_neigh)

            for idx in neigh_order_idx:
                n = avail_neigh[idx]
                
                # Only expand for non-visited wall nodes or 
                # (in the case of dead end removal) solution path floor nodes
                if n in visited:
                    continue
                if not (graph.nodes[n]["type"] == "wall" or (n in targets and graph.nodes[n]["type"] == "floor")):
                    continue
                
                newly_reserved = set()
                
                if c == "inter":
                    intersected = self.get_intersected_nodes(start, n)

                    # Reject stairs/slides crossing this branch's floor path
                    if intersected & visited:
                        continue

                    # Reject stairs/slides crossing another proposed stair/slide
                    if intersected & reserved_space:
                        continue

                    # Reject geometry already committed to the graph.
                    # This matters especially during dead-end removal.
                    if any(
                        graph.nodes[node]["type"] != "wall"
                        for node in intersected
                    ):
                        continue

                    newly_reserved = intersected
                    reserved_space.update(newly_reserved)
                    
                solution = self.generate_path(graph,
                                                n,
                                                targets,
                                                path,
                                                visited,
                                                reserved_space,
                                                min_edges=min_edges,
                                                max_edges=max_edges,
                                                p_intra=new_p_intra,
                                                p_inter=new_p_inter)
                if solution.size != 0:
                    return solution

                # Backtrack: release reservations made by this candidate
                reserved_space.difference_update(newly_reserved)

        visited.remove(start)
        return no_solution

                

    def populate_graph(self, 
                       graph: nx.Graph,
                       path: list[tuple],
                       non_solution_edges: int,
                       p_intra_pop: float,
                       p_inter_pop: float) -> nx.DiGraph:
        # Define nodes to expand. Cannot be stair/slide head nodes nor the exit node
        all_valid_nodes = path[:-1].copy() 
        for i in range(len(path) - 1):
            valid = path[i][-1] == path[i + 1][-1]
            if not valid:
                all_valid_nodes.remove(path[i])
        all_weights = self.node_weight(all_valid_nodes, alpha=self.alpha, beta=self.beta)
        
        for _ in range(non_solution_edges):
            if not all_valid_nodes:
                break
            
            # (Re)-normalize the weights
            normalized_weights = all_weights / np.sum(all_weights)
            node_type = nx.get_node_attributes(graph, "type")
            node_dead_end = nx.get_node_attributes(graph, "dead_end")
            
            # Categorically sample a node from all connected nodes
            node_idx = np.random.choice(np.arange(len(all_valid_nodes)), size = 1, p = normalized_weights)
            node = all_valid_nodes[node_idx.item()]
            
            # We can only ascend/descend on dead ends which are not stair/slide heads/tails
            p_intra = 1 if (not node_dead_end[node] or node_type[node] in ("stair_head", "stair_tail", "slide_head", "slide_tail")) else p_intra_pop
            p_inter = 0 if (p_intra == 1) else p_inter_pop
            
            # Draw from a categorical distr, whether to ascend/descend/stay
            order = np.random.choice(["intra", "inter"], 2, p = [p_intra, p_inter], replace=False) if p_intra != 1 else ["intra"]
            for c in order:
                avail_neigh = self.get_neighbors(node, step=c)
                avail_neigh = self.prune_neighbors(graph, node, avail_neigh, step=c)
                    
                if avail_neigh:
                    break
                    
            # Only if there are neighbors to connect
            if avail_neigh:
                w_neigh = self.gaussian_weight(np.repeat([node], len(avail_neigh), axis = 0), avail_neigh, std = self.std)
                w_neigh = w_neigh / sum(w_neigh)
                new_node_idx = np.random.choice(np.arange(len(avail_neigh)), size = 1, p = w_neigh)
                new_node = avail_neigh[new_node_idx.item()]
                
                # Add the new path
                assert nx.has_path(graph, self.start_pos, node), (
                f"Selected node {node} is unreachable before expansion"
                )
                self.update_graph(graph, [node, new_node])  
                assert nx.has_path(graph, self.start_pos, new_node), (
                f"New node {new_node} became unreachable after expansion"
                )
                  
                all_valid_nodes.append(new_node)
                all_weights = np.append(all_weights, self.node_weight([new_node], alpha=self.alpha, beta=self.beta))
                
                # If we made a stair/slide, it's no longer valid
                if c == "inter":
                    all_weights = np.delete(all_weights, all_valid_nodes.index(node))
                    all_valid_nodes.remove(node)                  
            else:
                all_weights = np.delete(all_weights, all_valid_nodes.index(node))
                all_valid_nodes.remove(node)
        
        return graph, all_valid_nodes

    def get_neighbors(self, node: tuple[int], step: str) -> list[tuple[int]]:
        if step == "intra":
            # Only look at valid neighbors on the same floor
            non_diag_neigh = [[-1, 0], [0, -1], [0, 1], [1, 0]]
            avail_neigh = set((max(0, min(node[0]+i, self.length-1)), max(0, min(node[1]+j, self.width-1)), node[-1]) for i, j in non_diag_neigh)
            avail_neigh.discard(node)
            avail_neigh = list(avail_neigh)
            assert not np.any([avail_neigh[i] > (self.length-1, self.width-1, self.floors-1) for i in range(len(avail_neigh))]), "One or more of the node neighbors exceed the building's dimensions"
        else:
            avail_neigh = np.indices((self.length, self.width, self.floors)).reshape(3, -1).T
            avail_neigh = avail_neigh[avail_neigh[...,-1] != node[-1]]
            avail_neigh = list(map(tuple, avail_neigh.tolist()))
            # TODO: Do a wall check on these
        
        return avail_neigh

    def prune_neighbors(self,
                        graph: nx.DiGraph,
                        node: tuple[int],
                        neigbors: list[tuple[int]],
                        step: str) -> list[tuple[int]]:

        node_type = graph.nodes[node]["type"]

        # Prune available neighbors
        for n in neigbors.copy():
            neighbor_type = graph.nodes[n]["type"]
            
            if step == "inter":
                # Inter floor connections must start at a floor tile...
                if node_type != "floor":
                    neigbors.remove(n)
                    continue
            
                #... and end at a wall tile
                if neighbor_type != "wall":
                    neigbors.remove(n)
                    continue
                
            # No traversal on spaces occupied by empty space
            if neighbor_type == "empty":
                neigbors.remove(n)
                continue
            
            # If it intersects another node, it shouldn't be allowed
            intersections = self.get_intersected_nodes(node, n)
            if any(graph.nodes[i]["type"] != "wall" for i in intersections):
                neigbors.remove(n)
                continue
            
            # We don't want open spaces/loops # TODO: Consider whether this should be included
            if nx.has_path(graph, node, n):
                neigbors.remove(n)
                continue
            
            if nx.has_path(graph, n, node):
                neigbors.remove(n)
                continue
            
            # For a bidirectional connection, we need to check both paths
            edge_check = [(node, n)]
            if node[-1] == n[-1]:
                edge_check.append((n, node))
            
            for u, v in edge_check:
                # We do not want to accidentally create a shortcut or another solution path than the intended
                if nx.has_path(graph, self.start_pos, u) and nx.has_path(graph, v, self.exit_pos):
                    if (nx.dijkstra_path_length(graph, self.start_pos, u) + 1 + \
                        nx.dijkstra_path_length(graph, v, self.exit_pos)
                        <= len(self.path)):
                            neigbors.remove(n)
                            break
        
        return neigbors
    
    def update_transition_probabilities(self, 
                                        p_intra: float, 
                                        p_inter: float, 
                                        step: str) -> tuple[float]:
        if step == "intra":
            # Make it more likely to ascend/descend after an intra-step
            new_p_intra = p_intra * 0.9 if p_intra != 1 else self.p_intra_sol
            new_p_inter = (1 - new_p_intra) if p_inter != 0 else self.p_inter_sol
        else:
            # An ascend or descend should always be followed by an intra-floor step
            new_p_intra = 1
            new_p_inter = 0
        
        return new_p_intra, new_p_inter
        

    def validate_graph(self) -> tuple[list[tuple], list[tuple], list[str]]:
        graph = self.graph

        unreachable = []
        dead_ends = []
        errors = []

        # Check that start and exit exist
        if self.start_pos not in graph:
            errors.append(f"Start node {self.start_pos} is missing")
            return dead_ends, unreachable, errors

        if self.exit_pos not in graph:
            errors.append(f"Exit node {self.exit_pos} is missing")
            return dead_ends, unreachable, errors

        # Check reachability from the start
        reachable = nx.descendants(graph, self.start_pos)
        reachable.add(self.start_pos)

        # Check every traversable node
        for node, attr in graph.nodes(data=True):
            node_type = attr.get("type")
            traversable = attr.get("traversable", False)
            dead_end = attr.get("dead_end", False)

            if traversable:
                # Every traversable node must be reachable from start
                if node not in reachable:
                    unreachable.append(node)

                # Dead ends must have a route to the exit
                if dead_end and not nx.has_path(graph, node, self.exit_pos):
                    dead_ends.append(node)

            # Walls and empty spaces must not be traversable
            if node_type in ("wall", "empty") and traversable:
                errors.append(
                    f"Node {node} is marked traversable but has type '{node_type}'"
                )

            # Check that stair and slide heads have the correct outgoing edge
            if node_type in ("stair_head", "slide_head"):
                expected_edge = "stair" if node_type == "stair_head" else "slide"

                matching_edges = [
                    (u, v, data)
                    for u, v, data in graph.out_edges(node, data=True)
                    if data.get("type") == expected_edge
                ]

                if len(matching_edges) != 1:
                    errors.append(
                        f"{node_type} {node} should have exactly one outgoing "
                        f"'{expected_edge}' edge"
                    )

            # Check that stair and slide tails have a corresponding incoming edge
            if node_type in ("stair_tail", "slide_tail"):
                expected_edge = "stair" if node_type == "stair_tail" else "slide"

                matching_edges = [
                    (u, v, data)
                    for u, v, data in graph.in_edges(node, data=True)
                    if data.get("type") == expected_edge
                ]

                if not matching_edges:
                    errors.append(
                        f"{node_type} {node} has no incoming '{expected_edge}' edge"
                    )

        # Validate every edge
        for u, v, data in graph.edges(data=True):
            edge_type = data.get("type")

            if not graph.nodes[u].get("traversable", False):
                errors.append(f"Edge {u} -> {v} starts at a non-traversable node")

            if not graph.nodes[v].get("traversable", False):
                errors.append(f"Edge {u} -> {v} ends at a non-traversable node")

            if edge_type == "floor":
                # Floor connections must stay on the same floor
                if u[2] != v[2]:
                    errors.append(f"Floor edge {u} -> {v} changes floors")

                # Floor connections must be directly adjacent
                elif abs(u[0] - v[0]) + abs(u[1] - v[1]) != 1:
                    errors.append(f"Invalid floor connection: {u} -> {v}")

            elif edge_type == "stair":
                if graph.nodes[u].get("type") != "stair_head":
                    errors.append(f"Stair edge {u} -> {v} does not start at a stair head. Got {graph.nodes[u].get('type')}")

                if graph.nodes[v].get("type") != "stair_tail":
                    errors.append(f"Stair edge {u} -> {v} does not end at a stair tail. Got {graph.nodes[v].get('type')}")

                if u[2] >= v[2]:
                    errors.append(f"Stair edge {u} -> {v} does not ascend")

            elif edge_type == "slide":
                if graph.nodes[u].get("type") != "slide_head":
                    errors.append(f"Slide edge {u} -> {v} does not start at a slide head. Got {graph.nodes[u].get('type')}")

                if graph.nodes[v].get("type") != "slide_tail":
                    errors.append(f"Slide edge {u} -> {v} does not end at a slide tail. Got {graph.nodes[v].get('type')}")

                if u[2] <= v[2]:
                    errors.append(f"Slide edge {u} -> {v} does not descend.")

            else:
                errors.append(f"Edge {u} -> {v} has invalid type '{edge_type}'")

        return dead_ends, unreachable, errors


    def update_graph(self,
                     graph: nx.DiGraph,
                     path: list[tuple]) -> nx.DiGraph:
        # Draw solution path
        for node_start, node_end in zip(path[:-1], path[1:]):
            graph.nodes[node_start]["dead_end"] = False
            graph.nodes[node_start]["traversable"] = True
            graph.nodes[node_end]["traversable"] = True
            
            # Ascend
            if node_start[-1] < node_end[-1]:
                graph.remove_edges_from(list(graph.out_edges(node_start)))
                graph.add_edge(node_start, node_end, type="stair")
                graph.nodes[node_start]["type"] = "stair_head"
                graph.nodes[node_end]["type"] = "stair_tail"
                nodes_to_update = self.get_intersected_nodes(node_start, node_end)
                
                for node in nodes_to_update:
                    if graph.nodes[node]["type"] == "wall":
                        graph.nodes[node]["type"] = "empty"
            # Descend
            elif node_start[-1] > node_end[-1]:
                graph.remove_edges_from(list(graph.out_edges(node_start)))
                graph.add_edge(node_start, node_end, type="slide")
                graph.nodes[node_start]["type"] = "slide_head"
                graph.nodes[node_end]["type"] = "slide_tail"

                nodes_to_update = self.get_intersected_nodes(node_start, node_end)
                
                for node in nodes_to_update:
                    if graph.nodes[node]["type"] == "wall":
                        graph.nodes[node]["type"] = "empty"
            # Stay
            else:        
                attr = nx.get_node_attributes(graph, "type")
                graph.add_edge(node_start, node_end, type="floor")
                
                if not attr[node_end] in ("stair_head", "stair_tail", "slide_head", "slide_tail"):
                    graph.nodes[node_end]["type"] = "floor"
                
                # If the node we go to ascends/descends or is the exit, it shouldn't be bidirectional
                if not (attr[node_end] == "stair_head" or attr[node_end] == "slide_head" or node_end == self.exit_pos):
                    graph.add_edge(node_end, node_start, type="floor")
            
            if node_end == self.exit_pos:
                graph.nodes[node_end]["dead_end"] = False
            
            if self.record_history:
                self.graph_history.append(graph.copy())
            
        return graph

    @staticmethod
    def ray_intersects_many_aabbs(origin, direction, boxes_min, boxes_max, max_dist=np.inf):
        """
        origin: (3,) array-like [x, y, z]
        direction: (3,) array-like [dx, dy, dz] (does not need to be normalized)
        boxes_min: (M, 3) array of min corners for M boxes
        boxes_max: (M, 3) array of max corners for M boxes
        max_dist: float (use 1.0 if direction is a segment vector p2 - p1)
        
        Returns:
            hits: (M,) boolean array
            t_enter: (M,) float array of entry distances (np.nan if missed)
        """
        origin = np.asarray(origin, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        boxes_min = np.asarray(boxes_min, dtype=np.float64)
        boxes_max = np.asarray(boxes_max, dtype=np.float64)

        # Precompute inverse direction once for the single ray
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_dir = 1.0 / direction
            t1 = (boxes_min - origin) * inv_dir
            t2 = (boxes_max - origin) * inv_dir

        # Entry and exit per axis across all M boxes
        t_min_axis = np.minimum(t1, t2)
        t_max_axis = np.maximum(t1, t2)

        # Largest entry and smallest exit across X, Y, Z
        t_enter = np.max(t_min_axis, axis=1)
        t_exit = np.min(t_max_axis, axis=1)

        # Clamp entry to 0.0 (handles origin starting inside a box)
        t_enter_clamped = np.maximum(t_enter, 0.0)

        # Valid hit check
        hits = (t_exit >= t_enter_clamped) & (t_exit >= 0.0) & (t_enter_clamped <= max_dist)
        t_enter_out = np.where(hits, t_enter_clamped, np.nan)

        return hits, t_enter_out
    
    def get_intersected_nodes(self, node_start: tuple[int], node_end: tuple[int]) -> set:
        
        direction = np.array(node_end) - np.array(node_start)
        
        bbox = np.mgrid[min(node_start[0], node_end[0]):max(node_start[0], node_end[0])+1,
                        min(node_start[1], node_end[1]):max(node_start[1], node_end[1])+1,
                        min(node_start[2], node_end[2]):max(node_start[2], node_end[2])+1].reshape(3, -1).T
        
        # Remove start and end node
        bbox = bbox[~np.all(bbox == node_start, axis=1)]
        bbox = bbox[~np.all(bbox == node_end, axis=1)]
        
        if len(bbox) == 0:
            return set()
        
        # The node is centered at the bounding box's bottom plane
        bbox_min = np.array([bbox[:, 0] - self.node_res / 2,
                             bbox[:, 1] - self.node_res / 2,
                             bbox[:, 2]]).T
        bbox_max = np.array([bbox[:, 0] + self.node_res / 2,
                             bbox[:, 1] + self.node_res / 2,
                             bbox[:, 2] + self.node_res]).T

        # Ray intersection with two parallel lines to see collision from below the stairs 
        # and above the human walking on the stairs
        lower_bound = node_start
        upper_bound = np.asarray([node_start[0], node_start[1], node_start[2] + HUMAN_HEIGHT + STAIR_HEIGHT + MARGIN])
        hits_bottom, _ = self.ray_intersects_many_aabbs(lower_bound, direction, bbox_min, bbox_max, max_dist=1)
        hits_top, _ = self.ray_intersects_many_aabbs(upper_bound, direction, bbox_min, bbox_max, max_dist=1)

        hits = hits_top | hits_bottom
        
        return set(map(tuple, bbox[hits].tolist()))
    

    def display_graph(self, graph: nx.DiGraph, show_walls: bool = False) -> None:

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        arrow_size = 0.2

        # Display wall nodes
        wall_nodes = []
        if show_walls:
            wall_nodes = [
                node
                for node, data in graph.nodes(data=True)
                if data.get("type") == "wall"
            ]

        if wall_nodes:
            x, y, z = zip(*wall_nodes)

            ax.scatter(
                x, y, z,
                color="black",
                marker="s",
                s=20,
                alpha=0.5,
                label="Walls"
            )

        # Display edges
        for u, v, data in graph.edges(data=True):

            kind = data["type"]

            if kind == "slide":
                color = "green"
            elif kind == "stair":
                color = "red"
            else:
                color = "gray"

            dx = v[0] - u[0]
            dy = v[1] - u[1]
            dz = v[2] - u[2]

            length = np.sqrt(dx**2 + dy**2 + dz**2)

            if length == 0:
                continue

            dx /= length
            dy /= length
            dz /= length

            ax.plot(
                [u[0], v[0]],
                [u[1], v[1]],
                [u[2], v[2]],
                color=color,
                alpha=0.8,
                linewidth=2
            )

            ax.quiver(
                v[0] - arrow_size * dx,
                v[1] - arrow_size * dy,
                v[2] - arrow_size * dz,
                arrow_size * dx,
                arrow_size * dy,
                arrow_size * dz,
                color=color,
                arrow_length_ratio=0.5,
                linewidth=2,
                normalize=False
            )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        ax.set_box_aspect([1, 1, 1])

        ax.set_title(
            f"Difficulty: {self.difficulty}\n"
            f"Dimensions: {self.length}x{self.width}x{self.floors}\n"
            f"Solution path length: {len(self.path)}\n"
            f"Number of off-road edges: {graph.number_of_edges() - (len(self.path) - 1)}\n"
            f"Allow dead ends: {self.allow_dead_ends}"
        )

        ax.legend()
        plt.show()

    def animate_generation(self,
                        interval: int = 100,
                        save_path: str = None,
                        fps: int = 20,
                        show_walls: bool = False) -> None:

        if not self.record_history or not self.graph_history:
            raise ValueError(
                "No graph history available. "
                "Create the Building with record=True."
            )

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        arrow_size = 0.2
        total_steps = len(self.graph_history) - 1

        def update(frame):
            graph = self.graph_history[frame]

            # Redraw the current snapshot in the existing figure
            ax.clear()

            if show_walls:
                wall_nodes = [
                    node for node, data in graph.nodes(data=True)
                    if data.get("type") == "wall"
                ]

                if wall_nodes:
                    x, y, z = zip(*wall_nodes)
                    ax.scatter(
                        x, y, z,
                        color="black",
                        marker="s",
                        s=20,
                        alpha=0.5,
                        label="Walls"
                    )

            # Draw all edges present at this point in the generation
            for u, v, data in graph.edges(data=True):

                kind = data["type"]

                if kind == "slide":
                    color = "green"
                elif kind == "stair":
                    color = "red"
                else:
                    color = "gray"

                dx = v[0] - u[0]
                dy = v[1] - u[1]
                dz = v[2] - u[2]

                length = np.sqrt(dx**2 + dy**2 + dz**2)

                if length == 0:
                    continue

                dx /= length
                dy /= length
                dz /= length

                ax.plot(
                    [u[0], v[0]],
                    [u[1], v[1]],
                    [u[2], v[2]],
                    color=color,
                    alpha=0.8,
                    linewidth=2
                )

                ax.quiver(
                    v[0] - arrow_size * dx,
                    v[1] - arrow_size * dy,
                    v[2] - arrow_size * dz,
                    arrow_size * dx,
                    arrow_size * dy,
                    arrow_size * dz,
                    color=color,
                    arrow_length_ratio=0.5,
                    linewidth=2,
                    normalize=False
                )

            ax.set_xlim(-0.5, self.length - 0.5)
            ax.set_ylim(-0.5, self.width - 0.5)
            ax.set_zlim(0, max(1, self.floors - 1))

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_box_aspect([1, 1, 1])

            ax.set_title(
                f"Building generation\n"
                f"Step: {frame}/{total_steps}\n"
                f"Connections: {graph.number_of_edges()}"
            )

            return []

        animation = FuncAnimation(
            fig,
            update,
            frames=len(self.graph_history),
            interval=interval,
            repeat=False,
            blit=False
        )

        if save_path is not None:
            animation.save(save_path, fps=fps)

        plt.show()



if __name__ == "__main__":
    diff = 7
    # np.random.seed(2)
    building = Building(difficulty=diff, verbose = False, record=True)
    building.animate_generation(interval=350, save_path="video.gif")