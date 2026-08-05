import streamlit as st
import plotly.graph_objects as go
import numpy as np
from typing import cast
import csv
import io

st.title("MSG 🥡")
st.markdown("**M**ultidimensional extended **S**chelling model for **G**radient formation")

ATTRIBUTE_COLOR_PALETTE = (
    "#ef4444",
    "#22c55e",
    "#3b82f6",
    "#f59e0b",
    "#a855f7",
    "#06b6d4",
)


def default_attribute_color(index: int) -> str:
    return ATTRIBUTE_COLOR_PALETTE[index % len(ATTRIBUTE_COLOR_PALETTE)]


def blend_attribute_colors(
    attributes: np.ndarray,
    attribute_colors: list[str],
) -> np.ndarray:
    """Return an RGB color formed by weighting each attribute's color."""
    if len(attributes) != len(attribute_colors):
        raise ValueError("attribute colors must match the attribute count")

    rgb_colors = np.asarray(
        [
            tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))
            for color in attribute_colors
        ],
        dtype=float,
    )
    strengths = np.clip(attributes, 0.0, 1.0)
    total_strength = float(np.sum(strengths))
    if total_strength == 0.0:
        return np.zeros(3, dtype=np.uint8)

    return np.rint(
        np.average(rgb_colors, axis=0, weights=strengths)
    ).astype(np.uint8)



#define agent characteristics as a list where each agent randomly has x% of the traits strength modifier [0-1]
#each trait has a strength modifier which makes it more likely to occur at a stronger strength in agents


st.markdown("""
            ---
            ## World settings
            """)

world_size = st.slider(
    "Grid size",
    min_value=10,
    max_value=100,
    value=10,
    key="world_size",
)
world_occupancy = st.slider(
    "Occupancy",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    key="world_occupancy",
)
neighbor_power = st.slider(
    "Neighbor distance sensitivity",
    min_value=1.0,
    max_value=8.0,
    value=4.0,
    help="Higher values penalize highly dissimilar neighbors more strongly.",
    key="neighbor_power",
)
density_power = st.slider(
    "Vacancy penalty",
    min_value=0.0,
    max_value=4.0,
    value=1.0,
    help=(
        "Scales satisfaction by neighborhood occupancy. "
        "0 disables the penalty; higher values penalize empty neighbors more."
    ),
    key="density_power",
)

noise_std = st.slider(
    "Perception noise",
    min_value=0.0,
    max_value=0.5,
    value=0.0,
    step=0.01,
    help=(
        "Standard deviation of Gaussian error added to each "
        "perceived neighbor distance. 0 means perfect perception."
    ),
    key="noise_std",
)

# Minimum satisfaction after similarity and neighborhood density are combined.
similarity_threshold = st.slider(
    "Satisfaction threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.4,
    help="This is the density-adjusted satisfaction score, not similarity alone.",
    key="similarity_threshold",
)

if "attributes" not in st.session_state:
    # Three dimensions make the default RGB blend immediately visible.
    st.session_state.attributes = [0.2, 0.2, 0.2]

if "attribute_colors" not in st.session_state:
    st.session_state.attribute_colors = [
        default_attribute_color(index)
        for index in range(len(st.session_state.attributes))
    ]
elif len(st.session_state.attribute_colors) < len(st.session_state.attributes):
    st.session_state.attribute_colors.extend(
        default_attribute_color(index)
        for index in range(
            len(st.session_state.attribute_colors),
            len(st.session_state.attributes),
        )
    )
elif len(st.session_state.attribute_colors) > len(st.session_state.attributes):
    del st.session_state.attribute_colors[len(st.session_state.attributes) :]


#TODO: associate each attribute with a color and make the agents color a blend of them based on the strength of each attribute

def add_attribute():
    st.session_state.attributes.append(0.2)
    st.session_state.attribute_colors.append(
        default_attribute_color(len(st.session_state.attribute_colors))
    )


def remove_attribute(index: int):
    """Remove one attribute and keep the remaining slider values aligned."""
    if len(st.session_state.attributes) <= 1:
        return

    st.session_state.attributes.pop(index)
    st.session_state.attribute_colors.pop(index)

    previous_count = len(st.session_state.attributes) + 1
    for current_index in range(index, previous_count - 1):
        next_key = f"attribute_{current_index + 1}"
        st.session_state[f"attribute_{current_index}"] = st.session_state.pop(
            next_key, 0.2
        )
        next_color_key = f"attribute_color_{current_index + 1}"
        st.session_state[f"attribute_color_{current_index}"] = (
            st.session_state.pop(
                next_color_key,
                default_attribute_color(current_index),
            )
        )
    st.session_state.pop(f"attribute_{previous_count - 1}", None)
    st.session_state.pop(f"attribute_color_{previous_count - 1}", None)


st.markdown("""
            ---
            ## Attribute settings
            """)


st.button("Add attribute", on_click=add_attribute)

for index, attribute in enumerate(st.session_state.attributes):
    slider_column, color_column, remove_column = st.columns([3, 2, 1])
    slider_key = f"attribute_{index}"
    color_key = f"attribute_color_{index}"
    if slider_key not in st.session_state:
        st.session_state[slider_key] = attribute
    if color_key not in st.session_state:
        st.session_state[color_key] = st.session_state.attribute_colors[index]

    with slider_column:
        st.session_state.attributes[index] = st.slider(
            f"Attribute {index + 1} weight",
            min_value=0.01,
            max_value=1.0,
            help="Relative importance of this uniformly initialized attribute.",
            key=slider_key,
        )
    with color_column:
        st.session_state.attribute_colors[index] = st.color_picker(
            f"Attribute {index + 1} color",
            key=color_key,
        )
    with remove_column:
        st.button(
            "Remove",
            key=f"remove_attribute_{index}",
            on_click=remove_attribute,
            args=(index,),
            disabled=len(st.session_state.attributes) == 1,
        )


class agent:
    def __init__(
        self,
        threshold: float,
        attributes: list[float],
        neighbor_power: float = 4.0,
        density_power: float = 1.0,
        noise_std: float = 0.0,
        attribute_weights: list[float] | None = None,
    ):
        """
        threshold:
            Minimum neighborhood similarity required for satisfaction.

        attributes:
            Continuous attributes normalized to [0, 1].

        neighbor_power:
            Controls sensitivity to dissimilar neighbors:
                1.0    -> mean distance
                2.0    -> RMS distance
                4.0    -> strongly penalizes large differences
                np.inf -> maximum neighbor distance

        density_power:
            Strength of the vacancy penalty. Satisfaction is multiplied by
            (occupied_neighbors / possible_neighbors) ** density_power.

        attribute_weights:
            Optional relative importance of each attribute.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")

        if neighbor_power < 1.0:
            raise ValueError("neighbor_power must be >= 1")

        if density_power < 0.0:
            raise ValueError("density_power must be >= 0")

        if noise_std < 0.0:
            raise ValueError("noise_std must be nonnegative")

        if not attributes:
            raise ValueError("agent must have at least one attribute")

        if any(attribute < 0.0 or attribute > 1.0 for attribute in attributes):
            raise ValueError("attributes must be normalized to [0, 1]")

        self.threshold = threshold
        self.attributes = np.asarray(attributes, dtype=float)
        self.neighbor_power = neighbor_power
        self.density_power = density_power
        self.satisfaction: float | None = None
        self.noise_std = noise_std

        if attribute_weights is None:
            self.attribute_weights = np.full(
                len(attributes),
                1.0 / len(attributes),
                dtype=float,
            )
        else:
            weights = np.asarray(attribute_weights, dtype=float)

            if weights.shape != self.attributes.shape:
                raise ValueError(
                    "attribute_weights must match attributes"
                )

            if np.any(weights < 0.0):
                raise ValueError("attribute weights cannot be negative")

            weight_sum = float(np.sum(weights))
            if weight_sum <= 0.0:
                raise ValueError("attribute weights must have a positive sum")

            self.attribute_weights = weights / weight_sum

    def distance_to(self, neighbor: "agent") -> float:
        """
        Continuous analogue of normalized Hamming distance.

        Returns a weighted L1 distance in [0, 1].
        """
        if neighbor.attributes.shape != self.attributes.shape:
            raise ValueError(
                "neighbor has a different number of attributes"
            )

        differences = np.abs(self.attributes - neighbor.attributes)

        return float(
            np.dot(self.attribute_weights, differences)
        )

    def neighborhood_satisfaction(
        self,
        neighbors: list["agent"],
        neighborhood_size: int,
    ) -> float:
        """
        Combine attribute similarity with occupied-neighbor density.

        satisfaction = (1 - power_mean(neighbor_distances))
                       * (occupied_neighbors / possible_neighbors) ** density_power
        """
        if neighborhood_size < len(neighbors):
            raise ValueError("neighborhood_size cannot be smaller than neighbors")

        if neighborhood_size == 0:
            return 1.0

        if not neighbors:
            similarity = 1.0
        else:
            distances = np.fromiter(
                (self.distance_to(neighbor) for neighbor in neighbors),
                dtype=float,
                count=len(neighbors),
            )

            # Agents observe neighbor distances imperfectly.
            perceived_distances = distances + np.random.normal(
                loc=0.0,
                scale=self.noise_std,
                size=distances.shape,
            )

            perceived_distances = np.clip(
                perceived_distances,
                0.0,
                1.0,
            )

            if np.isinf(self.neighbor_power):
                neighborhood_distance = float(np.max(perceived_distances))
            else:
                neighborhood_distance = float(
                    np.mean(perceived_distances ** self.neighbor_power)
                    ** (1.0 / self.neighbor_power)
                )

            similarity = float(np.clip(1.0 - neighborhood_distance, 0.0, 1.0))

        density = len(neighbors) / neighborhood_size
        return float(similarity * density ** self.density_power)

    def calculate_satisfaction(
        self,
        neighbors: list["agent"],
        neighborhood_size: int,
    ) -> float:
        self.satisfaction = self.neighborhood_satisfaction(
            neighbors,
            neighborhood_size,
        )
        return self.satisfaction

    def move(
        self,
        model: "world",
        position: tuple[int, int],
    ) -> bool:
        """
        Move randomly among the best improving vacant locations.

        The destination need not immediately meet the threshold, allowing an
        agent to improve its neighborhood over multiple iterations.
        """
        empty_positions = model.empty_positions()
        if not empty_positions:
            return False

        current_satisfaction = (
            self.satisfaction
            if self.satisfaction is not None
            else self.neighborhood_satisfaction(
                model.neighboring_agents(position),
                model.neighborhood_size(position),
            )
        )

        valid_destinations: list[tuple[tuple[int, int], float]] = []

        for destination in empty_positions:
            destination_neighbors = [
                neighbor
                for neighbor in model.neighboring_agents(destination)
                if neighbor is not self
            ]

            destination_satisfaction = (
                self.neighborhood_satisfaction(
                    destination_neighbors,
                    model.neighborhood_size(destination),
                )
            )

            if destination_satisfaction > current_satisfaction:
                valid_destinations.append(
                    (destination, destination_satisfaction)
                )

        if not valid_destinations:
            return False

        valid_destinations.sort(
            key=lambda candidate: candidate[1],
            reverse=True,
        )
        top_count = max(1, len(valid_destinations) // 4)
        index = np.random.randint(top_count)
        destination, destination_satisfaction = valid_destinations[index]

        row, column = position
        destination_row, destination_column = destination

        model.world[row, column] = tile(None)
        model.world[destination_row, destination_column] = tile(self)

        self.satisfaction = destination_satisfaction
        return True

    def step(
        self,
        model: "world",
        position: tuple[int, int],
    ) -> bool:
        satisfaction = self.calculate_satisfaction(
            model.neighboring_agents(position),
            model.neighborhood_size(position),
        )

        if satisfaction >= self.threshold:
            return False

        return self.move(model, position)    

#a map is composed of tiles which can have an occupying agent and a underlying bias (not implemented)
class tile:
    def __init__(self, agent: agent | None):
        if (agent):
            self.agent_present = True
            self.agent = agent
        else:
            self.agent_present = False
    
    def has_agent(self):
        return self.agent_present






class world:
    def __init__(
        self,
        size: int,
        occupancy: float,
        attributes: list[float],
        similarity_threshold: float,
        neighbor_power: float = 4.0,
        density_power: float = 1.0,
        noise_std: float = 0.0,
        attribute_weights: list[float] | None = None,
    ):
        """Create a square world with agents randomly distributed across its tiles."""
        if size <= 0:
            raise ValueError("size must be positive")
        if not 0 <= occupancy <= 1:
            raise ValueError("occupancy must be between 0 and 1")
        if not attributes:
            raise ValueError("world must define at least one attribute")
        if any(not 0 <= attribute <= 1 for attribute in attributes):
            raise ValueError("attribute weights must be between 0 and 1")

        effective_weights = (
            attribute_weights if attribute_weights is not None else attributes
        )
        if len(effective_weights) != len(attributes):
            raise ValueError("attribute weights must match the attribute count")
        if any(weight < 0 for weight in effective_weights):
            raise ValueError("attribute weights cannot be negative")
        if sum(effective_weights) <= 0:
            raise ValueError("attribute weights must have a positive sum")

        num_agents = int(size * size * occupancy)
        
        world = np.array([[tile(None) for _ in range(size)] for _ in range(size)])
        occupied_positions = np.random.choice(
            size * size, size=num_agents, replace=False
        )
        for position in occupied_positions:
            row, col = divmod(int(position), size)
            world[row, col] = tile(
                agent(
                    threshold=similarity_threshold,
                    attributes=np.random.random(len(attributes)).tolist(),
                    neighbor_power=neighbor_power,
                    density_power=density_power,
                    noise_std=noise_std,
                    attribute_weights=effective_weights,
                )
            )

        self.world = world
        self.attribute_count = len(attributes)
        self.iteration = 0
        self.last_moves = 0
        self.moves_history: list[int] = [0]
        self.mean_satisfaction_history: list[float] = []
        self.satisfied_fraction_history: list[float] = []
        self.update_satisfaction()

    def neighboring_positions(self, position: tuple[int, int]) -> set[tuple[int, int]]:
        """Return the distinct Moore-neighborhood coordinates for a tile."""
        row, column = position
        return {
            (
                (row + row_offset) % self.world.shape[0],
                (column + column_offset) % self.world.shape[1],
            )
            for row_offset in (-1, 0, 1)
            for column_offset in (-1, 0, 1)
            if (row_offset, column_offset) != (0, 0)
        }

    def neighborhood_size(self, position: tuple[int, int]) -> int:
        """Return the number of potential neighboring tiles at a position."""
        return len(self.neighboring_positions(position))

    def neighboring_agents(self, position: tuple[int, int]) -> list[agent]:
        """Return occupied Moore-neighborhood tiles using toroidal map edges."""
        return [
            self.tile_at((neighbor_row, neighbor_column)).agent
            for neighbor_row, neighbor_column in self.neighboring_positions(position)
            if self.tile_at((neighbor_row, neighbor_column)).has_agent()
        ]

    def tile_at(self, position: tuple[int, int]) -> tile:
        """Return the tile at a world coordinate."""
        return cast(tile, self.world[position])

    def occupied_positions(self) -> list[tuple[int, int]]:
        return [
            (row, column)
            for row, column in np.ndindex(self.world.shape)
            if self.tile_at((row, column)).has_agent()
        ]

    def empty_positions(self) -> list[tuple[int, int]]:
        return [
            (row, column)
            for row, column in np.ndindex(self.world.shape)
            if not self.tile_at((row, column)).has_agent()
        ]

    def update_satisfaction(self) -> tuple[float, float]:
        """Record mean density-adjusted satisfaction and satisfied fraction."""
        satisfactions: list[float] = []
        satisfied_count = 0
        for position in self.occupied_positions():
            current_agent = self.tile_at(position).agent
            satisfaction = current_agent.calculate_satisfaction(
                self.neighboring_agents(position),
                self.neighborhood_size(position),
            )
            satisfactions.append(satisfaction)
            if satisfaction >= current_agent.threshold:
                satisfied_count += 1

        mean_satisfaction = float(np.mean(satisfactions)) if satisfactions else 0.0
        satisfied_fraction = (
            satisfied_count / len(satisfactions) if satisfactions else 0.0
        )
        self.mean_satisfaction_history.append(mean_satisfaction)
        self.satisfied_fraction_history.append(satisfied_fraction)
        return mean_satisfaction, satisfied_fraction

    def step(self) -> int:
        """Advance every agent once and return the number that relocated."""
        positions = self.occupied_positions()
        np.random.shuffle(positions)

        processed_agents: set[int] = set()
        moves = 0
        for position in positions:
            current_tile = self.tile_at(position)
            if not current_tile.has_agent():
                continue

            current_agent = current_tile.agent
            agent_id = id(current_agent)
            if agent_id in processed_agents:
                continue

            processed_agents.add(agent_id)
            if current_agent.step(self, position):
                moves += 1

        self.iteration += 1
        self.last_moves = moves
        self.moves_history.append(moves)
        self.update_satisfaction()
        return moves
        
    def to_visualization_data(
        self,
        attribute_colors: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return blended RGB tile colors and hover text for the world state."""
        if len(attribute_colors) != self.attribute_count:
            raise ValueError("attribute colors must match the attribute count")

        color_image = np.full(
            (*self.world.shape, 3),
            (241, 245, 249),
            dtype=np.uint8,
        )
        hover_text = np.full(self.world.shape, "<b>Empty tile</b>", dtype=object)

        for row_index, row in enumerate(self.world):
            for column_index, current_tile in enumerate(row):
                if not current_tile.has_agent():
                    continue

                agent_attributes = current_tile.agent.attributes
                blended_color = blend_attribute_colors(
                    agent_attributes,
                    attribute_colors,
                )
                color_image[row_index, column_index] = blended_color
                color_hex = "#" + "".join(
                    f"{channel:02x}" for channel in blended_color
                )

                attribute_lines = "<br>".join(
                    (
                        f"<span style='color:{attribute_colors[index]}'>"
                        f"■</span> Attribute {index + 1}: {value:.2f}"
                    )
                    for index, value in enumerate(agent_attributes)
                )
                occupied_neighbors = len(
                    self.neighboring_agents((row_index, column_index))
                )
                neighborhood_size = self.neighborhood_size((row_index, column_index))
                satisfaction = current_tile.agent.satisfaction
                satisfaction_text = (
                    f"{satisfaction:.2f}" if satisfaction is not None else "Not calculated"
                )
                hover_text[row_index, column_index] = (
                    f"<b>Agent</b><br>{attribute_lines}"
                    f"<br>Blended color: {color_hex}"
                    f"<br>Occupied neighbors: {occupied_neighbors}/{neighborhood_size}"
                    f"<br>Satisfaction: {satisfaction_text}"
                )

        return color_image, hover_text

    def to_satisfaction_heatmap(self) -> np.ndarray:
        """Return satisfaction by tile, with empty tiles represented as NaN."""
        satisfaction_scores = np.full(self.world.shape, np.nan)
        for position in self.occupied_positions():
            current_agent = self.tile_at(position).agent
            satisfaction_scores[position] = current_agent.satisfaction
        return satisfaction_scores

def create_results_csv(
    model: world,
    grid_size: int,
    occupancy: float,
    threshold: float,
    neighbor_power: float,
    density_power: float,
    noise_std: float,
    attribute_weights: list[float],
) -> str:
    """Create a CSV containing the settings and results for one experiment."""

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "iteration",
        "moves",
        "mean_satisfaction",
        "satisfied_fraction",
        "grid_size",
        "occupancy",
        "satisfaction_threshold",
        "neighbor_power",
        "density_power",
        "noise_std",
        "attribute_weights",
    ])

    weights_text = ";".join(
        f"{weight:.3f}"
        for weight in attribute_weights
    )

    for iteration in range(
        len(model.mean_satisfaction_history)
    ):
        writer.writerow([
            iteration,
            model.moves_history[iteration],
            model.mean_satisfaction_history[iteration],
            model.satisfied_fraction_history[iteration],
            grid_size,
            occupancy,
            threshold,
            neighbor_power,
            density_power,
            noise_std,
            weights_text,
        ])

    return output.getvalue()


world_configuration = (
    world_size,
    world_occupancy,
    tuple(st.session_state.attributes),
    similarity_threshold,
    neighbor_power,
    density_power,
    noise_std,
)
if st.session_state.get("world_configuration") != world_configuration:
    st.session_state.model = world(
        world_size,
        world_occupancy,
        st.session_state.attributes,
        similarity_threshold,
        neighbor_power,
        density_power,
        noise_std,
    )
    st.session_state.world_configuration = world_configuration
    st.session_state.simulation_running = False

if "simulation_running" not in st.session_state:
    st.session_state.simulation_running = False


def advance_simulation():
    st.session_state.model.step()


def run_simulation():
    st.session_state.simulation_running = True


def pause_simulation():
    st.session_state.simulation_running = False


def reset_simulation():
    st.session_state.model = world(
        world_size,
        world_occupancy,
        st.session_state.attributes,
        similarity_threshold,
        neighbor_power,
        density_power,
        noise_std,
    )
    st.session_state.simulation_running = False


step_column, run_column, pause_column, reset_column = st.columns(4)
with step_column:
    st.button("Advance simulation", on_click=advance_simulation)
with run_column:
    st.button("Run simulation", on_click=run_simulation, disabled=st.session_state.simulation_running)
with pause_column:
    st.button("Pause simulation", on_click=pause_simulation, disabled=not st.session_state.simulation_running)
with reset_column:
    st.button("Reset simulation", on_click=reset_simulation)

run_every = 1.0 if st.session_state.simulation_running else None


@st.fragment(run_every=run_every)
def render_simulation():
    if st.session_state.simulation_running:
        st.session_state.model.step()

    state = "Running" if st.session_state.simulation_running else "Paused"
    st.caption(
        f"Iteration {st.session_state.model.iteration} · "
        f"Agents moved in last step: {st.session_state.model.last_moves} · {state}"
    )

    color_image, hover_text = st.session_state.model.to_visualization_data(
        st.session_state.attribute_colors
    )
    fig = go.Figure(
        go.Image(
            z=color_image,
            customdata=hover_text,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Agent attribute color blend map",
        yaxis=dict(scaleanchor="x", scaleratio=1, autorange="reversed"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(fig, width="stretch")

    satisfaction_fig = go.Figure(
        go.Heatmap(
            z=st.session_state.model.to_satisfaction_heatmap(),
            colorscale="RdYlGn",
            zmin=0,
            zmax=1,
            hovertemplate="Satisfaction: %{z:.2f}<extra></extra>",
            colorbar=dict(title="Satisfaction"),
        )
    )
    satisfaction_fig.update_layout(
        title="Agent satisfaction map",
        yaxis=dict(scaleanchor="x", scaleratio=1),
    )
    satisfaction_fig.update_xaxes(visible=False)
    satisfaction_fig.update_yaxes(visible=False)
    st.plotly_chart(satisfaction_fig, width="stretch")

    mean_satisfaction_history = st.session_state.model.mean_satisfaction_history
    satisfied_fraction_history = st.session_state.model.satisfied_fraction_history
    history_fig = go.Figure(
        go.Scatter(
            x=list(range(len(mean_satisfaction_history))),
            y=mean_satisfaction_history,
            mode="lines+markers",
            line=dict(color="#2563eb"),
            name="Mean density-adjusted satisfaction",
        )
    )
    history_fig.add_trace(
        go.Scatter(
            x=list(range(len(satisfied_fraction_history))),
            y=satisfied_fraction_history,
            mode="lines+markers",
            line=dict(color="#16a34a"),
            name="Satisfied agents",
        )
    )
    history_fig.update_layout(
        title="Satisfaction and satisfied agents over time",
        xaxis_title="Iteration",
        yaxis=dict(title="Score / fraction", range=[0, 1]),
    )
    st.plotly_chart(history_fig, width="stretch")

    csv_data = create_results_csv(
        model=st.session_state.model,
        grid_size=world_size,
        occupancy=world_occupancy,
        threshold=similarity_threshold,
        neighbor_power=neighbor_power,
        density_power=density_power,
        noise_std=noise_std,
        attribute_weights=st.session_state.attributes,
    )

    st.download_button(
        label="Download experiment CSV",
        data=csv_data,
        file_name=f"schelling_noise_{noise_std:.2f}.csv",
        mime="text/csv",
        key="download_experiment_csv",
    )


render_simulation()

