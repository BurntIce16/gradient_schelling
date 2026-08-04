import streamlit as st
import plotly.graph_objects as go
import numpy as np
from typing import cast

st.title("MSG 🥡")
st.markdown("**M**ultidimensional extended **S**chelling model for **G**radient formation")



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

#Similarity of an agents neighbors to be considered satisfied (empty are 0 similarity)
similarity_threshold = st.slider(
    "Similarity Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    key="similarity_threshold",
)

if "attributes" not in st.session_state:
    st.session_state.attributes = []


#TODO: associate each attribute with a color and make the agents color a blend of them based on the strength of each attribute

def add_attribute():
    st.session_state.attributes.append(0.2)


def remove_attribute(index: int):
    """Remove one attribute and keep the remaining slider values aligned."""
    st.session_state.attributes.pop(index)

    previous_count = len(st.session_state.attributes) + 1
    for current_index in range(index, previous_count - 1):
        next_key = f"attribute_{current_index + 1}"
        st.session_state[f"attribute_{current_index}"] = st.session_state.pop(
            next_key, 0.2
        )
    st.session_state.pop(f"attribute_{previous_count - 1}", None)


st.markdown("""
            ---
            ## Attribute settings
            """)


st.button("Add attribute", on_click=add_attribute)

for index, attribute in enumerate(st.session_state.attributes):
    slider_column, remove_column = st.columns([4, 1])
    with slider_column:
        st.session_state.attributes[index] = st.slider(
            f"Attribute {index + 1}",
            min_value=0.0,
            max_value=1.0,
            value=attribute,
            key=f"attribute_{index}",
        )
    with remove_column:
        st.button(
            "Remove",
            key=f"remove_attribute_{index}",
            on_click=remove_attribute,
            args=(index,),
        )



#agents which exist in the map
class agent:
    def __init__(self, threshold: float, attributes: list[float]):
        self.threshold = threshold
        self.attributes = attributes
        self.satisfaction: float | None = None

    def calculate_satisfaction(self, neighbors: list["agent"]) -> float:
        """Return mean attribute similarity to the occupied neighboring tiles."""
        if not neighbors or not self.attributes:
            self.satisfaction = 1.0
            return self.satisfaction

        own_attributes = np.asarray(self.attributes)
        similarities = [
            1 - float(np.mean(np.abs(own_attributes - neighbor.attributes)))
            for neighbor in neighbors
        ]
        self.satisfaction = float(np.mean(similarities))
        return self.satisfaction

    def move(self, model: "world", position: tuple[int, int]) -> bool:
        """Move to a randomly selected vacant tile, if one is available."""
        empty_positions = model.empty_positions()
        if not empty_positions:
            return False

        destination = empty_positions[np.random.randint(len(empty_positions))]
        row, column = position
        destination_row, destination_column = destination
        model.world[row, column] = tile(None)
        model.world[destination_row, destination_column] = tile(self)
        return True

    def step(self, model: "world", position: tuple[int, int]) -> bool:
        """Move when mean neighbor similarity is below this agent's threshold."""
        satisfaction = self.calculate_satisfaction(model.neighboring_agents(position))
        return satisfaction < self.threshold and self.move(model, position)
    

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
    def __init__(self, len: int, occupancy: float, attributes: list[float],similarity_threshold: float,):
        """Create a square world with agents randomly distributed across its tiles."""
        if len <= 0:
            raise ValueError("len must be positive")
        if not 0 <= occupancy <= 1:
            raise ValueError("occupancy must be between 0 and 1")
        if any(not 0 <= attribute <= 1 for attribute in attributes):
            raise ValueError("attribute strengths must be between 0 and 1")

        num_agents = int(len * len * occupancy)
        
        world = np.array([[tile(None) for _ in range(len)] for _ in range(len)])
        attribute_strengths = np.asarray(attributes, dtype=float)

        occupied_positions = np.random.choice(
            len * len, size=num_agents, replace=False
        )
        for position in occupied_positions:
            row, col = divmod(int(position), len)
            world[row, col] = tile(
                agent(
                    threshold=similarity_threshold,
                    attributes=np.random.beta(
                        1 + 4 * attribute_strengths,
                        5 - 4 * attribute_strengths,
                    ).tolist(),
                )
            )

        self.world = world
        self.iteration = 0
        self.last_moves = 0
        self.satisfaction_history: list[float] = []
        self.update_satisfaction()

    def neighboring_agents(self, position: tuple[int, int]) -> list[agent]:
        """Return occupied Moore-neighborhood tiles using toroidal map edges."""
        row, column = position
        neighboring_positions = {
            ((row + row_offset) % self.world.shape[0],
             (column + column_offset) % self.world.shape[1])
            for row_offset in (-1, 0, 1)
            for column_offset in (-1, 0, 1)
            if (row_offset, column_offset) != (0, 0)
        }
        return [
            self.tile_at((neighbor_row, neighbor_column)).agent
            for neighbor_row, neighbor_column in neighboring_positions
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

    def update_satisfaction(self) -> float:
        """Recalculate agent satisfaction and record the world's mean score."""
        satisfactions = []
        for position in self.occupied_positions():
            current_agent = self.tile_at(position).agent
            satisfactions.append(
                current_agent.calculate_satisfaction(self.neighboring_agents(position))
            )

        average_satisfaction = float(np.mean(satisfactions)) if satisfactions else 0.0
        self.satisfaction_history.append(average_satisfaction)
        return average_satisfaction

    def step(self) -> int:
        """Advance every agent once and return the number that relocated."""
        moves = 0
        for position in self.occupied_positions():
            current_tile = self.tile_at(position)
            if current_tile.has_agent() and current_tile.agent.step(self, position):
                moves += 1

        self.iteration += 1
        self.last_moves = moves
        self.update_satisfaction()
        return moves
        
    def to_visualization_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Return color scores and hover text for the current world state."""
        color_scores = np.full(self.world.shape, -1.0)
        hover_text = np.full(self.world.shape, "<b>Empty tile</b>", dtype=object)

        for row_index, row in enumerate(self.world):
            for column_index, current_tile in enumerate(row):
                if not current_tile.has_agent():
                    continue

                agent_attributes = current_tile.agent.attributes
                color_score = float(np.mean(agent_attributes)) if agent_attributes else 0.5
                color_scores[row_index, column_index] = color_score

                attribute_lines = "<br>".join(
                    f"Attribute {index + 1}: {value:.2f}"
                    for index, value in enumerate(agent_attributes)
                ) or "No attributes configured"
                satisfaction = current_tile.agent.satisfaction
                satisfaction_text = (
                    f"{satisfaction:.2f}" if satisfaction is not None else "Not calculated"
                )
                hover_text[row_index, column_index] = (
                    f"<b>Agent</b><br>{attribute_lines}"
                    f"<br>Color score (mean): {color_score:.2f}"
                    f"<br>Satisfaction: {satisfaction_text}"
                )

        return color_scores, hover_text

    def to_satisfaction_heatmap(self) -> np.ndarray:
        """Return satisfaction by tile, with empty tiles represented as NaN."""
        satisfaction_scores = np.full(self.world.shape, np.nan)
        for position in self.occupied_positions():
            current_agent = self.tile_at(position).agent
            satisfaction_scores[position] = current_agent.satisfaction
        return satisfaction_scores


world_configuration = (
    world_size,
    world_occupancy,
    tuple(st.session_state.attributes),
    similarity_threshold,
)
if st.session_state.get("world_configuration") != world_configuration:
    st.session_state.model = world(world_size, world_occupancy, st.session_state.attributes, similarity_threshold,)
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
    st.session_state.model = world(world_size, world_occupancy, st.session_state.attributes, similarity_threshold,)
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

run_every = 0.25 if st.session_state.simulation_running else None


@st.fragment(run_every=run_every)
def render_simulation():
    if st.session_state.simulation_running:
        st.session_state.model.step()

    state = "Running" if st.session_state.simulation_running else "Paused"
    st.caption(
        f"Iteration {st.session_state.model.iteration} · "
        f"Agents moved in last step: {st.session_state.model.last_moves} · {state}"
    )

    color_scores, hover_text = st.session_state.model.to_visualization_data()
    fig = go.Figure(
        go.Heatmap(
            z=color_scores,
            customdata=hover_text,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[
                [0.0, "#f1f5f9"],
                [0.499, "#f1f5f9"],
                [0.5, "#f59e0b"],
                [1.0, "#2563eb"],
            ],
            zmin=-1,
            zmax=1,
            colorbar=dict(
                title="Mean attribute score",
                tickmode="array",
                tickvals=[-1, 0, 0.5, 1],
                ticktext=["Empty", "0.0", "0.5", "1.0"],
            ),
        )
    )
    fig.update_layout(
        title="Agent attribute map",
        yaxis=dict(scaleanchor="x", scaleratio=1),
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

    satisfaction_history = st.session_state.model.satisfaction_history
    history_fig = go.Figure(
        go.Scatter(
            x=list(range(len(satisfaction_history))),
            y=satisfaction_history,
            mode="lines+markers",
            line=dict(color="#2563eb"),
            name="Mean satisfaction",
        )
    )
    history_fig.update_layout(
        title="Average satisfaction over time",
        xaxis_title="Iteration",
        yaxis=dict(title="Average satisfaction", range=[0, 1]),
        showlegend=False,
    )
    st.plotly_chart(history_fig, width="stretch")


render_simulation()

