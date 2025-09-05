import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import os
from matplotlib.animation import FuncAnimation

def sigmoid(x, k=5.0, theta=0.5):
    return 1 / (1 + np.exp(-k * (x - theta)))

def propagate_surge(
    G,
    source_region="Raphe Nuclei",
    neurotransmitter="INMT",
    surge_factor=5.0,
    diffusion=0.2,
    steps=20,
    k=5.0,
    theta=0.5,
    seed=42
):
    np.random.seed(seed)
    regions = list(G.nodes)
    idx = {r: i for i, r in enumerate(regions)}
    n = len(regions)

    A = np.zeros(n)
    if source_region in idx:
        A[idx[source_region]] = surge_factor

    decay = np.array([0.1 if "Cortex" in r else 0.05 for r in regions])
    prod = np.array([G.nodes[r].get(neurotransmitter, 0.0) for r in regions])

    W = nx.to_numpy_array(G, weight="weight")
    if W.max() > 0:
        W /= W.max()

    history = []

    for t in range(steps):
        diffusion_term = diffusion * W.dot(A)
        decay_term = decay * A
        new_A = A + diffusion_term - decay_term + prod
        new_A = sigmoid(new_A, k=k, theta=theta)

        history.append(new_A)
        A = new_A

    return np.array(history), regions

def plot_final_snapshot(history, regions, outpath):
    final = history[-1]
    plt.figure(figsize=(10, 4))
    plt.bar(regions, final)
    plt.xticks(rotation=90)
    plt.ylabel("Activation level (saturated)")
    plt.title("Final Brain Activation Snapshot")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def animate_propagation(history, regions, outpath="outputs/surge_animation.gif"):
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(regions, history[0], color="skyblue")
    ax.set_ylim(0, 1)
    ax.set_xticklabels(regions, rotation=90)
    ax.set_ylabel("Activation Level")
    ax.set_title("Neurotransmitter Surge Propagation")

    def update(frame):
        for bar, h in zip(bars, history[frame]):
            bar.set_height(h)
        ax.set_title(f"Neurotransmitter Surge Propagation (t={frame})")
        return bars

    anim = FuncAnimation(fig, update, frames=len(history), interval=500, blit=False)
    anim.save(outpath, writer="pillow")
    plt.close()

if __name__ == "__main__":
    G = nx.Graph()
    G.add_edge("Raphe Nuclei", "Amygdala", weight=0.8)
    G.add_edge("Amygdala", "Prefrontal Cortex", weight=0.6)
    G.add_edge("Raphe Nuclei", "Hippocampus", weight=0.7)
    for node in G.nodes:
        G.nodes[node]["INMT"] = np.random.rand()

    history, regions = propagate_surge(G)
    df = pd.DataFrame(history, columns=regions)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/surge_activations.csv", index=False)

    plot_final_snapshot(history, regions, "outputs/surge_final_snapshot.png")
    animate_propagation(history, regions, "outputs/surge_animation.gif")

    print("Simulation complete. Check outputs/:")
    print("- surge_activations.csv")
    print("- surge_final_snapshot.png")
    print("- surge_animation.gif")
